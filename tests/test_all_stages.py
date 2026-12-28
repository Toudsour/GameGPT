import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.envs import make, mario
from gamegpt.envs.pool import Pool
from gamegpt.model import Agent
from gamegpt.suite import _cases, benchmark, summarize_suite
from gamegpt.training.trainer import by_stage, initialize_policy, run, stage_schedule


def settings():
    return get_config(Path("configs/all-stages.yaml"))


def test_uniform_schedule_and_balanced_assignments():
    cfg = settings()
    assert stage_schedule(cfg) == list(mario.STAGES)
    assert cfg["model"] == get_config(Path("configs/legacy.yaml"))["model"]
    assert "fast_finish" not in cfg["env"]
    cfg["train"].update(stages=["1-1", "8-4"], envs=4)
    assert stage_schedule(cfg) == ["1-1", "8-4"] * 2
    for stages in ([], ["1-1", "9-1"], ["1-1", "1-2", "1-3"], "other"):
        cfg["train"]["stages"] = stages
        with pytest.raises(ValueError, match="stages"):
            stage_schedule(cfg)
    with pytest.raises(ValueError):
        Pool({}, 1, stages=["1-1"], pixels_only=True)
    with pytest.raises(ValueError):
        Pool({}, 2, stages=["1-1"])


def test_wrapped_coordinate_and_reward_are_not_a_finish():
    ram = bytearray(2048)
    ram[0x6D], ram[0x86] = 255, 253
    assert mario.Env._progress(ram) == -3
    ram[0x6D], ram[0x86] = 12, 89
    assert mario.Env._progress(ram) == 3161
    assert not mario.completed((0, 0), ram)


def test_rewards_and_transition_checks_are_separate():
    fake = object.__new__(mario.Env)
    fake.actions = mario.ACTIONS
    fake.repeat = 6
    fake.stage = (0, 0)
    fake.max_steps = 600
    fake.stall_steps = 64
    fake.monitor_only = False
    fake.fast_finish = True
    fake.stop_on_fall = False
    fake.lives = 2
    fake.progress_reward, fake.death_cost, fake.success_reward, fake.time_cost = (
        0.006,
        0.5,
        2.0,
        0.001,
    )
    fake.best = 40
    fake.steps = fake.stall = 0
    ram = bytearray(2048)
    ram[0x75A] = 2
    ram[0x6D], ram[0x86] = 255, 253
    fake._press = lambda *args: None
    fake._ram = lambda: ram
    reward, done, _, info = fake.advance(0)
    assert info["progress"] == 40 and reward == -0.001 and not done
    ram[14] = 4
    reward, done, _, info = fake.advance(0)
    assert done and info["success"] and reward > 1
    fake.fast_finish = False
    fake.monitor_only = True
    reward, done, _, info = fake.advance(0)
    assert not info["success"] and not done and reward == 0
    ram[0x75C] = 1
    reward, done, _, info = fake.advance(0)
    assert done and info["success"] and reward == 0
    ram[0x75A] = 1
    assert fake.advance(0)[-1]["reason"] == "death"


def test_training_counts_original_stage_after_transition():
    result = by_stage(
        [
            dict(stage="2-4", world=3, level=1, success=True, reason="success", progress=2200),
            dict(stage="2-4", success=False, reason="death", progress=700),
        ]
    )
    assert result == {"2-4": dict(episodes=2, wins=1, death=1, progress=2900, max_progress=2200)}


def test_suite_cases_are_paired_and_distinct():
    dev = _cases(mario, "dev", 8)
    assert [o["profile"] for o in dev] == list(mario.PROFILES) * 2
    assert [o["frames"] for o in dev] == [66] * 4 + [130] * 4
    assert _cases(mario, "dev", 128) == mario.start_cases("dev")
    assert _cases(mario, "test", None) == mario.start_cases("test")
    assert _cases(mario, "base", None) == []
    for split, count in [("dev", 0), ("dev", 7), ("dev", 132), ("test", 4), ("base", 1)]:
        with pytest.raises(ValueError):
            _cases(mario, split, count)


def test_summary_preserves_stage_indices_and_keeps_original_out_of_denominator():
    cases = _cases(mario, "dev", 4)
    base = mario.start_cases("base")[0]
    rows = []
    for i in range(10):
        win = (i % 2 == 0 and i < 8) or i == 9
        rows.append(
            dict(
                index=i,
                start=(cases + [base])[i // 2],
                success=win,
                reason="success" if win else "death",
                initial_progress=42,
                progress=100 + i,
                steps=15,
            )
        )
    totals, results = summarize_suite(["1-1", "2-4"], cases, base, copy.deepcopy(rows))
    assert (totals["wins"], totals["attempts"], totals["base_wins"]) == (4, 8, 1)
    assert totals["stages_at_90"] == totals["stages_cleared"] == 1
    assert results["1-1"]["wins"] == 4 and not results["1-1"]["base_success"]
    assert results["2-4"]["median_gain"] == 62 and results["2-4"]["base_success"]
    assert results["2-4"]["base"]["index"] == "base"
    assert [x["index"] for x in results["1-1"]["episodes"]] == list(range(4))
    with pytest.raises(ValueError):
        summarize_suite(["1-1", "2-4"], cases, base, rows[:-1])
    rows[1]["index"] = 2
    with pytest.raises(ValueError):
        summarize_suite(["1-1", "2-4"], cases, base, rows)


def test_suite_does_not_pick_checkpoints_on_test(tmp_path):
    for options in [dict(freeze=tmp_path), dict(stages=["1-1"]), dict(freeze_frame=True)]:
        with pytest.raises(ValueError):
            benchmark([Path("unused.pt")], tmp_path, "cpu", "test", **options)
    with pytest.raises(ValueError):
        benchmark([Path("a.pt"), Path("b.pt")], tmp_path, "cpu", "test")


def test_verified_warm_start(tmp_path):
    cfg = settings()
    cfg["model"].update(context=2, width=16, heads=1, layers=1)
    pool = SimpleNamespace(actions=12, shape=(56, 60))
    a, b = [Agent(pool.shape, pool.actions, **cfg["model"]) for _ in range(2)]
    path = tmp_path / "seed.pt"
    torch.save(dict(config=cfg, model=a.state_dict(), shape=pool.shape, actions=pool.actions), path)
    cfg["train"].update(initialize=str(path))
    with pytest.raises(ValueError, match="digest"):
        initialize_policy(b, pool, cfg)
    cfg["train"]["initialize_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    initialize_policy(b, pool, cfg)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    pool.actions = 13
    with pytest.raises(ValueError, match="Incompatible"):
        initialize_policy(b, pool, cfg)


@pytest.mark.rom
def test_multi_stage_snapshot_resume_and_interleaved_suite(tmp_path):
    cfg = settings()
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["train"].pop("initialize")
    cfg["train"].pop("initialize_sha256")
    cfg["model"].update(context=3, width=32, layers=1, heads=2)
    cfg["train"].update(
        stages=["1-1", "8-4"], envs=2, horizon=6, updates=2, minibatch=6, epochs=1, save_every=1
    )
    cfg["env"]["max_steps"] = 8
    with pytest.raises(ValueError, match="complete transition"):
        make(dict(cfg["env"], fast_finish=True, monitor_only=True))
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    run(cfg, continuous, "cpu")
    cfg["train"]["updates"] = 1
    run(cfg, resumed, "cpu")
    with (resumed / "metrics.jsonl").open("a") as f:
        f.write('{"iteration":2}\n{"iteration"')
    cfg["train"]["updates"] = 2
    run(cfg, resumed, "cpu", resumed / "latest.pt")
    metrics = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in metrics] == [1, 2]
    assert len((resumed / "interrupted.jsonl").read_text().splitlines()) == 2
    assert {s: r["timeout"] for s, r in metrics[1]["by_stage"].items()} == {"1-1": 1, "8-4": 1}
    a, b = [torch.load(d / "latest.pt", weights_only=True) for d in (continuous, resumed)]
    assert a["recent"] == b["recent"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    summary = benchmark(
        [resumed / "policy-000002.pt"], tmp_path / "dev", "cpu", count=4, stages=["1-1", "8-4"]
    )
    assert summary["finished"] and summary["policies"][0]["attempts"] == 8
    record = json.loads((tmp_path / "dev" / summary["policies"][0]["record"]).read_text())
    assert record["results"]["8-4"]["base"]["world"] == 8
    assert record["results"]["1-1"]["base"]["world"] == 1


def test_below_playfield_excludes_auto_transitions():
    ram = bytearray(2048)
    ram[0x770] = 1
    ram[0x772] = 3
    ram[14] = 8
    ram[0xB5] = 2
    ram[0x9F] = 4
    assert mario.below_playfield(ram)
    for k, b in ((0xB5, 1), (0xB5, 255), (14, 2), (14, 7), (0x770, 2), (0x772, 1), (0x9F, 255)):
        altered = ram.copy()
        altered[k] = b
        assert not mario.below_playfield(altered)


def test_history_packing_never_contains_the_label_or_other_trajectory():
    import numpy as np

    from gamegpt.training.imitate import pack

    frames, previous, labels, returns, indices = pack(
        [
            (
                np.array([[[1]], [[2]], [[3]]], np.uint8),
                np.array([1, 2, 4]),
                np.array([0.0, 0.0, 1.0]),
            ),
            (np.array([[[4]], [[5]]], np.uint8), np.array([5, 6]), np.array([0.0, 2.0])),
        ],
        3,
        0.5,
        "cpu",
    )
    windows = indices[:, None] + torch.arange(3)
    assert previous[windows].tolist() == [
        [-2, -2, -1],
        [-2, -1, 1],
        [-1, 1, 2],
        [-2, -2, -1],
        [-2, -1, 5],
    ]
    assert frames[windows][:, :, -1, -1].tolist() == [
        [0, 0, 1],
        [0, 1, 2],
        [1, 2, 3],
        [0, 0, 4],
        [0, 4, 5],
    ]
    assert labels.tolist() == [1, 2, 4, 5, 6]
    assert returns.tolist() == [0.25, 0.5, 1.0, 1.0, 2.0]


def test_imitation_rejects_development_and_test_prefixes():
    from gamegpt.training.experience import replay

    for split in ("dev", "test"):
        with pytest.raises(ValueError, match="training prefixes"):
            replay(dict(spec=dict(start=mario.start_cases(split)[0])))


def test_cached_rollout_and_chunk_gradients_match_even_across_resets():
    import numpy as np

    from gamegpt.model import History
    from gamegpt.training.ppo import chunk_forward, collect

    class AutoReset:
        def __init__(self):
            self.i = 0
            self.rng = np.random.default_rng(30)

        def step(self, acts):
            self.i += 1
            return (
                self.rng.integers(0, 256, (3, 16, 16), dtype=np.uint8),
                np.array(acts, dtype=np.float32),
                np.array([self.i % 2 == 0, self.i % 3 == 0, self.i % 7 == 0]),
                [None] * 3,
            )

    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = Agent((16, 16), 5, 4, 32, 1, 2)
    cfg = dict(horizon=16, gamma=0.99, gae_lambda=0.9)

    def rollout(cached):
        torch.manual_seed(103)
        h = History(np.ones((3, 16, 16), np.uint8), 4, "cpu")
        return collect(AutoReset(), model, h, dict(cfg, cache_embeddings=cached), "cpu")[0]

    full = rollout(False)
    cached = rollout(True)
    for expected, actual in zip(full, cached, strict=True):
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    frames, previous = full[:2]
    ids = torch.arange(48).reshape(-1, 3).T.reshape(-1, 8)[[3, 0, 5]]
    logits, value = model(frames[ids.flatten()], previous[ids.flatten()])
    (logits.sum() + value.sum()).backward()
    expected = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    a, b = chunk_forward(model, frames, previous, ids)
    torch.testing.assert_close(logits, a)
    torch.testing.assert_close(value, b)
    (a.sum() + b.sum()).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected[name], atol=4e-5, rtol=1e-4)


def test_training_augmentation_respects_split_and_retains_all_profiles():
    from gamegpt.training.augment import openings

    train = openings(401, 256, base=True)
    assert train[0] == mario.start_cases("base")[0]
    assert len(train) == 257
    assert train == openings(401, 256, base=True)
    assert len({c["frames"] for c in train}) == 65
    assert all(c["frames"] % 4 in (0, 1) for c in train)
    assert all(c["hold"] + c["release"] <= c["frames"] for c in train)
    for i in range(1, 257, 4):
        assert [c["profile"] for c in train[i : i + 4]] == list(mario.PROFILES)
    with pytest.raises(ValueError):
        openings(501, 13)


def test_selected_training_episodes_are_successful_and_distinct(tmp_path):
    from gamegpt.training.imitate import select

    env = settings()["env"]
    for i, (stage, won, actions) in enumerate(
        [
            ("1-1", False, [2]),
            ("1-1", True, [1, 2]),
            ("1-1", True, [1, 2]),
            ("1-1", True, [3, 4, 5]),
            ("1-2", True, [3, 4, 5]),
        ]
    ):
        r = dict(
            spec=dict(stage=stage, config=env, start=mario.start_cases("base")[0]),
            actions=actions,
            success=won,
            reward=1.0,
        )
        (tmp_path / f"{i}.json").write_text(json.dumps(r))
    assert len(select([tmp_path], env, 2)) == 3
    assert [p["steps"] for _, p in select([tmp_path], env, 1)] == [2, 3]


def test_lock_picks_same_weights_and_checks_hashes(tmp_path):
    from gamegpt.suite import _lock

    items = []
    for i, n in enumerate([4, 6, 6]):
        p = tmp_path / f"{i}.pt"
        p.write_bytes(bytes([i]))
        items.append(
            dict(
                checkpoint=str(p),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                wins=n,
                stages_at_90=i,
                stages_cleared=5,
                base_wins=1,
            )
        )
    _lock(tmp_path / "locked", dict(policies=items))
    assert (tmp_path / "locked" / "best.pt").read_bytes() == bytes([2])
    (tmp_path / "2.pt").write_bytes(b"new")
    with pytest.raises(ValueError, match="changed"):
        _lock(tmp_path / "other", dict(policies=items))


def test_down_control_is_a_separate_global_layout_of_the_same_size():
    standard = mario.action_layout()
    down = mario.action_layout(True)
    assert standard is mario.ACTIONS
    assert len(set(down)) == len(standard) == 12
    assert ("DOWN",) not in standard
    assert [(a, b) for a, b in zip(standard, down, strict=True) if a != b] == [(("B",), ("DOWN",))]
    assert all(c["buttons"] in down for split in ("dev", "test") for c in mario.start_cases(split))


def test_campaign_requires_real_transition_and_preserves_console_state():
    ram = bytearray(2048)
    ram[0x75A] = 3
    ram[0x770] = 1
    ram[0x772] = 3
    ram[14] = 8
    ram[0x86] = 40
    game = object.__new__(mario.Env)
    game._press = lambda *args: None
    game._ram = lambda: ram
    game._pixels = lambda: "frame"
    game.continuous = game.started = True
    game.lives = 2
    game.stage = (0, 0)
    with pytest.raises(RuntimeError, match="uninterrupted"):
        game.continue_stage()
    ram[0x75C] = 1
    original = bytes(ram)
    assert game.continue_stage() == "frame"
    assert bytes(ram) == original
    assert game.stage == (0, 1) and game.lives == 3 and game.best == 40 and game.steps == 0
    game.stage = (7, 3)
    with pytest.raises(RuntimeError, match="No next"):
        game.continue_stage()


@pytest.mark.rom
def test_power_on_matches_base_but_disallows_stage_selection_and_reset():
    import numpy as np

    cfg = settings()["env"]
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Requires local ROM")
    start = mario.start_cases("base")[0]
    with make(cfg) as g:
        first, info = g.reset(options=start)
        second = g.step(6)
    with pytest.raises(ValueError, match="1-1"):
        make(dict(cfg, continuous=True, stage="1-2"))
    with make(dict(cfg, continuous=True)) as g:
        assert not hasattr(g, "idle")
        a, b = g.reset(options=start)
        np.testing.assert_array_equal(a, first)
        assert b == info
        result = g.step(6)
        np.testing.assert_array_equal(result[0], second[0])
        assert result[1:] == second[1:]
        with pytest.raises(RuntimeError, match="fresh emulator"):
            g.reset(options=start)


def test_ppo_replay_does_not_change_the_policy_input():
    from gamegpt.training.ppo import update

    model = Agent((16, 16), 3, 2, 32, 1, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    frames = torch.randint(0, 255, (8, 2, 16, 16), dtype=torch.uint8)
    prev = torch.zeros((8, 2), dtype=torch.long)
    target = torch.ones(8, dtype=torch.long)
    with torch.no_grad():
        lp = model(frames, prev)[0].log_softmax(-1)[:, 1]
    batch = frames, prev, target, lp, torch.ones(8), torch.ones(8)

    def replay(net):
        return torch.nn.functional.cross_entropy(net(frames, prev)[0], target)

    tr = settings()["train"]
    tr.update(minibatch=8, epochs=1, replay_weight=0.1)
    result = update(model, optimizer, batch, tr, replay=replay)
    assert result["replay_loss"] > 0 and result["updates_used"] == 1
