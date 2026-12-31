"""Single-stage, multi-stage suite and zero-shot transfer evaluation tests."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gamegpt.config import load_config
from gamegpt.envs import make_env, mario
from gamegpt.envs.mario import STAGES, is_stage_completed, stage_indices
from gamegpt.envs.openings import eval_openings
from gamegpt.eval import runner
from gamegpt.eval.runner import (
    aggregate_transfer,
    evaluate_stage,
    evaluate_suite,
    evaluate_transfer,
    select_eval_cases,
    summarize_suite,
)
from gamegpt.models import Agent


@pytest.mark.parametrize("option", [{"limit": 1}, {"freeze_frame": True}])
def test_test_set_requires_whole_episodes_with_live_observations(option):
    with pytest.raises(ValueError, match="development"):
        evaluate_stage("unused.pt", "cpu", "test", 1, **option)


@pytest.mark.rom
def test_report_keeps_every_attempt_in_partial_final_batch(tmp_path):
    config = load_config(Path("configs/intrinsic_episodic.yaml"))
    if not Path(config["env"]["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    config["env"]["max_steps"] = 3
    config["model"].update(width=32, heads=2, layers=1, context=3)
    with make_env(config["env"]) as game:
        shape = game.observation_space.shape
        actions = int(game.action_space.n)
    agent = Agent(shape, actions, **config["model"])
    path = tmp_path / "tiny.pt"
    torch.save(dict(shape=shape, actions=actions, model=agent.state_dict(), config=config), path)
    result = evaluate_stage(path, "cpu", "dev", workers=2, limit=3, freeze_frame=True)
    assert result["summary"]["attempts"] == 3 and result["summary"]["wins"] == 0
    assert [r["index"] for r in result["episodes"]] == [0, 1, 2]
    assert all(r["reason"] == "timeout" for r in result["episodes"])
    report = json.loads((tmp_path / "tiny.dev-3-frozen.json").read_text())
    assert report["observation"] == "first_frame"
    assert report["summary"] == result["summary"]


def test_suite_cases_are_paired_and_distinct():
    dev = select_eval_cases(mario, "dev", 8)
    assert [o["profile"] for o in dev] == list(mario.PROFILES) * 2
    assert [o["frames"] for o in dev] == [66] * 4 + [130] * 4
    assert select_eval_cases(mario, "dev", 128) == eval_openings("dev")
    assert select_eval_cases(mario, "test", None) == eval_openings("test")
    assert select_eval_cases(mario, "base", None) == []
    for split, count in [("dev", 0), ("dev", 7), ("dev", 132), ("test", 4), ("base", 1)]:
        with pytest.raises(ValueError):
            select_eval_cases(mario, split, count)


def test_summary_preserves_stage_indices_and_keeps_original_out_of_denominator():
    cases = select_eval_cases(mario, "dev", 4)
    base = eval_openings("base")[0]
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
    for options in [dict(stages=["1-1"]), dict(freeze_frame=True)]:
        with pytest.raises(ValueError):
            evaluate_suite([Path("unused.pt")], tmp_path, "cpu", "test", **options)
    with pytest.raises(ValueError):
        evaluate_suite([Path("a.pt"), Path("b.pt")], tmp_path, "cpu", "test")


def test_destination_ids_and_extra_entrances():
    assert len(set(STAGES)) == 32
    assert stage_indices("1-2") == (0, 1, 1)
    assert stage_indices("1-3") == (0, 2, 3)
    assert stage_indices("3-3") == (2, 2, 2)
    assert stage_indices("7-4") == (6, 3, 4)
    with pytest.raises(ValueError):
        stage_indices("9-1")


def test_only_the_next_stage_or_final_ending_counts():
    for i, name in enumerate(STAGES):
        ram = bytearray(2048)
        start = stage_indices(name)[:2]
        ram[0x75F], ram[0x75C] = start
        assert not is_stage_completed(start, ram)
        if i < 31:
            ram[0x75F], ram[0x75C] = stage_indices(STAGES[i + 1])[:2]
        else:
            ram[0x770] = 2
            assert not is_stage_completed(start, ram)
            ram[0x772] = 4
        assert is_stage_completed(start, ram)


def test_control_and_base_do_not_inflate_transfer_rate():
    control = dict(
        training_stage=True, attempts=128, wins=128, base_success=True, rate=1, failures={}
    )
    unseen = dict(
        training_stage=False,
        attempts=128,
        wins=1,
        base_success=True,
        rate=1 / 128,
        failures={"death": 127},
    )
    result = aggregate_transfer([control, unseen])
    assert result["attempts"] == 128 and result["wins"] == 1
    assert result["stages_cleared"] == 1 and result["stages_at_90"] == 0
    assert result["base_wins"] == 1 and result["failures"] == {"death": 127}
    assert aggregate_transfer([control])["rate"] is None


@pytest.mark.rom
def test_every_stage_starts_in_control_before_the_first_obstacle():
    config = load_config(Path("configs/intrinsic_episodic.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires the local NES ROM")
    for stage in STAGES:
        with make_env({**config, "stage": stage}) as game:
            for case in [*eval_openings("base"), *eval_openings("test")[-4:]]:
                obs, start = game.reset(options=case)
                assert game.observation_space.contains(obs)
                assert f"{start['world']}-{start['level']}" == stage
                assert start["progress"] < 150
                ram = game._ram()
                assert ram[14] == 8 and ram[0x75A] == 2
                _, _, ended, timeout, info = game.step(0)
                assert not (ended or timeout or info["success"])


def test_transfer_tracks_base_separately_and_preserves_training_config(tmp_path, monkeypatch):
    path = tmp_path / "policy.pt"
    path.write_bytes(b"frozen")
    config = dict(name="other", stage="seen", max_steps=50, stall_steps=5)

    def load(_path, _device):
        return None, config.copy(), hashlib.sha256(path.read_bytes()).hexdigest()

    def cases(split):
        return [dict(profile=split)] * (2 if split == "test" else 1)

    def collect(model, env, starts, workers, device, *, sample_seed=None):
        assert env["stall_steps"] == 51
        assert workers == 2
        outcomes = []
        for i, start in enumerate(starts):
            win = env["stage"] == "seen" or start["profile"] == "base"
            outcomes.append(
                dict(
                    index=i,
                    start=start,
                    success=win,
                    progress=5,
                    initial_progress=0,
                    steps=1,
                    reason="success" if win else "timeout",
                )
            )
        return outcomes

    monkeypatch.setattr(runner, "load_policy", load)
    monkeypatch.setattr(
        runner,
        "get_backend",
        lambda name: SimpleNamespace(
            STAGES=("seen", "new"),
            PROFILES=("test",),
            DEFAULT_LIMITS=dict(max_steps=50, stall_steps=3),
            eval_openings=cases,
        ),
    )
    monkeypatch.setattr(runner, "run_episodes", collect)
    evaluate_transfer(path, "cpu", 8, tmp_path / "out", no_stall=True)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["finished"] and summary["stall_steps"] is None
    assert summary["unseen"]["attempts"] == 2 and summary["unseen"]["wins"] == 0
    assert summary["unseen"]["base_wins"] == 1 and config["stall_steps"] == 5
    with pytest.raises(FileExistsError):
        evaluate_transfer(path, "cpu", 8, tmp_path / "out")
