import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.envs import make_screen
from gamegpt.envs.mario_screen import start_cases
from gamegpt.training.explore import run
from gamegpt.training.intrinsic import Distillation, coverage, features


def test_coverage_is_causal_and_position_agnostic():
    torch.manual_seed(1)
    frames = torch.rand(15, 3, 12)
    frames[4] = frames[0]
    score = coverage(frames)
    assert score.shape == (14, 3)
    assert score[3].eq(0).all()
    torch.testing.assert_close(coverage(frames[:7]), score[:6])
    torch.testing.assert_close(coverage(frames.flip(-1)), score)
    torch.testing.assert_close(coverage(frames[:, :1]), score[:, :1])
    assert coverage(torch.ones_like(frames)).eq(0).all()
    assert score.min() >= 0 and score.max() <= 1


def test_rnd_scores_before_training_and_never_changes_target():
    torch.manual_seed(2)
    net = Distillation((16, 12))
    x = features(torch.randint(0, 256, (9, 3, 16, 12), dtype=torch.uint8))
    before = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        error = net.error(x[1:].flatten(0, 1))
    opt = torch.optim.Adam(net.predictor.parameters())
    bonus, _ = net.score_then_fit(x, opt)
    torch.testing.assert_close(bonus.flatten(), (error / error.mean()).clamp_max(5))
    for key, tensor in net.state_dict().items():
        if key.startswith("target."):
            assert torch.equal(tensor, before[key])
    assert not torch.equal(net.predictor[0].weight, before["predictor.0.weight"])


def test_screen_adapter_cannot_access_memory_or_saved_state(monkeypatch):
    import gamegpt.envs.mario_screen as screen_module

    class Camera:
        def __init__(self, path):
            self.frames = 0

        def step(self):
            self.frames += 1

        def set_button_mask(self, buttons, player):
            pass

        def get_screen(self):
            return np.full((224, 240, 3), self.frames % 256, np.uint8)

    config = get_config(Path("configs/rnd.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires local ROM header")
    monkeypatch.setattr(screen_module.retro, "RetroEmulator", Camera)

    def reject(*args):
        raise AssertionError("GameData is forbidden on the training path")

    monkeypatch.setattr(screen_module.retro.data, "GameData", reject)
    screen = make_screen(config)
    initial, meta = screen.reset(options=start_cases("base")[0])
    assert meta == {}
    for i in range(400):
        frame = screen.frame(i % screen.action_space.n)
        assert np.all(frame == (int(initial[0, 0]) + 6 * (i + 1)) % 256)
    assert not hasattr(screen, "step") and not hasattr(screen, "snapshot")
    screen.close()


@pytest.mark.rom
@pytest.mark.parametrize("method", ["rnd", "episodic", "dynamics", "control", "goals"])
def test_fixed_budget_resume_no_emulator_state(tmp_path, method):
    name = "mario" if method == "episodic" else method
    cfg = get_config(Path(f"configs/{name}.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(width=32, heads=2, layers=1, context=3)
    cfg["train"].update(envs=2, horizon=8, minibatch=8, epochs=1, updates=2, save_every=1)
    run(cfg, tmp_path / "full", "cpu")
    cfg["train"]["updates"] = 1
    run(cfg, tmp_path / "resumed", "cpu")
    cfg["train"]["updates"] = 2
    run(cfg, tmp_path / "resumed", "cpu", tmp_path / "resumed/latest.pt")
    a, b = [
        torch.load(tmp_path / name / "latest.pt", weights_only=True) for name in ("full", "resumed")
    ]
    assert a["source"] == b["source"] == "pixels" and not {
        "env_states",
        "recent",
        "episodes",
    }.intersection(a)
    for part in ["model"] + (["auxiliary"] if method != "episodic" else []):
        for key in a[part]:
            torch.testing.assert_close(a[part][key], b[part][key], atol=0, rtol=0)


def test_dynamics_uses_only_causal_features_and_scores_before_fit():
    from gamegpt.training.intrinsic import Dynamics

    x = torch.rand(9, 3, 48)
    actions = torch.randint(0, 5, (24,))
    model = Dynamics((12, 16), 5)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    delta = x[1:] - x[:-1]
    previous = torch.cat((torch.zeros_like(x[:1]), delta[:-1]), dim=0)
    context = torch.cat((x[:-1] - 0.5, previous), -1).flatten(0, 1) * 4
    active, passive = model.errors(context, actions, delta.flatten(0, 1) * 4)
    a2, b2 = model.errors(context, (actions + 1) % 5, delta.flatten(0, 1) * 4)
    torch.testing.assert_close(passive, b2)
    assert not torch.equal(active, a2)
    novelty = coverage(x)
    bonus, stats = model.score_then_fit(x, actions, novelty, opt, True)
    assert not bonus.requires_grad and bonus.shape == (8, 3)
    assert stats["forecast_mse"] == pytest.approx(active.detach().mean().item())
    assert torch.isfinite(bonus).all() and bonus.min() >= 0


def test_visual_selection_uses_lower_tail_and_rejects_legacy(tmp_path):
    from gamegpt.training.selection import read_candidate, visual_rank

    assert visual_rank([1, 2, 3, 4])["rank"] == 1.75
    assert visual_rank([4, 1, 3, 2])["rank"] == 1.75
    legacy = tmp_path / "legacy.pt"
    torch.save(dict(model={}, config=dict(env={})), legacy)
    with pytest.raises(ValueError):
        read_candidate(legacy)
    torch.save(
        dict(model={}, config=dict(env={}, intrinsic={}), source="pixels", optimizer={}), legacy
    )
    with pytest.raises(ValueError):
        read_candidate(legacy)


@pytest.mark.rom
def test_rank_is_independent_of_scored_env_and_preserves_policy(tmp_path, monkeypatch):
    from gamegpt.envs import make
    from gamegpt.envs.mario import Env
    from gamegpt.inference import load_policy
    from gamegpt.training.selection import rank

    cfg = get_config(Path("configs/rnd.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(width=32, heads=2, layers=1, context=3)
    cfg["train"].update(envs=2, horizon=4, minibatch=8, epochs=1, updates=1, save_every=1)
    run(cfg, tmp_path / "run", "cpu")
    source = tmp_path / "run/policy-000001.pt"

    def fail(*a, **kw):
        raise AssertionError("The old reward cannot run")

    monkeypatch.setattr(Env, "_legacy_reward", fail)
    payload = source.read_bytes()
    ranked = rank([source], tmp_path / "selection", "cpu", 4, 4)
    assert len(ranked["candidates"][0]["scores"]) == 4
    assert (tmp_path / "selection/best.pt").read_bytes() == payload
    model, config, digest = load_policy(source, "cpu")
    assert ranked["winner"] == digest and config["monitor_only"]
    with make(config) as evaluator:
        evaluator.reset(options=start_cases("base")[0])
        _, r, *_ = evaluator.step(1)
        assert r == 0


def test_metric_recovery_preserves_only_committed_updates(tmp_path):
    from gamegpt.training.explore import reconcile_metrics

    path = tmp_path / "metrics.jsonl"
    ok = '{"iteration":1}\n'
    extra = '{"iteration":2}\n{"iteration":'
    path.write_text(ok + extra)
    reconcile_metrics(path, 1)
    assert path.read_text() == ok
    assert (tmp_path / "interrupted.jsonl").read_text() == extra


@pytest.mark.rom
def test_controller_boot_matches_reference_images():
    from gamegpt.envs import make

    config = get_config(Path("configs/mario.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cases = start_cases("base") + start_cases("dev")[:4]
    reference = []
    with make(dict(config, monitor_only=True)) as ref:
        for case in cases:
            first, _ = ref.reset(options=case)
            reference.append([first] + [ref.step(a)[0] for a in (1, 3, 6, 10, 0)])
    screen = make_screen(config)
    try:
        for case, expected in zip(cases, reference, strict=True):
            first, info = screen.reset(options=case)
            assert info == {}
            actual = [first] + [screen.frame(a) for a in (1, 3, 6, 10, 0)]
            np.testing.assert_array_equal(actual, expected)
    finally:
        screen.close()


def test_idle_offset_preserves_training_split():
    from gamegpt.envs.mario_screen import TRAIN_IDLE_FRAMES, training_start

    rng = np.random.default_rng(98)
    phases = {(TRAIN_IDLE_FRAMES + training_start(rng)["frames"]) % 4 for _ in range(1024)}
    assert phases == {0, 1}
    assert all(
        c["frames"] % 4 not in phases for split in ("dev", "test") for c in start_cases(split)
    )


def test_goal_reward_only_uses_previously_reached_images():
    from gamegpt.training.intrinsic import VisualGoals

    goals = VisualGoals((8, 8), capacity=8, per_session=4)
    video = torch.rand(10, 16, 16)
    novelty = coverage(video)
    first, metrics = goals.score_then_store(video, novelty)
    torch.testing.assert_close(first, novelty)
    assert metrics["goal_count"] == 0 and int(goals.filled) == 8
    assert all((video[1:].flatten(0, 1) == g).all(1).any() for g in goals.bank)
    old = copy.deepcopy(goals)
    second, metrics = goals.score_then_store(video, novelty)
    assert metrics["goal_count"] == 8 and metrics["goal_gain"] > 0
    assert torch.isfinite(second).all()
    constant = video[:1].expand_as(video)
    no_gain, _ = old.score_then_store(constant, coverage(constant))
    assert no_gain.count_nonzero() == 0
