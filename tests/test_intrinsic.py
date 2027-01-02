"""Pixel-only intrinsic motivation algorithms and compact rollout helpers."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from gamegpt.algorithms.ppo import (
    RolloutData,
    chunked_forward,
    collect_rollout,
    history_windows,
)
from gamegpt.config import load_config
from gamegpt.envs import make_env, make_pixel_env
from gamegpt.envs.openings import TRAIN_IDLE_FRAMES, eval_openings, sample_training_opening
from gamegpt.models import Agent, reduce_gray
from gamegpt.pipeline import reconcile_metrics, run_experiment
from gamegpt.rewards import (
    RND,
    ForwardDynamics,
    VisualGoalBank,
    build_reward,
    downsample_features,
    episodic_novelty,
)


def test_episodic_novelty_is_causal_and_position_agnostic():
    torch.manual_seed(1)
    frames = torch.rand(15, 3, 12)
    frames[4] = frames[0]
    score = episodic_novelty(frames)
    assert score.shape == (14, 3)
    assert score[3].eq(0).all()
    torch.testing.assert_close(episodic_novelty(frames[:7]), score[:6])
    torch.testing.assert_close(episodic_novelty(frames.flip(-1)), score)
    torch.testing.assert_close(episodic_novelty(frames[:, :1]), score[:, :1])
    assert episodic_novelty(torch.ones_like(frames)).eq(0).all()
    assert score.min() >= 0 and score.max() <= 1


def test_rnd_scores_before_training_and_never_changes_target():
    torch.manual_seed(2)
    net = RND((16, 12))
    x = downsample_features(torch.randint(0, 256, (9, 3, 16, 12), dtype=torch.uint8))
    before = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        error = net.prediction_error(x[1:].flatten(0, 1))
    opt = torch.optim.Adam(net.predictor.parameters())
    bonus, _ = net.score_and_update(x, opt)
    torch.testing.assert_close(bonus.flatten(), (error / error.mean()).clamp_max(5))
    for key, tensor in net.state_dict().items():
        if key.startswith("target."):
            assert torch.equal(tensor, before[key])
    assert not torch.equal(net.predictor[0].weight, before["predictor.0.weight"])


def test_pixel_env_cannot_access_memory_or_saved_state(monkeypatch):
    import gamegpt.envs.mario as mario_module

    class Camera:
        def __init__(self, path):
            self.frames = 0

        def step(self):
            self.frames += 1

        def set_button_mask(self, buttons, player):
            pass

        def get_screen(self):
            return np.full((224, 240, 3), self.frames % 256, np.uint8)

    config = load_config(Path("configs/intrinsic_rnd.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires local ROM header")
    monkeypatch.setattr(mario_module.retro, "RetroEmulator", Camera)

    def reject(*args):
        raise AssertionError("GameData is forbidden on the pixel-only training path")

    monkeypatch.setattr(mario_module.retro.data, "GameData", reject)
    screen = make_pixel_env(config)
    initial, meta = screen.reset(options=eval_openings("base")[0])
    assert meta == {}
    for i in range(400):
        frame = screen.step_frame(i % screen.action_space.n)
        assert np.all(frame == (int(initial[0, 0]) + 6 * (i + 1)) % 256)
    assert not hasattr(screen, "step") and not hasattr(screen, "snapshot")
    screen.close()


@pytest.mark.rom
@pytest.mark.parametrize("method", ["rnd", "episodic", "dynamics", "control", "goals"])
def test_fixed_budget_resume_no_emulator_state(tmp_path, method):
    cfg = load_config(Path(f"configs/intrinsic_{method}.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(width=32, heads=2, layers=1, context=3)
    cfg["algorithm"].update(minibatch=8, epochs=1)
    cfg["train"].update(envs=2, horizon=8, updates=2, save_every=1)
    run_experiment(cfg, tmp_path / "full", "cpu")
    cfg["train"]["updates"] = 1
    run_experiment(cfg, tmp_path / "resumed", "cpu")
    cfg["train"]["updates"] = 2
    run_experiment(cfg, tmp_path / "resumed", "cpu", tmp_path / "resumed/latest.pt")
    a, b = [
        torch.load(tmp_path / name / "latest.pt", weights_only=True) for name in ("full", "resumed")
    ]
    assert a["source"] == b["source"] == "pixels" and not {
        "env_states",
        "recent",
        "episodes",
    }.intersection(a)
    for part in ("model", "reward"):
        torch.testing.assert_close(a[part], b[part], atol=0, rtol=0)


def test_mixed_reward_combines_extrinsic_and_intrinsic():
    reward_source = build_reward(
        {
            "type": "mixed",
            "extrinsic_weight": 2.0,
            "intrinsic_weight": 0.5,
            "intrinsic": {"type": "episodic", "scale": 1.0},
        },
        (8, 8),
        4,
        torch.device("cpu"),
    )
    assert not reward_source.pixels_only and reward_source.needs_video
    video = torch.randint(0, 256, (5, 2, 8, 8), dtype=torch.uint8)
    ext = torch.ones((4, 2))
    rollout = RolloutData(
        frames=torch.zeros((8, 2, 8, 8), dtype=torch.uint8),
        previous=torch.zeros((8, 2), dtype=torch.long),
        actions=torch.zeros(8, dtype=torch.long),
        logps=torch.zeros(8),
        values=torch.zeros((4, 2)),
        dones=torch.zeros((4, 2), dtype=torch.bool),
        bootstrap=torch.zeros(2),
        extrinsic_rewards=ext,
        outcomes=[],
        video=video,
    )
    rewards, stats = reward_source.compute(rollout)
    assert rewards.shape == (4, 2) and torch.isfinite(rewards).all()
    assert stats["extrinsic_mean"] == 1.0 and "mean_coverage" in stats


def test_dynamics_uses_only_causal_features_and_scores_before_fit():
    x = torch.rand(9, 3, 48)
    actions = torch.randint(0, 5, (24,))
    model = ForwardDynamics((12, 16), 5)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    delta = x[1:] - x[:-1]
    previous = torch.cat((torch.zeros_like(x[:1]), delta[:-1]), dim=0)
    context = torch.cat((x[:-1] - 0.5, previous), -1).flatten(0, 1) * 4
    active, passive = model.prediction_errors(context, actions, delta.flatten(0, 1) * 4)
    a2, b2 = model.prediction_errors(context, (actions + 1) % 5, delta.flatten(0, 1) * 4)
    torch.testing.assert_close(passive, b2)
    assert not torch.equal(active, a2)
    novelty = episodic_novelty(x)
    bonus, stats = model.score_and_update(x, actions, novelty, opt, use_controllability=True)
    assert not bonus.requires_grad and bonus.shape == (8, 3)
    assert stats["forecast_mse"] == pytest.approx(active.detach().mean().item())
    assert torch.isfinite(bonus).all() and bonus.min() >= 0


def test_metric_recovery_preserves_only_committed_updates(tmp_path):
    path = tmp_path / "metrics.jsonl"
    ok = '{"iteration":1}\n'
    extra = '{"iteration":2}\n{"iteration":'
    path.write_text(ok + extra)
    reconcile_metrics(path, 1)
    assert path.read_text() == ok
    assert (tmp_path / "interrupted.jsonl").read_text() == extra


@pytest.mark.parametrize("size", [(28, 30), (56, 60), (112, 120)])
def test_gray_matches_original_resize_exactly(size):
    rng = np.random.default_rng(901)
    x = rng.integers(0, 256, (4, 224, 240), dtype=np.uint8)
    expected = np.stack(
        [np.asarray(Image.fromarray(frame).resize(size[::-1], Image.Resampling.BOX)) for frame in x]
    )
    actual = reduce_gray(torch.from_numpy(x), size)
    np.testing.assert_array_equal(actual.numpy(), expected)
    with pytest.raises(ValueError):
        reduce_gray(torch.from_numpy(x), (13, 17))


@pytest.mark.parametrize("context", [1, 4, 16, 32])
def test_chunked_attention_logits_gradients_and_boundaries(context):
    torch.manual_seed(7)
    envs, t, h, w = 3, 12, 14, 15
    model = Agent((28, 30), 5, context, 32, 2, 2, input_size=(h, w), visual_grid=(4, 4))
    video = torch.randint(0, 256, (t, envs, h, w), dtype=torch.uint8)
    inputs = torch.randint(0, 5, (t, envs))
    inputs[0] = -1
    frames = history_windows(video, context, 0)
    prev = history_windows(inputs, context, -2)
    for time in (0, 3, 11):
        for i in range(envs):
            actual = frames[time * envs + i]
            real = video[max(0, time - context + 1) : time + 1, i]
            assert torch.equal(actual[-len(real) :], real)
            assert not actual[: -len(real)].count_nonzero()
            assert prev[time * envs + i, : -len(real)].eq(-2).all()
    ids = torch.arange(t * envs).reshape(t, envs).T.reshape(-1, 4)[[4, 0, 2, 7]]
    a, b = model(frames[ids.flatten()], prev[ids.flatten()])
    (a.sum() + b.sum()).backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad()
    c, d = chunked_forward(model, frames, prev, ids)
    (c.sum() + d.sum()).backward()
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=3e-5)


def test_chunk_windows_do_not_mix_episodes_or_inflate_storage():
    x = torch.arange(64 * 4 * 16 * 16).reshape(64, 4, 16, 16)
    windows = history_windows(x, 32, 0)
    assert windows.shape == (256, 32, 16, 16)
    assert windows.untyped_storage().nbytes() == (64 + 31) * 4 * 16 * 16 * x.element_size()
    assert torch.equal(windows[128, :, 0, 0], x[1:33, 0, 0, 0])


def test_score_sensor_independent_of_input_size():
    class Camera:
        count = 2

        def reset(self, seed):
            self.rng = np.random.default_rng(seed)
            return self.step_frames([])

        def step_frames(self, actions):
            return self.rng.integers(256, size=(2, 32, 48), dtype=np.uint8)

    videos = []
    for size in ((8, 12), (16, 24), (32, 48)):
        model = Agent((32, 48), 5, 4, 32, 1, 2, input_size=size, visual_grid=(2, 3))
        rollout = collect_rollout(
            Camera(),
            model,
            torch.device("cpu"),
            7,
            seed=0,
            pixels_only=True,
            video_size=(16, 24),
            compact=True,
        )
        assert rollout.frames.shape == (14, 4, *size) and rollout.values.shape == (7, 2)
        videos.append(rollout.video)
    assert torch.equal(videos[0], videos[1]) and torch.equal(videos[0], videos[2])


@pytest.mark.rom
def test_controller_boot_matches_reference_images():
    config = load_config(Path("configs/intrinsic_episodic.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cases = eval_openings("base") + eval_openings("dev")[:4]
    reference = []
    with make_env(dict(config, monitor_only=True)) as ref:
        for case in cases:
            first, _ = ref.reset(options=case)
            reference.append([first] + [ref.step(a)[0] for a in (1, 3, 6, 10, 0)])
    screen = make_pixel_env(config)
    try:
        for case, expected in zip(cases, reference, strict=True):
            first, info = screen.reset(options=case)
            assert info == {}
            actual = [first] + [screen.step_frame(a) for a in (1, 3, 6, 10, 0)]
            np.testing.assert_array_equal(actual, expected)
    finally:
        screen.close()


def test_idle_offset_preserves_training_split():
    rng = np.random.default_rng(98)
    phases = {(TRAIN_IDLE_FRAMES + sample_training_opening(rng)["frames"]) % 4 for _ in range(1024)}
    assert phases == {0, 1}
    assert all(
        c["frames"] % 4 not in phases for split in ("dev", "test") for c in eval_openings(split)
    )


def test_goal_reward_only_uses_previously_reached_images():
    goals = VisualGoalBank((8, 8), capacity=8, per_session=4)
    video = torch.rand(10, 16, 16)
    novelty = episodic_novelty(video)
    first, metrics = goals.score_and_store(video, novelty)
    torch.testing.assert_close(first, novelty)
    assert metrics["goal_count"] == 0 and int(goals.filled) == 8
    assert all((video[1:].flatten(0, 1) == g).all(1).any() for g in goals.bank)
    old = copy.deepcopy(goals)
    second, metrics = goals.score_and_store(video, novelty)
    assert metrics["goal_count"] == 8 and metrics["goal_gain"] > 0
    assert torch.isfinite(second).all()
    constant = video[:1].expand_as(video)
    no_gain, _ = old.score_and_store(constant, episodic_novelty(constant))
    assert no_gain.count_nonzero() == 0
