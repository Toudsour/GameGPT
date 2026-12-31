"""Offline behavior cloning with joint frame-prediction supervision."""

from contextlib import nullcontext
from copy import deepcopy

import numpy as np
import pytest
import torch

from gamegpt.algorithms.bc import chunked_bc_forward, train_bc
from gamegpt.algorithms.counterfactual import combine_replay_objectives
from gamegpt.algorithms.world_model import weighted_frame_loss
from gamegpt.data import Demo, FrameTargets, TrajectoryCorpus, dataset, pack_trajectories
from gamegpt.envs.controls import LAYOUTS
from gamegpt.envs.openings import eval_openings
from gamegpt.models import Agent


def test_forecast_capture_keeps_terminal_labels_and_excludes_stage_changes(monkeypatch):
    def image(value):
        return np.full((4, 4), value, dtype=np.uint8)

    class Game:
        def reset(self, *, options):
            return image(0), {}

        def step(self, action):
            return image(action + 6), float(action), action in (2, 4), False, {"success": True}

        def step_with_first_frame(self, action):
            return image(action + 1), self.step(action)

        def continue_stage(self):
            return image(99)

    monkeypatch.setattr(dataset, "STAGES", ("1-1", "1-2"))
    monkeypatch.setattr(dataset, "make_env", lambda cfg: nullcontext(Game()))
    row = Demo("campaign", eval_openings("base")[0], [1, 2, 3, 4])
    reference = dataset.render_demo(({}, row))
    actual, future, valid = dataset.render_demo(({}, row), capture_frames=True)
    for x, y in zip(reference, actual, strict=True):
        np.testing.assert_array_equal(x, y)
    assert actual[0][:, 0, 0].tolist() == [0, 7, 99, 9]
    assert valid.tolist() == [True, False, True, False]
    assert future[:, :, 0, 0].tolist() == [[2, 7], [0, 0], [4, 9], [0, 0]]


def make_windows():
    rng = np.random.default_rng(492)
    episodes = [
        (rng.integers(256, size=(n, 16, 16), dtype=np.uint8), np.arange(n), np.zeros(n))
        for n in (5, 4)
    ]
    targets = FrameTargets(
        torch.randint(256, (9, 2, 16, 16), dtype=torch.uint8),
        torch.tensor([True] * 4 + [False] + [True] * 3 + [False]),
        (1, 6),
    )
    corpus = TrajectoryCorpus(
        *pack_trajectories(episodes, 5, 0.99, "cpu"),
        LAYOUTS["release12"],
        [5, 4],
        [True, False],
        5,
        targets,
    )
    windows = corpus.build_windows(LAYOUTS["standard14"], 3)
    windows.labels[6] = -100
    windows.valid = torch.nonzero(windows.labels != -100).flatten()
    return windows


def test_cnn_and_forecast_share_initial_policy_and_exact_window_alignment():
    torch.manual_seed(314159)
    regular = Agent((16, 16), 14, 3, 32, 1, 2)
    torch.manual_seed(314159)
    model = Agent((16, 16), 14, 3, 32, 1, 2, frame_offsets=(1, 6))
    for k, weight in regular.state_dict().items():
        assert torch.equal(model.state_dict()[k], weight)
    windows = make_windows()
    where, labels, _, ids = windows.chunks(3, with_ids=True)
    inputs = windows.corpus.frames[where], windows.previous[where]
    logits, values, change = chunked_bc_forward(model, *inputs, labels.flatten())
    baseline, returns, _ = chunked_bc_forward(regular, *inputs)
    torch.testing.assert_close(logits, baseline)
    torch.testing.assert_close(values, returns)
    mask = (labels != -100) & windows.corpus.targets.valid[ids]
    assert ids[mask].tolist() == [0, 1, 2, 3, 5, 7]
    frames, previous, actions = windows.at(ids[mask])
    assert 12 in actions.tolist()
    expected = model.predict_change(frames, previous, actions)
    torch.testing.assert_close(change[mask.flatten()], expected)
    other, _, _ = chunked_bc_forward(model, *inputs, (labels.flatten() + 1) % 14)
    torch.testing.assert_close(other, logits)


def test_masked_targets_never_affect_gradients_or_the_policy_loss():
    windows = make_windows()
    model = Agent((16, 16), 14, 3, 16, 1, 2, frame_offsets=(1, 6))
    reference, baseline = deepcopy(model), deepcopy(model)
    kwargs = dict(epochs=1, learning_rate=0.00022, seed=3, chunk_size=3, batch_size=6)
    train_bc(model, windows, frame_weight=0.1, **kwargs)
    windows.corpus.targets.images[[4, 6, 8]] = 0
    train_bc(reference, windows, frame_weight=0.1, **kwargs)
    torch.testing.assert_close(reference.state_dict(), model.state_dict(), rtol=0, atol=0)
    train_bc(baseline, windows, **kwargs)
    assert not torch.equal(model.frame_head.action.weight, baseline.frame_head.action.weight)
    assert not torch.equal(model.vision[0].weight, baseline.vision[0].weight)
    prediction = torch.ones((2, 2, 4, 4), requires_grad=True)
    loss = weighted_frame_loss(
        prediction, -prediction.detach(), mask=torch.zeros(2, dtype=torch.bool)
    )
    loss.backward()
    assert loss.item() == 0 and not prediction.grad.any()
    windows.corpus.targets = None
    with pytest.raises(ValueError, match="matching captured"):
        train_bc(model, windows, frame_weight=0.1, **kwargs)


def test_ppo_arms_replay_the_same_correct_labels_with_unit_weight():
    windows = make_windows()
    policy = Agent((16, 16), 14, 3, 16, 1, 2)
    control = combine_replay_objectives(windows, 123, None, 0)
    joint = combine_replay_objectives(windows, 123, lambda net: 2.0, 0.1)
    for _ in range(3):
        a, b = control(policy), joint(policy)
        torch.testing.assert_close(b, a + 0.2)
        assert torch.autograd.grad(b, policy.policy.weight)[0].abs().max() > 0
