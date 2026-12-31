"""Frame-delta world-model head attachment, training and ablation evaluation."""

import numpy as np
import pytest
import torch

from gamegpt.algorithms.world_model import (
    TransitionBatch,
    collect_transitions,
    evaluate_frame_head,
    fit_frame_head,
    weighted_frame_loss,
)
from gamegpt.eval import load_policy
from gamegpt.models import Agent


def test_optional_head_preserves_policy_and_round_trips(tmp_path):
    torch.manual_seed(3)
    cfg = dict(context=3, width=32, layers=1, heads=2)
    model = Agent((17, 19), 4, **cfg).eval()
    frames = torch.randint(256, (2, 3, 17, 19), dtype=torch.uint8)
    previous = torch.tensor([[-2, -1, 0], [-1, 3, 1]])
    actions = torch.tensor([0, 1])
    original = model(frames, previous)
    with pytest.raises(ValueError, match="no frame"):
        model.predict_change(frames, previous, actions)
    model.add_frame_head((1, 6))
    prediction = model.predict_change(frames, previous, actions)
    assert prediction.shape == (2, 2, 17, 19)
    assert prediction.abs().max() <= 1
    assert not torch.equal(prediction, model.predict_change(frames, previous, actions + 1))
    tokens, spatial = model.encode(frames, previous, return_map=True)
    torch.testing.assert_close(tokens, model.encode(frames, previous))
    _, last = model.encode(frames[:, -1:], previous[:, -1:], return_map=True)
    torch.testing.assert_close(spatial, last)
    path = tmp_path / "forecast.pt"
    config = dict(env={"name": "toy"}, model=dict(cfg, frame_offsets=[1, 6]))
    torch.save(dict(shape=(17, 19), actions=4, config=config, model=model.state_dict()), path)
    loaded, _, _ = load_policy(path, "cpu")
    torch.testing.assert_close(loaded(frames, previous), original, atol=0, rtol=0)
    torch.testing.assert_close(loaded.predict_change(frames, previous, actions), prediction)


def test_signed_targets_weights_and_pixel_metrics():
    current = torch.tensor([[[255, 0]]], dtype=torch.uint8)
    future = torch.tensor([[[[0, 0]], [[255, 255]]]], dtype=torch.uint8)
    data = TransitionBatch(torch.zeros(1), torch.zeros(1), current, torch.zeros(1), future)
    expected = torch.tensor([[[[-1.0, 0.0]], [[0.0, 1.0]]]])
    torch.testing.assert_close(data.delta(), expected)
    assert weighted_frame_loss(expected, data.delta()) == 0
    assert weighted_frame_loss(expected * 0, data.delta()) > weighted_frame_loss(
        expected * 0, data.delta(), alpha=0
    )

    class Perfect(torch.nn.Module):
        offsets = (1, 6)

        def forward(self, *inputs):
            return expected

    scores = evaluate_frame_head(Perfect(), data, batch_size=2, seed=42)
    for offset in ("1", "6"):
        assert scores["copy"][offset]["mae"] == 0.5
        assert scores["copy"][offset]["changed_mae"] == 1.0
        assert scores["forecast"][offset]["mse"] == 0


def test_input_shuffles_leave_targets_and_other_conditions_intact():
    class Separate(torch.nn.Module):
        offsets = (1, 6)

        def forward(self, hidden, spatial, current, actions):
            return torch.stack((hidden, actions), dim=1)[:, :, None, None].float()

    bits = torch.arange(32) % 2
    current = torch.zeros((32, 1, 1), dtype=torch.uint8)
    target = (255 * torch.stack((bits, 1 - bits), dim=1)).byte()[:, :, None, None]
    data = TransitionBatch(bits, current, current, 1 - bits, target)
    scores = evaluate_frame_head(Separate(), data, batch_size=7, seed=23)
    assert scores["shuffled_hidden"]["1"]["mae"] > 0
    assert scores["shuffled_hidden"]["6"]["mae"] == 0
    assert scores["shuffled_action"]["1"]["mae"] == 0
    assert scores["shuffled_action"]["6"]["mae"] > 0


def test_only_uninterrupted_transitions_train_the_head():
    class Pool:
        count, shape, actions = 2, (16, 16), 4

        def call(self, command, args):
            if command == "begin":
                self.t = 0
                return [(np.full(self.shape, value, np.uint8), {}) for value in args]
            assert command == "frame_pair"
            self.t += 1
            if self.t == 3:
                assert args[0] is None
                return [None, None]
            pair = tuple(np.full(self.shape, 6 * (self.t - 1) + t, np.uint8) for t in (1, 6))
            return [pair if self.t == 1 else None, pair]

    torch.manual_seed(42)
    model = Agent(Pool.shape, 4, 2, 32, 1, 2).eval().requires_grad_(False)
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    model.add_frame_head([1, 6])
    data = collect_transitions(model, Pool(), [0, 100], steps=5, noise=1, seed=23)
    assert data.current[:, 0, 0].tolist() == [0, 0, 6, 100, 100, 6]
    assert data.future[:, :, 0, 0].tolist() == [[1, 6], [1, 6], [7, 12]] * 2
    assert not data.hidden.requires_grad and not data.spatial.requires_grad
    frames = data.current[torch.tensor([[1, 2], [2, 3]])]
    prior = torch.tensor([[-1, data.actions[1].item()], [-2, -1]])
    torch.testing.assert_close(
        model.policy_features(model.encode(frames, prior)), data.hidden[[2, 3]]
    )
    initial = model.frame_head.action.weight.clone()
    fit_frame_head(model.frame_head, data, epochs=1, batch_size=4, learning_rate=0.001)
    assert not torch.equal(initial, model.frame_head.action.weight)
    for k, v in frozen.items():
        assert torch.equal(v, model.state_dict()[k])
