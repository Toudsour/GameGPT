"""Counterfactual two-action world-model training and joint PPO tests."""

import sys
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gamegpt.algorithms import counterfactual, rl_trainer
from gamegpt.algorithms.counterfactual import (
    ActionPairBatch,
    collect_action_pairs,
    evaluate_action_pairs,
    fit_paired_head,
    make_pair_replay,
    paired_effect_loss,
)
from gamegpt.models import Agent


def test_checking_validation_between_epochs_does_not_change_training():
    model = Agent((16, 16), 3, 2, 16, 1, 2, frame_offsets=[1, 6]).eval()
    reference = deepcopy(model)
    pairs = ActionPairBatch(
        torch.randint(256, (3, 2, 16, 16), dtype=torch.uint8),
        torch.tensor([[-1, 1]] * 3),
        torch.tensor([[0, 1], [1, 2], [2, 0]]),
        torch.randint(256, (3, 2, 2, 16, 16), dtype=torch.uint8),
    )
    seen = []

    def check(epoch, loss):
        assert model.frame_head.training
        evaluate_action_pairs(model, pairs, 2)
        seen.append((epoch, loss))

    torch.manual_seed(61)
    curve = fit_paired_head(reference, pairs, 3, 2, 0.001)
    torch.manual_seed(61)
    fit_paired_head(model, pairs, 3, 2, 0.001, on_epoch=check)
    assert seen == list(enumerate(curve, start=1))
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("joint_only", [False, True])
def test_ppo_starts_from_the_supplied_checkpoint(tmp_path, monkeypatch, joint_only):
    cfg = dict(context=2, width=16, layers=1, heads=2, frame_offsets=[1, 6])
    model = Agent((16, 16), 3, **cfg)
    config = dict(model=cfg, env=dict(name="toy", repeat=6), train={})
    init, out = tmp_path / "initial.pt", tmp_path / "run"
    torch.save(dict(model=model.state_dict(), config=config, shape=(16, 16), actions=3), init)
    digest = sha256(init.read_bytes()).hexdigest()
    arms = []

    def fake_online(config, pool, device, *, aux_loss_fn):
        train = config["train"]
        assert train["initialize"] == str(init) and train["initialize_sha256"] == digest
        arms.append((train["updates"], train["replay_weight"], aux_loss_fn is not None))
        return model, {}

    monkeypatch.setattr(rl_trainer, "run_online_loop", fake_online)
    monkeypatch.setattr(
        counterfactual, "VecEnv", lambda *a, **kw: nullcontext(SimpleNamespace(count=32))
    )
    monkeypatch.setattr(
        counterfactual, "collect_action_pairs", lambda *a: SimpleNamespace(frames=torch.zeros(1))
    )
    monkeypatch.setattr(counterfactual, "evaluate_action_pairs", lambda *a: {})
    monkeypatch.setattr(
        counterfactual, "fit_paired_head", lambda *a, **kw: pytest.fail("retrained head")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "counterfactual",
            "--init",
            str(init),
            "--output",
            str(out),
            "--epochs",
            "0",
            "--updates",
            "64",
            "--device",
            "cpu",
        ],
    )
    if joint_only:
        sys.argv.append("--joint-only")
    counterfactual.main()
    expected = [(64, 0, False), (64, 0.1, True)]
    assert arms == (expected[1:] if joint_only else expected)
    assert not (out / "paired.pt").exists()


def test_alternative_never_enters_history_even_if_it_terminates():
    class Pool:
        count, shape, actions = 1, (16, 16), 4

        def call(self, command, args):
            def image(t):
                return np.full(self.shape, t, dtype=np.uint8)

            if command == "begin":
                self.t = 0
                return [(image(args[0]), {})]
            assert command == "frame_branches"
            assert args[0][0] != args[0][1]
            self.t += 1
            if self.t == 4:
                return [None]
            alt = None if self.t == 2 else (image(201), image(206))
            return [((image(6 * self.t - 5), image(6 * self.t)), alt)]

    model = Agent(Pool.shape, 4, 3, 16, 1, 2, frame_offsets=[1, 6])
    with torch.no_grad():
        model.policy.bias[2] = 100
    data = collect_action_pairs(model, Pool(), [0, 42], steps=5, seed=9)
    assert data.frames[:, :, 0, 0].tolist() == [[0, 0, 0], [0, 6, 12], [0, 0, 42], [42, 6, 12]]
    assert data.previous.tolist() == [[-2, -2, -1], [-1, 2, 2]] * 2
    assert data.actions[:, 0].eq(2).all() and data.actions[:, 1].ne(2).all()
    assert data.future[:, 0, :, 0, 0].tolist() == [[1, 6], [13, 18]] * 2
    assert data.future[:, 1, :, 0, 0].tolist() == [[201, 206]] * 4


def test_shared_forecasts_are_order_independent_and_replay_reaches_the_backbone():
    torch.manual_seed(127)
    model = Agent((17, 19), 5, 3, 32, 1, 2, frame_offsets=[1, 6])
    frames = torch.randint(256, (4, 3, 17, 19), dtype=torch.uint8)
    previous = torch.tensor([[-1, 1, 4]] * 4)
    choices = torch.tensor([[0, 1], [2, 1], [1, 4], [4, 3]])
    pred = model.predict_change(frames, previous, choices)
    for i in range(2):
        torch.testing.assert_close(
            pred[:, i], model.predict_change(frames, previous, choices[:, i])
        )
    torch.testing.assert_close(
        model.predict_change(frames, previous, choices.flip(1)), pred.flip(1)
    )
    future = torch.randint(256, pred.shape, dtype=torch.uint8)
    data = ActionPairBatch(frames, previous, choices, future)
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    fit_paired_head(model, data, 1, 2, 0.001)
    assert all(
        torch.equal(frozen[k], v)
        for k, v in model.state_dict().items()
        if not k.startswith("frame_head.")
    )
    assert not torch.equal(frozen["frame_head.action.weight"], model.frame_head.action.weight)
    model.requires_grad_(True).zero_grad(set_to_none=True)
    state = torch.get_rng_state()
    make_pair_replay(data, 3, 18)(model).backward()
    assert torch.equal(torch.get_rng_state(), state)
    assert model.vision[0].weight.grad.abs().max() > 0
    assert model.blocks[0].qkv.weight.grad.abs().max() > 0
    assert model.frame_head.action.weight.grad.abs().max() > 0
    assert model.policy.weight.grad is None and model.value.weight.grad is None


def test_penalty_uses_agreement_between_actions_even_if_the_screen_moves():
    class Predictor:
        def predict_change(self, frames, previous, actions):
            return actions[:, :, None, None, None].float().expand(-1, -1, 2, 1, 1) / 2

    frames = torch.zeros(1, 1, 1, 1, dtype=torch.uint8)
    future = torch.full((1, 2, 2, 1, 1), 100, dtype=torch.uint8)
    data = ActionPairBatch(frames, torch.zeros(1, 1), torch.tensor([[0, 1]]), future)
    for changes in range(3):
        future[:, 1, :changes] = 200
        extra = paired_effect_loss(Predictor(), data, 2) - paired_effect_loss(Predictor(), data)
        assert extra.item() == pytest.approx((2 - changes) / 2)


@pytest.mark.parametrize("scale,accuracy", [(1, 1), (0, 0.5), (-1, 0)])
def test_assignment_only_counts_states_with_distinct_outcomes(scale, accuracy):
    class Predictor(torch.nn.Module):
        frame_head = SimpleNamespace(offsets=(1, 6))

        def predict_change(self, frames, previous, actions):
            out = torch.zeros(len(frames), 2, 2, 1, 1)
            out[:, :, 1, 0, 0] = actions * scale * (64 / 255)
            return out

    frames = torch.full((3, 1, 1, 1), 128, dtype=torch.uint8)
    choices = torch.tensor([[0, 1], [1, 0], [0, 1]])
    targets = torch.full((3, 2, 2, 1, 1), 128, dtype=torch.uint8)
    targets[:2, :, 1, 0, 0] += (64 * choices[:2]).byte()
    data = ActionPairBatch(frames, torch.zeros(3, 1), choices, targets)
    result = evaluate_action_pairs(Predictor(), data, batch_size=2)
    assert result["1"]["distinct"] == 0 and result["1"]["assignment"] is None
    assert result["1"]["changed_effect_mae"] is None
    assert result["6"]["distinct"] == 2 and result["6"]["assignment"] == accuracy
    assert result["6"]["changed_effect_mae"] == pytest.approx((1 - scale) * 64 / 255, abs=1e-6)
    assert result["6"]["effect_mae"] == pytest.approx((2 * (1 - scale) + abs(scale)) * 64 / 765)
