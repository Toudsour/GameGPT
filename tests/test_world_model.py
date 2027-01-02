"""Configurable Agent world-model component: eval isolation and joint RL training."""

from pathlib import Path

import numpy as np
import pytest
import torch

from gamegpt.algorithms.ppg import PPGAlgorithm
from gamegpt.algorithms.ppo import PPOAlgorithm, chunked_forward
from gamegpt.config import load_config
from gamegpt.eval import GreedyPolicy, load_policy
from gamegpt.models import Agent, build_model, weighted_frame_loss
from gamegpt.pipeline import run_experiment


def test_world_model_config_options_and_checkpoint_round_trip(tmp_path):
    torch.manual_seed(3)
    cfg = dict(context=3, width=32, layers=1, heads=2)
    plain = build_model((17, 19), 4, cfg).eval()
    assert plain.frame_head is None
    assert build_model((17, 19), 4, dict(cfg, world_model=False)).frame_head is None
    assert build_model((17, 19), 4, dict(cfg, world_model=True)).frame_head.offsets == (1,)
    assert build_model((17, 19), 4, dict(cfg, world_model={"offsets": [6]})).frame_head.offsets == (
        6,
    )
    with pytest.raises(ValueError, match="not both"):
        Agent((17, 19), 4, **cfg, world_model=True, frame_offsets=[1, 6])

    frames = torch.randint(256, (2, 3, 17, 19), dtype=torch.uint8)
    previous = torch.tensor([[-2, -1, 0], [-1, 3, 1]])
    actions = torch.tensor([0, 1])
    original = plain(frames, previous)
    plain.add_frame_head((1, 6))
    logits, value, pred = plain(frames, previous, actions=actions)
    torch.testing.assert_close((logits, value), original, atol=0, rtol=0)
    torch.testing.assert_close(pred, plain.predict_change(frames, previous, actions))
    assert pred.shape == (2, 2, 17, 19) and pred.abs().max() <= 1
    assert not torch.equal(pred, plain.predict_change(frames, previous, actions + 1))

    path = tmp_path / "wm.pt"
    config = dict(env={"name": "toy"}, model=dict(cfg, world_model={"offsets": [1, 6]}))
    torch.save(dict(shape=(17, 19), actions=4, config=config, model=plain.state_dict()), path)
    loaded, _, _ = load_policy(path, "cpu")
    torch.testing.assert_close(loaded(frames, previous), original, atol=0, rtol=0)
    torch.testing.assert_close(loaded.predict_change(frames, previous, actions), pred)


def test_eval_policy_never_invokes_frame_head():
    model = Agent((16, 16), 4, 3, 16, 1, 2, world_model=True).eval()

    def forbid(*args, **kwargs):
        raise AssertionError("frame_head must never run during evaluation")

    model.frame_head.forward = forbid
    policy = GreedyPolicy(model, 2, "cpu")
    obs = np.zeros((2, 16, 16), dtype=np.uint8)
    assert len(policy.act(obs)) == 2


def test_chunked_world_model_forward_and_joint_ppo_ppg_updates():
    from gamegpt.algorithms.ppo import history_windows

    torch.manual_seed(11)
    model = Agent((16, 16), 5, 3, 32, 1, 2, world_model=True)
    video = torch.randint(0, 256, (4, 3, 16, 16), dtype=torch.uint8)
    inputs = torch.randint(0, 5, (4, 3))
    inputs[0] = -1
    frames = history_windows(video, 3, 0)
    prev = history_windows(inputs, 3, -2)
    actions = torch.randint(0, 5, (12,))
    ids = torch.arange(12).view(4, 3).T.reshape(-1, 2)
    logits, val, pred = model(
        frames[ids.flatten()], prev[ids.flatten()], actions=actions[ids.flatten()]
    )
    c_logits, c_val, c_pred = chunked_forward(
        model, frames, prev, ids, actions=actions[ids.flatten()]
    )
    torch.testing.assert_close(c_logits, logits)
    torch.testing.assert_close(c_val, val)
    torch.testing.assert_close(c_pred, pred)

    with torch.no_grad():
        logp = model(frames, prev)[0].log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    batch = (frames, prev, actions, logp, torch.randn(12), torch.randn(12))
    targets = (
        torch.randint(0, 256, (12, 16, 16), dtype=torch.uint8),
        torch.ones(12, dtype=torch.bool),
    )
    cfg = dict(
        learning_rate=1e-3,
        epochs=1,
        envs=3,
        horizon=4,
        minibatch=12,
        chunk_size=2,
        clip=0.2,
        entropy=0.01,
        value_weight=0.5,
        target_kl=0.5,
        grad_clip=1.0,
        world_model_weight=0.2,
    )
    before_head = model.frame_head.action.weight.detach().clone()
    stats = PPOAlgorithm(model, cfg).update(model, batch, world_model_targets=targets)
    assert stats["world_model_loss"] > 0
    assert not torch.equal(model.frame_head.action.weight, before_head)

    ppg = PPGAlgorithm(model, dict(cfg, phase_interval=2, aux_epochs=1))
    assert ppg.critic.frame_head is None
    ppg_stats = ppg.update(model, batch, world_model_targets=targets)
    assert ppg_stats["world_model_loss"] > 0
    assert weighted_frame_loss(torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4)) == 0


@pytest.mark.rom
def test_pipeline_jointly_trains_world_model_head_without_separate_script(tmp_path):
    cfg = load_config(Path("configs/ppo.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(width=32, layers=1, heads=2, context=2, world_model=True)
    cfg["algorithm"].update(minibatch=4, chunk_size=2, epochs=1, world_model_weight=0.1)
    cfg["train"].update(stages=["1-1", "1-2"], envs=2, horizon=4, updates=1, save_every=1)
    cfg["env"]["max_steps"] = 8
    model, _ = run_experiment(cfg, tmp_path / "wm_run", "cpu")
    assert model.frame_head is not None
    metrics = (tmp_path / "wm_run" / "metrics.jsonl").read_text()
    assert '"world_model_loss":' in metrics
