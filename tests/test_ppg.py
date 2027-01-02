"""Phasic Policy Gradient (PPG) phases, critic isolation and resume."""

from pathlib import Path

import pytest
import torch

from gamegpt.algorithms import ppo
from gamegpt.algorithms.ppg import PPGAlgorithm, build_optimizer
from gamegpt.config import load_config
from gamegpt.models import Agent
from gamegpt.pipeline import run_experiment


def test_ppg_targets_order_and_critic_isolation():
    torch.manual_seed(1)
    model = Agent((8, 8), 14, 3, 32, 1, 2)
    cfg = dict(
        learning_rate=1e-4,
        phase_interval=2,
        aux_epochs=1,
        epochs=1,
        horizon=4,
        envs=2,
        chunk_size=2,
        grad_clip=0.5,
        minibatch=4,
        clip=0.2,
        entropy=0.01,
        target_kl=0.2,
    )
    ppg = PPGAlgorithm(model, cfg)
    assert isinstance(build_optimizer(model, dict(cfg, optimizer="adamw")), torch.optim.AdamW)
    with pytest.raises(ValueError):
        build_optimizer(model, dict(cfg, optimizer="other"))
    video = torch.randint(255, (6, 2, 8, 8), dtype=torch.uint8)
    frames = torch.cat([video[i : i + 3].transpose(0, 1) for i in range(4)])
    previous = torch.zeros(8, 3, dtype=torch.long)
    with torch.no_grad():
        before = model.value.weight.clone()
        logits, values = model(frames, previous)
        pred = ppo.predict_batch(model, (frames, previous), cfg)
        torch.testing.assert_close(pred, (logits, values))
    batch = (
        frames,
        previous,
        torch.zeros(8, dtype=torch.long),
        logits.log_softmax(1)[:, 0],
        torch.randn(8),
        torch.randn(8),
    )
    ppg.update(model, batch)
    assert torch.equal(model.value.weight, before) and not torch.equal(
        ppg.critic.value.weight, before
    )
    stats = ppg.update(model, batch)
    assert "auxiliary_loss" in stats and not torch.equal(model.value.weight, before)
    assert not ppg.pending and ppg.finish(model) is None


@pytest.mark.rom
def test_ppg_resume_mid_phase_keeps_buffer_and_optimizer(tmp_path):
    cfg = load_config(Path("configs/ppg.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires a local ROM")
    cfg["model"].update(width=32, layers=1, heads=2, context=2)
    cfg["algorithm"].update(
        phase_interval=2,
        aux_epochs=1,
        minibatch=4,
        chunk_size=2,
        epochs=1,
    )
    cfg["train"].update(stages=["1-1", "1-2"], envs=2, horizon=4, updates=2, save_every=1)
    run_experiment(cfg, tmp_path / "full", "cpu")
    cfg["train"]["updates"] = 1
    run_experiment(cfg, tmp_path / "parts", "cpu")
    latest = tmp_path / "parts" / "latest.pt"
    assert len(torch.load(latest, weights_only=True)["algorithm"]["pending"]) == 1
    cfg["train"]["updates"] = 2
    run_experiment(cfg, tmp_path / "parts", "cpu", latest)
    left = torch.load(tmp_path / "full" / "latest.pt", weights_only=True)
    right = torch.load(latest, weights_only=True)
    assert not right["algorithm"]["pending"]
    assert "algorithm" not in torch.load(tmp_path / "parts" / "policy-000002.pt", weights_only=True)
    for group in ("model", "algorithm"):
        torch.testing.assert_close(left[group], right[group], atol=0, rtol=0)
