"""Phasic objectives and training resume."""

from pathlib import Path

import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.model import Agent
from gamegpt.training import ppo
from gamegpt.training.phasic import Phasic, optimizer_for


def test_phasic_targets_order_and_critic_isolation():
    torch.manual_seed(1)
    m = Agent((8, 8), 14, 3, 32, 1, 2)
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
    phase = Phasic(m, cfg)
    optim = optimizer_for(m, cfg)
    assert isinstance(optimizer_for(m, dict(cfg, optimizer="adamw")), torch.optim.AdamW)
    with pytest.raises(ValueError):
        optimizer_for(m, dict(cfg, optimizer="other"))
    video = torch.randint(255, (6, 2, 8, 8), dtype=torch.uint8)
    frames = torch.cat([video[i : i + 3].transpose(0, 1) for i in range(4)])
    previous = torch.zeros(8, 3, dtype=torch.long)
    with torch.no_grad():
        before = m.value.weight.clone()
        logits, values = m(frames, previous)
        pred = ppo.predict(m, (frames, previous), cfg)
        torch.testing.assert_close(pred, (logits, values))
    batch = (
        frames,
        previous,
        torch.zeros(8, dtype=torch.long),
        logits.log_softmax(1)[:, 0],
        torch.randn(8),
        torch.randn(8),
    )
    phase.update(m, optim, batch)
    assert torch.equal(m.value.weight, before) and not torch.equal(
        phase.critic.value.weight, before
    )
    stats = phase.update(m, optim, batch)
    assert "auxiliary_loss" in stats and not torch.equal(m.value.weight, before)
    assert not phase.pending and phase.finish(m, optim) is None


@pytest.mark.rom
def test_ppg_resume_mid_phase_keeps_buffer_and_optimizer(tmp_path):
    from gamegpt.training.trainer import run

    cfg = get_config(Path("configs/research.yaml"))
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires a local ROM")
    cfg["model"].update(width=32, layers=1, heads=2, context=2)
    train = cfg["train"]
    train.pop("initialize")
    train.update(
        stages=["1-1", "1-2"],
        algorithm="ppg",
        optimizer="adamw",
        phase_interval=2,
        aux_epochs=1,
        envs=2,
        horizon=4,
        minibatch=4,
        chunk_size=2,
        epochs=1,
        updates=2,
    )
    run(cfg, tmp_path / "full", "cpu")
    train["updates"] = 1
    run(cfg, tmp_path / "parts", "cpu")
    latest = tmp_path / "parts" / "latest.pt"
    assert len(torch.load(latest, weights_only=True)["phasic"]["pending"]) == 1
    train["updates"] = 2
    run(cfg, tmp_path / "parts", "cpu", latest)
    left = torch.load(tmp_path / "full" / "latest.pt", weights_only=True)
    right = torch.load(latest, weights_only=True)
    assert not right["phasic"]["pending"]
    assert "phasic" not in torch.load(tmp_path / "parts" / "policy-000002.pt", weights_only=True)
    for group in ("model", "phasic"):
        torch.testing.assert_close(left[group], right[group], atol=0, rtol=0)
