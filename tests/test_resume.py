from pathlib import Path

import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.training.trainer import run


@pytest.mark.rom
def test_interrupted_training_matches_continuous_training(tmp_path):
    config = get_config(Path("configs/legacy.yaml"))
    if not Path(config["env"]["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    config["model"].update(width=32, heads=2, layers=1, context=3)
    config["train"].update(envs=2, horizon=6, updates=2, minibatch=6, epochs=1, save_every=1)
    config["env"]["max_steps"] = 8
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    run(config, continuous, "cpu")
    config["train"]["updates"] = 1
    run(config, resumed, "cpu")
    config["train"]["updates"] = 2
    run(config, resumed, "cpu", resumed / "latest.pt")
    a, b = [torch.load(f / "latest.pt", weights_only=True) for f in (continuous, resumed)]
    assert a["iteration"] == b["iteration"] == 2
    assert a["episodes"] == b["episodes"] == 2
    assert a["recent"] == b["recent"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    for key in ("frames", "previous", "rng"):
        assert torch.equal(a[key], b[key])
