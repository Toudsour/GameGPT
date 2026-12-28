import json
from pathlib import Path

import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.envs import make
from gamegpt.evaluate import evaluate
from gamegpt.model import Agent


@pytest.mark.parametrize("option", [{"limit": 1}, {"freeze_frame": True}])
def test_test_set_requires_whole_episodes_with_live_observations(option):
    with pytest.raises(ValueError, match="development"):
        evaluate("unused.pt", "cpu", "test", 1, **option)


@pytest.mark.rom
def test_report_keeps_every_attempt_in_partial_final_batch(tmp_path):
    config = get_config(Path("configs/mario.yaml"))
    if not Path(config["env"]["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    config["env"]["max_steps"] = 3
    config["model"].update(width=32, heads=2, layers=1, context=3)
    with make(config["env"]) as game:
        shape = game.observation_space.shape
        actions = int(game.action_space.n)
    agent = Agent(shape, actions, **config["model"])
    path = tmp_path / "tiny.pt"
    torch.save(dict(shape=shape, actions=actions, model=agent.state_dict(), config=config), path)
    result = evaluate(path, "cpu", "dev", workers=2, limit=3, freeze_frame=True)
    assert result["summary"]["attempts"] == 3 and result["summary"]["wins"] == 0
    assert [r["index"] for r in result["episodes"]] == [0, 1, 2]
    assert all(r["reason"] == "timeout" for r in result["episodes"])
    report = json.loads((tmp_path / "tiny.dev-3-frozen.json").read_text())
    assert report["observation"] == "first_frame"
    assert report["summary"] == result["summary"]
