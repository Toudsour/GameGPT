"""Online RL stage scheduling, warm-start verification and exact checkpoint resume."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gamegpt.algorithms.rl_trainer import (
    initialize_policy,
    stage_schedule,
    summarize_by_stage,
    train_rl,
)
from gamegpt.config import load_config
from gamegpt.envs import mario
from gamegpt.envs.vec_env import VecEnv
from gamegpt.eval.runner import evaluate_suite
from gamegpt.models import Agent


def base_config():
    return load_config(Path("configs/ppo.yaml"))


def test_uniform_schedule_and_balanced_assignments():
    cfg = base_config()
    assert stage_schedule(cfg) == list(mario.STAGES)
    cfg["train"].update(stages=["1-1", "8-4"], envs=4)
    assert stage_schedule(cfg) == ["1-1", "8-4"] * 2
    for stages in ([], ["1-1", "9-1"], ["1-1", "1-2", "1-3"], "other"):
        cfg["train"]["stages"] = stages
        with pytest.raises(ValueError, match="stages"):
            stage_schedule(cfg)
    with pytest.raises(ValueError):
        VecEnv({}, 1, stages=["1-1"], pixels_only=True)
    with pytest.raises(ValueError):
        VecEnv({}, 2, stages=["1-1"])


def test_training_counts_original_stage_after_transition():
    result = summarize_by_stage(
        [
            dict(stage="2-4", world=3, level=1, success=True, reason="success", progress=2200),
            dict(stage="2-4", success=False, reason="death", progress=700),
        ]
    )
    assert result == {"2-4": dict(episodes=2, wins=1, death=1, progress=2900, max_progress=2200)}


def test_verified_warm_start(tmp_path):
    cfg = base_config()
    cfg["model"].update(context=2, width=16, heads=1, layers=1)
    pool = SimpleNamespace(actions=14, shape=(56, 60))
    a, b = [Agent(pool.shape, pool.actions, **cfg["model"]) for _ in range(2)]
    path = tmp_path / "seed.pt"
    torch.save(dict(config=cfg, model=a.state_dict(), shape=pool.shape, actions=pool.actions), path)
    cfg["train"].update(initialize=str(path))
    with pytest.raises(ValueError, match="digest"):
        initialize_policy(b, pool, cfg)
    cfg["train"]["initialize_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    initialize_policy(b, pool, cfg)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    pool.actions = 13
    with pytest.raises(ValueError, match="Incompatible"):
        initialize_policy(b, pool, cfg)


@pytest.mark.rom
def test_interrupted_single_stage_training_matches_continuous(tmp_path):
    cfg = base_config()
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    cfg["model"].update(width=32, heads=2, layers=1, context=3)
    cfg["train"].pop("stages", None)
    cfg["train"].update(
        envs=2, horizon=6, updates=2, minibatch=6, chunk_size=2, epochs=1, save_every=1
    )
    cfg["env"]["max_steps"] = 8
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    train_rl(cfg, continuous, "cpu")
    cfg["train"]["updates"] = 1
    train_rl(cfg, resumed, "cpu")
    cfg["train"]["updates"] = 2
    train_rl(cfg, resumed, "cpu", resumed / "latest.pt")
    a, b = [torch.load(f / "latest.pt", weights_only=True) for f in (continuous, resumed)]
    assert a["iteration"] == b["iteration"] == 2
    assert a["episodes"] == b["episodes"] == 2
    assert a["recent"] == b["recent"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    for key in ("frames", "previous", "rng"):
        assert torch.equal(a[key], b[key])


@pytest.mark.rom
def test_multi_stage_snapshot_resume_and_interleaved_suite(tmp_path):
    cfg = base_config()
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(context=3, width=32, layers=1, heads=2)
    cfg["train"].update(
        stages=["1-1", "8-4"],
        envs=2,
        horizon=6,
        updates=2,
        minibatch=6,
        chunk_size=2,
        epochs=1,
        save_every=1,
    )
    cfg["env"]["max_steps"] = 8
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    train_rl(cfg, continuous, "cpu")
    cfg["train"]["updates"] = 1
    train_rl(cfg, resumed, "cpu")
    with (resumed / "metrics.jsonl").open("a") as f:
        f.write('{"iteration":2}\n{"iteration"')
    cfg["train"]["updates"] = 2
    train_rl(cfg, resumed, "cpu", resumed / "latest.pt")
    metrics = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in metrics] == [1, 2]
    assert len((resumed / "interrupted.jsonl").read_text().splitlines()) == 2
    assert {s: r["timeout"] for s, r in metrics[1]["by_stage"].items()} == {"1-1": 1, "8-4": 1}
    a, b = [torch.load(d / "latest.pt", weights_only=True) for d in (continuous, resumed)]
    assert a["recent"] == b["recent"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    summary = evaluate_suite(
        [resumed / "policy-000002.pt"], tmp_path / "dev", "cpu", count=4, stages=["1-1", "8-4"]
    )
    assert summary["finished"] and summary["policies"][0]["attempts"] == 8
    record = json.loads((tmp_path / "dev" / summary["policies"][0]["record"]).read_text())
    assert record["results"]["8-4"]["base"]["world"] == 8
    assert record["results"]["1-1"]["base"]["world"] == 1
