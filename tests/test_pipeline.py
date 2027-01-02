"""Unified ExperimentRunner: scheduling, warm-start, aux losses, dev eval and exact resume."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gamegpt import pipeline
from gamegpt.algorithms.aux import combine_aux_losses
from gamegpt.config import load_config
from gamegpt.envs import mario
from gamegpt.envs.vec_env import VecEnv
from gamegpt.models import build_model
from gamegpt.pipeline import (
    initialize_policy,
    run_experiment,
    stage_schedule,
    summarize_by_stage,
)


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


def test_combine_aux_losses_weights_and_ignores_zero_terms():
    assert combine_aux_losses([(0.0, lambda m: 1.0), (1.0, None)]) is None
    fn = combine_aux_losses(
        [(0.5, lambda m: torch.tensor(2.0)), (3.0, lambda m: torch.tensor(4.0))]
    )
    torch.testing.assert_close(fn(None), torch.tensor(13.0))


def test_verified_warm_start(tmp_path):
    cfg = base_config()
    cfg["model"].update(context=2, width=16, heads=1, layers=1)
    pool = SimpleNamespace(actions=14, shape=(56, 60))
    a, b = [build_model(pool.shape, pool.actions, cfg["model"]) for _ in range(2)]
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
    cfg["algorithm"].update(minibatch=6, chunk_size=2, epochs=1)
    cfg["train"].pop("stages", None)
    cfg["train"].update(envs=2, horizon=6, updates=2, save_every=1)
    cfg["env"]["max_steps"] = 8
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    run_experiment(cfg, continuous, "cpu")
    cfg["train"]["updates"] = 1
    run_experiment(cfg, resumed, "cpu")
    cfg["train"]["updates"] = 2
    run_experiment(cfg, resumed, "cpu", resumed / "latest.pt")
    a, b = [torch.load(f / "latest.pt", weights_only=True) for f in (continuous, resumed)]
    assert a["iteration"] == b["iteration"] == 2
    assert a["episodes"] == b["episodes"] == 2
    assert a["recent"] == b["recent"]
    meta = json.loads((continuous / "meta.json").read_text())
    assert meta["algorithm"] == "ppo" and meta["reward"] == "extrinsic" and meta["git_commit"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    for key in ("frames", "previous", "rng"):
        assert torch.equal(a[key], b[key])


@pytest.mark.rom
def test_multi_stage_snapshot_resume_and_periodic_dev_eval(tmp_path, monkeypatch):
    cfg = base_config()
    if not Path(cfg["env"]["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg["model"].update(context=3, width=32, layers=1, heads=2)
    cfg["algorithm"].update(minibatch=6, chunk_size=2, epochs=1)
    cfg["train"].update(stages=["1-1", "8-4"], envs=2, horizon=6, updates=2, save_every=1)
    cfg["env"]["max_steps"] = 8
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    run_experiment(cfg, continuous, "cpu")
    cfg["train"]["updates"] = 1
    run_experiment(cfg, resumed, "cpu")
    with (resumed / "metrics.jsonl").open("a") as f:
        f.write('{"iteration":2}\n{"iteration"')
    cfg["train"]["updates"] = 2
    run_experiment(cfg, resumed, "cpu", resumed / "latest.pt")
    metrics = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in metrics] == [1, 2]
    assert len((resumed / "interrupted.jsonl").read_text().splitlines()) == 2
    assert {s: r["timeout"] for s, r in metrics[1]["by_stage"].items()} == {"1-1": 1, "8-4": 1}
    a, b = [torch.load(d / "latest.pt", weights_only=True) for d in (continuous, resumed)]
    assert a["recent"] == b["recent"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())

    # Verify periodic dev evaluation logs eval_dev.jsonl and exports best_dev.pt.
    eval_calls = []

    def fake_eval_panel(model, env_cfg, cases, device, graph=False):
        eval_calls.append(len(cases))
        score = len(eval_calls)
        return {
            "suite": {"wins": score, "attempts": 32, "coverage": score, "base": 0},
            "campaign": {"wins": 0, "cases": 4, "depth": float(score), "base": 0},
        }

    monkeypatch.setattr(pipeline, "evaluate_panel", fake_eval_panel)
    cfg["eval"] = {"every": 1, "cases": 4}
    cfg["reward"] = {
        "type": "mixed",
        "extrinsic_weight": 1.0,
        "intrinsic_weight": 0.1,
        "intrinsic": {"type": "episodic", "scale": 0.1},
    }
    mixed_dir = tmp_path / "mixed"
    run_experiment(cfg, mixed_dir, "cpu")
    assert eval_calls == [5, 5]
    dev_rows = [json.loads(x) for x in (mixed_dir / "eval_dev.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in dev_rows] == [1, 2]
    best = torch.load(mixed_dir / "best_dev.pt", weights_only=True)
    assert best["iteration"] == 2
