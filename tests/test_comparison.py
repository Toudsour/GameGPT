import hashlib
import json
from types import SimpleNamespace

import pytest
import yaml

from gamegpt import comparison, transfer
from gamegpt.comparison import paired_summary


def episode(i, distance, success=False):
    return dict(
        index=i,
        start={"profile": "idle", "frames": i},
        first_image=f"image-{i}",
        initial_progress=20 + i,
        progress=20 + i + distance,
        reason="success" if success else "death",
        success=success,
        steps=7,
    )


def test_paired_stats_exclude_initial_position_and_handle_ties():
    rows = [episode(0, 20), episode(1, 10), episode(2, 50, True)]
    ref = [episode(0, 5), episode(1, 30), episode(2, 50)]
    summary = paired_summary(rows, ref)
    assert summary["median_gain"] == 20 and summary["median_paired_delta"] == 0
    assert summary["wins"] == 1 and summary["rate"] == 1 / 3
    assert [summary[k] for k in ("farther", "tied", "shorter")] == [1, 1, 1]


@pytest.mark.parametrize("field", ["index", "start", "first_image", "initial_progress"])
def test_misaligned_cases_rejected(field):
    a = episode(1, 9)
    with pytest.raises(ValueError, match="Unpaired"):
        paired_summary([a], [{**a, field: None}])
    with pytest.raises(ValueError, match="Missing"):
        paired_summary([a], [])


def test_comparison_resets_actors_and_omits_control_and_base(monkeypatch, tmp_path):
    case = tmp_path / "plan.yaml"
    files = {name: str(tmp_path / name) for name in ("ref", "other")}
    case.write_text(
        yaml.safe_dump(
            dict(cohorts=dict(example=files), reference="ref", targets=["c", "d"], controls=["b"])
        )
    )
    meta = {}
    for name, filename in files.items():
        path = tmp_path / name
        path.write_text(name)
        meta[name] = dict(path=filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    env = dict(name="toy", repeat=3, max_steps=80, stall_steps=20, monitor_only=True)
    monkeypatch.setattr(
        comparison, "_policies", lambda p, d: ({"ref": "ref", "other": "other"}, meta, env.copy())
    )
    from contextlib import nullcontext

    monkeypatch.setattr(comparison, "Pool", lambda st, n: nullcontext(st["stage"]))

    def trials(model, env, group, workers, device, *, sample_seed, shared_pool):
        assert sample_seed == 10 + "abcd".index(env["stage"])
        assert shared_pool == env["stage"] and env["stall_steps"] == 81
        assert workers == 2
        return [
            episode(i, 20 if model == "ref" else 40, env["stage"] == "b" or i == 2)
            for i in range(3)
        ]

    monkeypatch.setattr(comparison, "run_trials", trials)

    # Final slot holds the base case even when it is a success.
    def inputs(split):
        return (
            [episode(2, 0)["start"]]
            if split == "base"
            else [episode(i, 0)["start"] for i in range(2)]
        )

    monkeypatch.setattr(
        comparison,
        "adapter",
        lambda _: SimpleNamespace(STAGES=("a", "b", "c", "d"), start_cases=inputs),
    )
    dest = tmp_path / "out"
    comparison.compare(case, "example", dest, "cpu", 8, no_stall=True, sample_seed=10)
    summary = json.loads((dest / "summary.json").read_text())
    assert summary["finished"] and summary["combined"]["other"]["wins"] == 0
    assert summary["combined"]["other"]["attempts"] == summary["combined"]["other"]["farther"] == 4
    assert (
        summary["results"]["b"]["ref"]["wins"] == 2
        and summary["results"]["c"]["ref"]["base_success"]
    )
    assert json.loads((dest / "d-other.json").read_text())["base"]["index"] == "base"


def test_transfer_uses_adapter_limits_for_screen_only_models(monkeypatch, tmp_path):
    path = tmp_path / "policy.pt"
    path.write_bytes(b"pixels")
    monkeypatch.setattr(
        transfer,
        "load_policy",
        lambda p, d: (None, dict(name="toy"), hashlib.sha256(p.read_bytes()).hexdigest()),
    )
    backend = SimpleNamespace(
        STAGES=("a",),
        PROFILES=("idle",),
        LIMITS=dict(max_steps=50, stall_steps=3),
        start_cases=lambda s: [episode(0, 0)["start"]],
    )
    monkeypatch.setattr(transfer, "adapter", lambda name: backend)
    monkeypatch.setattr(transfer, "run_trials", lambda *a, **kw: [episode(0, 1), episode(0, 1)])
    transfer.benchmark(path, "cpu", 1, tmp_path / "transfer")
    result = json.loads((tmp_path / "transfer/summary.json").read_text())
    assert result["stall_steps"] == 3 and result["max_steps"] == 50
