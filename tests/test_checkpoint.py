import pytest
import torch

from gamegpt.checkpoint import average_policies, save_atomic


def test_policy_average_keeps_one_network_and_provenance(tmp_path):
    output = tmp_path / "selected.pt"
    for i in (2, 4, 9):
        policy = dict(
            model={"w": torch.tensor([float(i), 2.0])},
            iteration=i,
            config=dict(env={"name": "synthetic"}, model={}),
            shape=(32, 40),
            actions=4,
        )
        save_atomic(policy, tmp_path / f"policy-{i:06d}.pt")
    average_policies(tmp_path, [2, 4, 9], output)
    result = torch.load(output, weights_only=True)
    assert result["averaged_steps"] == [2, 4, 9]
    torch.testing.assert_close(result["model"]["w"], torch.tensor([5.0, 2.0]))
    with pytest.raises(ValueError, match="new"):
        average_policies(tmp_path, [2, 4], output)
    with pytest.raises(ValueError, match="distinct"):
        average_policies(tmp_path, [2, 2], tmp_path / "dup.pt")


def test_research_export_and_aggregate_report_agree():
    """Verify the optional research pair without distributing game recordings."""
    import json
    from hashlib import sha256
    from pathlib import Path

    from gamegpt.envs.mario import PROFILES, STAGES, start_cases
    from gamegpt.inference import load_policy

    path = Path("checkpoints/mario-research.pt")
    report = Path("results/mario-research.json")
    if not path.exists() and not report.exists():
        pytest.skip("The single-policy release archive omits the optional research pair")
    data = json.loads(report.read_text())
    model, env, digest = load_policy(path, "cpu")
    assert digest == data["sha256"]
    assert (
        data["reference"]["sha256"] == sha256(Path("checkpoints/best.pt").read_bytes()).hexdigest()
    )
    assert data["split"] == "test" and data["protocol"]["strategy"] == "greedy"
    cases = start_cases("test") + start_cases("base")
    assert (
        data["protocol"]["cases_sha256"]
        == sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    )
    assert data["protocol"]["controls"] == env["controls"]
    assert data["protocol"]["parameters"] == sum(p.numel() for p in model.parameters())
    for result in (data, data["reference"]):
        s = result["suite"]
        c = result["campaign"]
        assert s["base"] == c["base"] == len(STAGES)
        assert s["cases"] == c["cases"] == 128 and s["attempts"] == 4096
        stage_wins = s["groups"]["stage_wins"]
        assert list(stage_wins) == list(STAGES)
        assert s["wins"] == sum(stage_wins.values()) == sum(s["groups"]["by_world"])
        assert s["coverage"] == sum(v > 0 for v in stage_wins.values())
        assert s["groups"]["minimum_rate"] == min(stage_wins.values()) / 128
        assert c["wins"] == c["histogram"].get("32", 0)
        assert sum(c["histogram"].values()) == 128
        assert sum(int(k) * v for k, v in c["histogram"].items()) == 128 * c["depth"]
        for metric in (s, c):
            assert "episodes" not in metric
            assert sum(metric["groups"][p]["wins"] for p in PROFILES) == metric["wins"]
    for kind, key, denom in (("stage_rate", "suite", 4096), ("campaign_rate", "campaign", 128)):
        paired = data["paired"][kind]
        diff = data[key]["wins"] - data["reference"][key]["wins"]
        assert paired["improved"] - paired["regressed"] == diff
        assert paired["delta"] == pytest.approx(diff / denom)
