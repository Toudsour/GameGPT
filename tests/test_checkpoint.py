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
