"""Atomic writes and offline averaging of policy snapshots from one training run."""

from pathlib import Path

import torch


def save_atomic(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def average_policies(run: Path, steps: list[int], output: Path):
    """Give each selected update equal weight and produce a single inference policy."""
    if len(steps) < 2 or sorted(set(steps)) != steps:
        raise ValueError("Choose at least two distinct updates in ascending order.")
    if output.suffix != ".pt" or output.exists():
        raise ValueError("Choose a new .pt output file.")
    average = None
    for n, step in enumerate(steps, start=1):
        path = run / f"policy-{step:06d}.pt"
        policy = torch.load(path, map_location="cpu", weights_only=True)
        if policy["iteration"] != step or "optimizer" in policy or "averaged_steps" in policy:
            raise ValueError(f"Expected an original policy at update {step}.")
        signature = (
            policy.get("source"),
            policy["config"].get("intrinsic"),
            policy["config"]["env"],
            policy["config"]["model"],
            policy["shape"],
            policy["actions"],
        )
        if average is None:
            average = policy["model"]
            reference = signature
        else:
            if signature != reference or average.keys() != policy["model"].keys():
                raise ValueError(f"Incompatible policy in {path}.")
            for key, tensor in average.items():
                tensor.lerp_(policy["model"][key], 1 / n)
    policy["model"] = average
    policy["averaged_steps"] = steps
    output.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(policy, output)
