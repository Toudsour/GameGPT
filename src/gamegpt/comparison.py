"""Compare preselected policies on the same episodes, with no training feedback."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import torch
import yaml

from .envs import adapter
from .envs.pool import Pool
from .evaluate import run_trials
from .inference import load_policy
from .transfer import _save


def gain(row):
    return row["progress"] - row["initial_progress"]


def paired_summary(rows, reference):
    """A pairing is valid only when prefix, first observation and start position agree."""
    if not rows or len(rows) != len(reference):
        raise ValueError("Missing comparison episodes")
    diffs = []
    for a, b in zip(rows, reference, strict=True):
        if any(a[k] != b[k] for k in ("start", "index", "first_image", "initial_progress")):
            raise ValueError("Unpaired start detected")
        diffs.append(gain(a) - gain(b))
    outcomes = Counter(r["reason"] for r in rows)
    wins = sum(r["success"] for r in rows)
    return dict(
        attempts=len(rows),
        wins=wins,
        rate=wins / len(rows),
        outcomes=dict(outcomes),
        median_gain=median(map(gain, rows)),
        mean_gain=mean(map(gain, rows)),
        median_steps=median(r["steps"] for r in rows),
        max_gain=max(map(gain, rows)),
        farther=sum(d > 0 for d in diffs),
        tied=diffs.count(0),
        shorter=sum(d < 0 for d in diffs),
        median_paired_delta=median(diffs),
        mean_paired_delta=mean(diffs),
    )


def _policies(paths, device):
    policies = {}
    metadata = {}
    signature = None
    for name, filename in paths.items():
        path = Path(filename)
        if not name.isidentifier():
            raise ValueError(f"Invalid method label {name}")
        net, env, digest = load_policy(path, device)
        data = torch.load(path, map_location="cpu", weights_only=True)
        train = data["config"]["train"]
        backend = adapter(env["name"])
        config = {**backend.LIMITS, **env, "monitor_only": True}
        key = (
            env["name"],
            str(Path(env["rom"]).resolve()),
            config.get("stage", backend.STAGES[0]),
            config["repeat"],
            config["max_steps"],
            config["stall_steps"],
            config.get("down_button", False),
            config.get("controls"),
            tuple(data["config"].get("intrinsic", {}).get("reference_size", data["shape"])),
            data["actions"],
        )
        if signature is None:
            signature = key
            common = config
        elif key != signature:
            raise ValueError("All policies must share the source stage and evaluation interface")
        if config.get("native"):
            common["native"] = True
        policies[name] = net
        imitation = data["config"].get("imitation")
        metadata[name] = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            input_size=list(net.input_size),
            context=net.context,
            path=str(path),
            sha256=digest,
            updates=data.get("averaged_steps", [data["iteration"]]),
            training_steps=None
            if imitation
            else data["iteration"] * train["envs"] * train["horizon"],
            demonstration_samples=imitation.get("samples") if imitation else None,
            seed=train["seed"],
            objective="imitation"
            if imitation
            else data["config"].get("intrinsic", {}).get("method", "legacy"),
        )
    return policies, metadata, common


def compare(
    plan,
    cohort,
    directory,
    device,
    workers,
    *,
    sample_seed=None,
    no_stall=False,
    targets_only=False,
):
    spec = yaml.safe_load(plan.read_text())
    paths = spec["cohorts"][cohort]
    reference = spec["reference"]
    targets = spec["targets"]
    if not targets or reference not in paths or workers < 1:
        raise ValueError("Invalid comparison plan")
    order = [reference, *(name for name in paths if name != reference)]
    policies, metadata, config = _policies(paths, device)
    backend = adapter(config["name"])
    source = config.get("stage", backend.STAGES[0])
    stages = targets + ([] if targets_only else spec.get("controls", []))
    if (
        len(stages) != len(set(stages))
        or not set(stages) <= set(backend.STAGES)
        or source in targets
    ):
        raise ValueError("Use distinct valid stages, keeping the source outside the target set")
    if no_stall:
        config["stall_steps"] = config["max_steps"] + 1
    cases = backend.start_cases("test")
    base = backend.start_cases("base")
    workers = min(workers, len(cases))
    directory.mkdir(parents=True, exist_ok=False)
    summary = dict(
        cohort=cohort,
        reference=reference,
        policies=metadata,
        device=device,
        workers=workers,
        targets=targets,
        stages=stages,
        training_stage=source,
        repeat=config["repeat"],
        max_steps=config["max_steps"],
        stall_steps=None if no_stall else config["stall_steps"],
        sample_seed=sample_seed,
        finished=False,
        results={},
        combined={},
    )
    combined = {name: [] for name in order}
    _save(directory / "summary.json", summary)
    for stage in stages:
        env = {**config, "stage": stage}
        seed = None if sample_seed is None else sample_seed + backend.STAGES.index(stage)
        stats = summary["results"][stage] = {}
        with Pool(env, workers) as pool:
            for name in order:
                print(f"{cohort} | {stage} | {name}", flush=True)
                all_rows = run_trials(
                    policies[name],
                    env,
                    cases + base,
                    workers,
                    device,
                    sample_seed=seed,
                    shared_pool=pool,
                )
                if len(all_rows) != len(cases) + 1 or all_rows[-1]["start"] != base[0]:
                    raise RuntimeError("Incomplete evaluation")
                if name == reference:
                    ref = all_rows
                original = all_rows[-1]
                original["index"] = "base"
                paired_summary([original], [ref[-1]])
                rows = all_rows[:-1]
                stats[name] = dict(
                    **paired_summary(rows, ref[:-1]), base_success=original["success"]
                )
                _save(
                    directory / f"{stage}-{name}.json",
                    dict(
                        stage=stage,
                        model=name,
                        sha256=metadata[name]["sha256"],
                        episodes=rows,
                        base=original,
                        summary=stats[name],
                    ),
                )
                if stage in targets:
                    combined[name].extend(rows)
                _save(directory / "summary.json", summary)
                print(
                    f"{stage} {name} | {stats[name]['wins']}/{len(rows)} | median gain {stats[name]['median_gain']}",
                    flush=True,
                )
        if stage in targets:
            summary["combined"] = {
                k: paired_summary(v, combined[reference]) for k, v in combined.items()
            }
            _save(directory / "summary.json", summary)
    for meta in metadata.values():
        if sha256(Path(meta["path"]).read_bytes()).hexdigest() != meta["sha256"]:
            raise RuntimeError("A checkpoint changed during evaluation")
    summary["finished"] = True
    _save(directory / "summary.json", summary)
    print(f"Completed {cohort}: {directory}", flush=True)
