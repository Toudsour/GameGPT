"""Balanced in-distribution evaluation on multiple levels with one fixed set of weights."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from .envs import adapter
from .envs.pool import Pool
from .evaluate import run_trials
from .inference import load_policy
from .transfer import _save


def _cases(backend, split, count):
    if split != "dev" and count is not None:
        raise ValueError("Only development evaluations support a case limit")
    if split == "base":
        return []
    cases = backend.start_cases(split)
    if count is None:
        return cases
    if not 0 < count <= len(cases) or count % 4:
        raise ValueError("Choose a positive multiple of four within the development set")
    # Spread small panels across the full time range, preserving four paired profiles.
    return [c for i in range(count // 4) for c in cases[4 * (i * len(cases) // count) :][:4]]


def summarize_suite(stages, cases, base, rows):
    if len(rows) != (len(cases) + 1) * len(stages):
        raise ValueError("Missing trial results")
    results = {}
    outcomes = Counter()
    wins = base_wins = cleared = stable = attempts = 0
    for i, stage in enumerate(stages):
        trials = rows[i :: len(stages)]
        for j, (row, start) in enumerate(zip(trials, [*cases, base], strict=True)):
            if row["index"] != i + j * len(stages) or row["start"] != start:
                raise ValueError("Unexpected trial order or opening")
            if row["success"] != (row["reason"] == "success"):
                raise ValueError("Inconsistent terminal state")
            row["index"] = j if j < len(cases) else "base"
        original = trials.pop()
        base_wins += int(original["success"])
        counted = trials if cases else [original]
        reasons = Counter(r["reason"] for r in counted)
        outcomes.update(reasons)
        n = reasons["success"]
        wins += n
        attempts += len(counted)
        cleared += int(n > 0)
        stable += int(10 * n >= 9 * len(counted))
        gains = [r["progress"] - r["initial_progress"] for r in counted]
        results[stage] = dict(
            wins=n,
            attempts=len(counted),
            rate=n / len(counted),
            base_success=original["success"],
            outcomes=dict(reasons),
            median_gain=median(gains),
            max_gain=max(gains),
            median_steps=median(r["steps"] for r in counted),
            base=original,
            episodes=trials,
        )
    totals = dict(
        wins=wins,
        attempts=attempts,
        rate=wins / attempts,
        outcomes=dict(outcomes),
        base_wins=base_wins,
        stages=len(stages),
        stages_cleared=cleared,
        stages_at_90=stable if cases else None,
    )
    return totals, results


def order(record):
    return tuple(record[key] for key in ("wins", "stages_at_90", "stages_cleared", "base_wins"))


def _lock(destination, summary):
    winner = max(summary["policies"], key=order)

    data = Path(winner["checkpoint"]).read_bytes()
    if sha256(data).hexdigest() != winner["sha256"]:
        raise ValueError("Candidate changed during selection")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "best.pt").write_bytes(data)
    _save(
        destination / "frozen.json",
        dict(
            winner=winner,
            development=summary,
            criterion="wins, stages at 90%, stages cleared, base wins, then registration order",
        ),
    )


def benchmark(
    checkpoints,
    directory,
    device,
    split="dev",
    *,
    count=None,
    stages=None,
    freeze=None,
    sample_seed=None,
    no_stall=False,
    freeze_frame=False,
):
    if not checkpoints:
        raise ValueError("Supply a frozen policy")
    if split == "test" and (len(checkpoints) != 1 or stages or freeze_frame):
        raise ValueError("Use one fixed policy on all levels and real frames for the test")
    if freeze and (split != "dev" or stages or sample_seed is not None or no_stall or freeze_frame):
        raise ValueError("Select on all development levels with ordinary greedy play")
    if freeze and freeze.exists():
        raise FileExistsError("Choose a fresh directory to freeze the winner")
    _, cfg, _ = load_policy(checkpoints[0], device)
    backend = adapter(cfg["name"])
    stages = list(backend.STAGES if stages is None else stages)
    if not stages or len(set(stages)) != len(stages) or not set(stages) <= set(backend.STAGES):
        raise ValueError("Choose valid, distinct stages")
    cases = _cases(backend, split, count)
    base = backend.start_cases("base")[0]
    # Each lane always loads the same level. Separate policy histories for every start.
    lanes = stages * min(32 // len(stages), 1 + len(cases))
    if not lanes:
        raise ValueError("At most 32 stages per suite")
    starts = [case for case in [*cases, base] for _ in stages]
    env = {**backend.LIMITS, **cfg, "monitor_only": True}
    env.pop("stage", None)
    if no_stall:
        env["stall_steps"] = env["max_steps"] + 1
    spec = dict(
        split=split,
        stages=stages,
        cases_per_stage=len(cases),
        workers=len(lanes),
        device=str(device),
        sample_seed=sample_seed,
        freeze_frame=freeze_frame,
        max_steps=env["max_steps"],
        stall_steps=env["stall_steps"],
        repeat=env["repeat"],
        case_hash=sha256(json.dumps(starts, sort_keys=True).encode()).hexdigest(),
    )
    if env.get("down_button"):
        spec["down_button"] = True
    if "controls" in env:
        spec["controls"] = env["controls"]
    directory.mkdir(exist_ok=True, parents=True)
    report = directory / "summary.json"
    if report.exists() and json.loads(report.read_text())["spec"] != spec:
        raise ValueError("Evaluation settings changed, use a fresh output directory")
    summary = dict(spec=spec, policies=[], finished=False)
    with Pool(env, len(lanes), stages=lanes) as pool:
        for path in checkpoints:
            policy, config, digest = load_policy(path, device)
            if config != cfg or policy.actions != pool.actions:
                raise ValueError("All candidates must have compatible evaluation interfaces")
            if any(r["sha256"] == digest for r in summary["policies"]):
                continue
            output = directory / (digest + ".json")
            if output.exists():
                saved = json.loads(output.read_text())
                if saved["spec"] != spec or saved["sha256"] != digest:
                    raise ValueError("Cached measurement does not match this protocol")
                total = saved["summary"]
            else:
                print(f"{path} | {digest[:12]} | {split}", flush=True)
                rows = run_trials(
                    policy,
                    env,
                    starts,
                    len(lanes),
                    device,
                    freeze_frame,
                    sample_seed=sample_seed,
                    shared_pool=pool,
                    log_every=8,
                )
                total, results = summarize_suite(stages, cases, base, rows)
                if sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError("Checkpoint changed during evaluation")
                _save(
                    output,
                    dict(
                        spec=spec,
                        checkpoint=str(path),
                        sha256=digest,
                        summary=total,
                        results=results,
                    ),
                )
            summary["policies"].append(
                dict(checkpoint=str(path), sha256=digest, record=output.name, **total)
            )
            _save(report, summary)
            print(f"{path} | {total}", flush=True)
    summary["finished"] = True
    _save(report, summary)
    if freeze:
        _lock(freeze, summary)
    return summary
