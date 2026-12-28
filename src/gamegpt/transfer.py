"""Paired zero-shot evaluation across stages, keeping training and test totals separate."""

import json
from collections import Counter
from hashlib import sha256
from statistics import median

from .envs import adapter
from .evaluate import load_policy, run_trials, summarize


def _save(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(path)


def aggregate(results):
    unseen = [row for row in results if not row["training_stage"]]
    attempts = sum(r["attempts"] for r in unseen)
    wins = sum(r["wins"] for r in unseen)
    return dict(
        stages=len(unseen),
        attempts=attempts,
        wins=wins,
        rate=wins / attempts if attempts else None,
        base_wins=sum(r["base_success"] for r in unseen),
        stages_cleared=sum(r["wins"] > 0 for r in unseen),
        stages_at_90=sum(r["rate"] >= 0.9 for r in unseen),
        failures=dict(sum((Counter(r["failures"]) for r in unseen), Counter())),
    )


def benchmark(checkpoint, device, workers, directory, *, no_stall=False, sample_seed=None):
    """Load a single fixed model and independently initialize every episode."""
    model, config, digest = load_policy(checkpoint, device)
    backend = adapter(config["name"])
    # Screen-only training exports no game-dependent episode limits.
    config = {**getattr(backend, "LIMITS", {}), **config}
    if no_stall:
        config["stall_steps"] = config["max_steps"] + 1
    source = config.get("stage", backend.STAGES[0])
    trained = getattr(model, "training_stages", None)
    trained = set(backend.STAGES if trained == "all" else trained or [source])
    cases = backend.start_cases("test")
    base = backend.start_cases("base")
    workers = min(workers, len(cases))
    directory.mkdir(parents=True, exist_ok=True)
    report_file = directory / "summary.json"
    if report_file.exists():
        raise FileExistsError("Use a separate output directory for each evaluation.")
    results = []
    report = dict(
        checkpoint=str(checkpoint),
        sha256=digest,
        device=device,
        workers=workers,
        selection="greedy" if sample_seed is None else "sample",
        sample_seed=sample_seed,
        max_steps=config["max_steps"],
        stall_steps=None if no_stall else config["stall_steps"],
        training_stage=next(iter(trained)) if len(trained) == 1 else None,
        training_stages=[stage for stage in backend.STAGES if stage in trained],
        stages=list(backend.STAGES),
        cases_per_stage=len(cases),
        results=results,
        finished=False,
    )
    print(f"Frozen model {digest} | {directory}", flush=True)
    _save(report_file, report)
    for index, stage in enumerate(backend.STAGES):
        print(f"Stage {stage}", flush=True)
        # Place the canonical start in its own final slot, outside the test denominator.
        seed = None if sample_seed is None else sample_seed + index
        rows = run_trials(
            model, {**config, "stage": stage}, cases + base, workers, device, sample_seed=seed
        )
        original = rows.pop()
        original["index"] = "base"
        if len(rows) != len(cases) or original["start"] != base[0]:
            raise RuntimeError("Incomplete evaluation")
        stats = dict(
            stage=stage,
            training_stage=stage in trained,
            **summarize(rows),
            base_success=original["success"],
            base_steps=original["steps"],
            median_steps=median(r["steps"] for r in rows),
            median_gain=median(r["progress"] - r["initial_progress"] for r in rows),
            failures=dict(Counter(r["reason"] for r in rows if not r["success"])),
            profiles={
                p: sum(r["success"] for r in rows if r["start"]["profile"] == p)
                for p in backend.PROFILES
            },
        )
        _save(
            directory / f"{stage}.json",
            dict(stage=stage, sha256=digest, summary=stats, base=original, episodes=rows),
        )
        results.append(stats)
        report["unseen"] = aggregate(results)
        _save(report_file, report)
        print(
            f"{stage} | {stats['wins']}/{len(cases)} | base {original['reason']} | {stats['failures']}",
            flush=True,
        )
    if sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Checkpoint changed during evaluation")
    report["finished"] = True
    _save(report_file, report)
    print("Transfer:", report["unseen"], flush=True)
