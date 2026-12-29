"""Training-only comparison of shared prefixes with variable button duration.

A candidate gets one common template and a duration inferred from its lead
relative to the teacher. No timing feature is ever available to the network.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..envs import make
from ..envs.controls import layout_for
from ..training.augment import openings
from ..training.experience import alignment_prefix
from .demos import Demo, read_demos, save_demos
from .rejoin import _candidate, _run, reference


def stretch(template, cut, opening, repeat, offset):
    # One tick less for each repeat of elapsed game time. The minimum is
    # the original template, so the prior is never shortened or reversed.
    extra = cut - len(template) - round(opening["frames"] / repeat) + offset
    return [template[0]] * max(0, extra) + template


def _trial(task):
    env, case, template, cut, offset = task
    moves = stretch(template, cut, case, env["repeat"], offset)
    _, _, clock, cost = _run((env, case, moves, [], None))
    return clock, cost


def screen(pool, cfg, templates, cut, clock, cases, stats):
    tasks = [(cfg, case, moves, cut, offset) for moves, offset in templates for case in cases]
    successes = [Counter() for _ in templates]
    for i, (elapsed, cost) in enumerate(pool.imap(_trial, tasks)):
        stats["screen_steps"] += cost
        if elapsed == clock:
            successes[i // len(cases)][tasks[i][1]["profile"]] += 1
    order = sorted(
        range(len(templates)), key=lambda i: (-successes[i].total(), -len(successes[i]), i)
    )
    print(
        f"{len(templates)} templates across {len(cases)} starts. Best match counts",
        [dict(successes[i]) for i in order[:3]],
        flush=True,
    )
    return [templates[i] for i in order if successes[i]]


def _wait(task):
    """A training proposal: wait until near the time of a verified demonstration."""
    cfg, teacher, cases = task
    accepted = []
    steps = 0
    with make(dict(cfg, stage=teacher.stage)) as env:
        for case in cases:
            n = max(0, round((teacher.start["frames"] - case["frames"]) / cfg["repeat"]))
            moves = [env.actions.index(())] * n + teacher.moves
            env.reset(options=case)
            for i, m in enumerate(moves):
                _, done, timeout, info = env.advance(m)
                steps += 1
                if done or timeout:
                    if info["success"]:
                        accepted.append(Demo(teacher.stage, case, moves[: i + 1]))
                    break
    return accepted, steps


def independent(rows, spec, workers):
    groups = defaultdict(list)
    for row in rows:
        if row.start["profile"] == "idle" and row.stage != "campaign":
            groups[row.stage].append(row)
    cases = [s for s in openings(spec["seed"], 256) if s["profile"] == "idle"]
    jobs = []
    for group in groups.values():
        latest = max(group, key=lambda d: d.start["frames"])
        for offset in range(0, len(cases), 8):
            jobs.append((spec["env"], latest, cases[offset : offset + 8]))
    result = []
    steps = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for accepted, n in pool.imap(_wait, jobs):
            result.extend(accepted)
            steps += n
    counts = Counter(d.stage for d in result)
    print(
        f"{steps} decisions, {len(result)} successes across {len(counts)} stages",
        dict(counts),
        flush=True,
    )
    return result


def discover(pool, cfg, args, starts, cut, clock, probe, stats):
    tasks = [
        (cfg, case, args.seed * 1000 + i, 16000, True)
        for i, case in enumerate(starts * args.rounds)
    ]
    results = list(pool.imap(_candidate, tasks))
    stats["search_steps"] = sum(c for _, c in results)
    paths = sorted([m for m, _ in results if m and len(m) < cut], key=len)
    if not paths:
        raise ValueError("No faster training route")
    prior = alignment_prefix(layout_for(cfg))
    print(len(paths), "short routes, best length", len(paths[0]), flush=True)
    templates = [(m, o) for m in paths[: args.limit] for o in (0, -1, 1, -2, 2)]
    if any(bytes(t[: len(prior)]) != prior for t, _ in templates):
        raise ValueError("Unexpected alignment prefix")
    ranked = screen(pool, cfg, templates, cut, clock, probe[:16], stats)
    if not ranked:
        raise ValueError("No timing matches")
    ranked = screen(pool, cfg, ranked[:6], cut, clock, probe, stats)
    return ranked[0]


def variants(parents, limit, seed, protected):
    """Keep duration fixed and shift a few existing button transitions."""
    rng = random.Random(seed)
    proposals = {(bytes(path), offset): (path, offset) for path, offset in parents}
    for _ in range(limit * 8):
        if len(proposals) >= limit:
            break
        path, offset = rng.choice(parents)
        trial = path.copy()
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            edges = [i for i in range(protected + 3, len(path) - 3) if path[i] != path[i - 1]]
            if not edges:
                break
            edge = rng.choice(edges)
            delta = rng.choice((-3, -2, -1, 1, 2, 3))
            first, last = sorted((edge, edge + delta))
            value = path[edge - 1] if delta > 0 else path[edge]
            trial[first:last] = [value] * (last - first)
        proposals[(bytes(trial), offset)] = (trial, offset)
    return list(proposals.values())


def evolve(pool, cfg, args, suffix, cut, clock, probe, stats):
    samples, meta = read_demos(args.parent)
    if (
        not samples
        or meta["env"] != cfg
        or "offset" not in meta
        or any(r.stage != "campaign" or r.moves[-len(suffix) :] != suffix for r in samples)
    ):
        raise ValueError("Expected a compatible variable-duration campaign dataset")
    prior = list(alignment_prefix(layout_for(cfg)))
    path = samples[0].moves[: -len(suffix)]
    # Remove only the extra leading repetitions introduced by stretch().
    at = bytes(path).index(bytes(prior))
    incumbent = (path[at:], meta["offset"])
    parents = [incumbent]
    for i in range(args.rounds):
        trials = variants(parents, args.limit, args.seed + i, len(prior))
        data = openings(args.seed + i + 2, 24)
        leaders = screen(pool, cfg, trials, cut, clock, data, stats)
        if leaders:
            parents = leaders[:4]
    if incumbent not in parents:
        parents.append(incumbent)
    ranked = screen(pool, cfg, parents, cut, clock, probe, stats)
    if not ranked:
        raise ValueError("No matching template on validation training starts")
    return ranked[0]


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=8117)
    p.add_argument("--limit", type=int, default=16)
    p.add_argument(
        "--parent", type=Path, help="Bounded local search from a verified training template"
    )
    p.add_argument(
        "--independent",
        action="store_true",
        help="Use independent-stage demonstrations as the teacher",
    )
    args = p.parse_args()
    if min(args.rounds, args.limit, args.workers) < 1:
        p.error("Positive budgets are required")
    rows, spec = read_demos(args.teacher)
    if args.independent:
        demos = independent(rows, spec, args.workers)
        save_demos(args.output, demos, spec)
        return
    cfg = spec["env"]
    clock, cut, suffix = reference(rows, spec)
    starts = openings(args.seed, 256)
    probe = openings(args.seed + 1, 64)
    stats = Counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        if args.parent:
            moves, offset = evolve(pool, cfg, args, suffix, cut, clock, probe, stats)
        else:
            moves, offset = discover(pool, cfg, args, starts, cut, clock, probe, stats)
        tests = [
            (cfg, c, stretch(moves, cut, c, cfg["repeat"], offset), suffix, clock) for c in starts
        ]
        successful = []
        for i, (trace, _, elapsed, cost) in enumerate(pool.imap(_run, tests)):
            stats["verification_steps"] += cost
            stats["time_matches"] += int(elapsed == clock)
            if trace:
                successful.append(trace)
            if (i + 1) % 64 == 0:
                print(i + 1, "openings, completions", len(successful), flush=True)
    print(
        dict(
            stats,
            verified=len(successful),
            profiles=dict(Counter(r.start["profile"] for r in successful)),
        ),
        flush=True,
    )
    if successful:
        save_demos(
            args.output,
            successful,
            dict(spec, search_seed=args.seed, offset=offset, rounds=args.rounds),
        )


if __name__ == "__main__":
    main()
