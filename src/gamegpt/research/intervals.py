"""Find independent training routes tolerant to decision timing differences.

Each stage gets the same duration search. Sweep the candidate launch time
using one training opening per frame remainder. A good interval succeeds
across all remainders, even if the console samples every sixth frame. The
network receives pixels and controls only. These proposals never run at test.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..envs import make
from ..envs.mario import STAGES
from ..training.augment import openings
from ..training.experience import explore
from .demos import Demo, read_demos, save_demos


def delay(start, target, repeat):
    """Number of full control steps to reach or pass the proposed time."""
    return max(0, (target - start["frames"] + repeat - 1) // repeat)


def best_interval(outcomes, repeat):
    if len(outcomes) < repeat:
        raise ValueError("Need at least one attempt per frame remainder")
    counts = np.convolve(np.asarray(outcomes, int), np.ones(repeat, int), mode="valid")
    i = int(counts.argmax())
    return int(counts[i]), i


def trial(env, case, target, moves):
    env.reset(options=case)
    lead = delay(case, target, env.repeat)
    sequence = [env.actions.index(())] * lead + moves
    for i, a in enumerate(sequence):
        _, done, timeout, info = env.advance(a)
        if done or timeout:
            return sequence[: i + 1] if info["success"] else [], i + 1
    return [], len(sequence)


def sweep(job):
    cfg, stage, starts, leading, moves, width = job
    outcomes = []
    cost = 0
    with make(dict(cfg, stage=stage, fast_finish=True, stop_on_fall=True)) as game:
        for target in range(leading, leading + width):
            case = starts[target % game.repeat]
            seq, n = trial(game, case, target, moves)
            outcomes.append(bool(seq))
            cost += n
    return stage, cost, outcomes


def verify(job):
    cfg, stage, cases, target, moves = job
    kept = []
    cost = 0
    with make(dict(cfg, stage=stage)) as game:
        for case in cases:
            actions, n = trial(game, case, target, moves)
            cost += n
            if actions:
                kept.append(Demo(stage, case, actions))
    return kept, cost


def sample(cases, repeat, per_remainder):
    groups = defaultdict(list)
    for demo in cases:
        groups[demo.start["frames"] % repeat].append(demo)
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: r.start["frames"])
        indices = np.linspace(0, len(group) - 1, min(len(group), per_remainder), dtype=int)
        selected.extend(group[i] for i in indices)
    return selected


def _new_path(task):
    cfg, stage, cases, target, seed = task
    start = cases[seed % len(cases)]
    with make(dict(cfg, stage=stage, fast_finish=True, stop_on_fall=True)) as env:
        n = delay(start, target, env.repeat)
        env.reset(options=start)
        for i in range(n):
            _, done, timeout, _ = env.advance(env.actions.index(()))
            if done or timeout:
                return stage, target, [], 0, i + 1
        record = explore(env, start, random.Random(seed), 16000, initial_state=env.snapshot())
        cost = n + record["steps"]
        if not record["success"]:
            return stage, target, [], 0, cost
        moves = record["actions"]
        matches = 0
        for case in cases:
            seq, steps = trial(env, case, target, moves)
            cost += steps
            matches += int(bool(seq))
        return stage, target, moves, matches, cost


def supplement(pool, cfg, rows, starts, context, per_remainder, rounds):
    """Where the existing routes have gaps, search from the delayed state itself."""
    repeat = cfg["repeat"]
    cases = list({s["frames"] % repeat: s for s in starts}.values())
    groups = defaultdict(list)
    for row in rows:
        groups[row.stage].append(row)
    score = {s: len({d.start["frames"] % repeat for d in groups[s]}) for s in STAGES}
    first = max(c["frames"] for c in starts) + repeat * context + 1
    best = {}
    search_steps = 0
    for iteration in range(rounds):
        jobs = [
            (cfg, s, cases, first + iteration * repeat, 81107 + iteration * len(STAGES) + i)
            for i, s in enumerate(STAGES)
            if score[s] < repeat
        ]
        for stage, target, moves, hits, cost in pool.imap_unordered(_new_path, jobs):
            search_steps += cost
            if hits > score[stage]:
                best[stage] = target, moves
                score[stage] = hits
    probes = [(cfg, s, starts, *best[s]) for s in STAGES if s in best]
    verify_steps = changed = 0
    for hits, cost in pool.imap(verify, probes):
        verify_steps += cost
        chosen = sample(hits, repeat, per_remainder)
        if chosen and len(chosen) > len(groups[chosen[0].stage]):
            groups[chosen[0].stage] = chosen
            changed += 1
    print(
        "Additional search",
        search_steps,
        "verification",
        verify_steps,
        "improved",
        changed,
        "coverage",
        dict(Counter(len(groups[s]) for s in STAGES)),
        flush=True,
    )
    return [r for s in STAGES for r in groups[s]]


def search(pool, cfg, library, starts, context, blocks, per_remainder):
    repeat = cfg["repeat"]
    by_phase = {c["frames"] % repeat: c for c in starts}
    if len(by_phase) != repeat or any(
        c["frames"] % 4 not in (0, 1) or c["profile"] != "idle" for c in starts
    ):
        raise ValueError("Expected training openings covering every frame remainder")
    first = max(c["frames"] for c in starts) + repeat * context + 1
    best = {s: (-1, 0, []) for s in STAGES}
    cost = 0
    for candidate in range(max(map(len, library.values()))):
        history = defaultdict(list)
        for i in range(blocks):
            width = 6 * repeat
            jobs = [
                (cfg, s, by_phase, first + i * width, library[s][candidate], width)
                for s in STAGES
                if best[s][0] < repeat and len(library[s]) > candidate
            ]
            if not jobs:
                break
            for stage, n, results in pool.imap_unordered(sweep, jobs):
                cost += n
                history[stage].extend(results)
                count, position = best_interval(history[stage], repeat)
                if count > best[stage][0]:
                    best[stage] = (count, first + position, library[stage][candidate])
            print(
                "Candidates",
                candidate + 1,
                "blocks",
                i + 1,
                "matches",
                dict(Counter(x[0] for x in best.values())),
                flush=True,
            )
    batches = [
        (cfg, s, starts[j : j + 8], time, moves)
        for s, (count, time, moves) in best.items()
        if count > 0
        for j in range(0, len(starts), 8)
    ]
    verified = defaultdict(list)
    verification = 0
    for matches, n in pool.imap(verify, batches):
        verification += n
        for row in matches:
            verified[row.stage].append(row)
    selected = [r for s in STAGES for r in sample(verified[s], repeat, per_remainder)]
    print(
        "Search steps",
        cost,
        "verification steps",
        verification,
        "verified",
        sum(map(len, verified.values())),
        "stages",
        sum(bool(x) for x in verified.values()),
        "kept",
        len(selected),
        flush=True,
    )
    return selected


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--blocks", type=int, default=7)
    p.add_argument("--per-remainder", type=int, default=3)
    p.add_argument("--context", type=int, default=8)
    p.add_argument(
        "--supplement",
        type=int,
        default=0,
        help="Additional rounds starting from a previous timing sweep",
    )
    args = p.parse_args()
    if args.supplement < 0 or (args.supplement and len(args.input) != 1):
        p.error("Supply a single existing time sweep for supplementation")
    if min(args.blocks, args.per_remainder, args.workers, args.context) < 1:
        p.error("Use positive search limits")
    library = defaultdict(list)
    spec = None
    for path in args.input:
        rows, meta = read_demos(path)
        if spec is None:
            spec = meta
        if spec["env"] != meta["env"] or spec["teacher"] != meta["teacher"]:
            p.error("All proposals must share their training environment and teacher")
        seen = set()
        for r in rows:
            if r.stage in STAGES and r.stage not in seen and r.start["profile"] == "idle":
                seen.add(r.stage)
                if r.moves not in library[r.stage]:
                    library[r.stage].append(r.moves)
    starts = [s for s in openings(spec["seed"], 256) if s["profile"] == "idle"]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        if args.supplement:
            selected = supplement(
                pool, spec["env"], rows, starts, args.context, args.per_remainder, args.supplement
            )
        else:
            selected = search(
                pool, spec["env"], library, starts, args.context, args.blocks, args.per_remainder
            )
    save_demos(
        args.output,
        selected,
        dict(
            spec, blocks=args.blocks, per_remainder=args.per_remainder, supplement=args.supplement
        ),
    )


if __name__ == "__main__":
    main()
