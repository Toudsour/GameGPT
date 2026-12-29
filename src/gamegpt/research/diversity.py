"""Search training demonstrations that survive a change in the opening.

Each task uses the same proposal budget. Selection is based only on complete
replays on training openings, without access to evaluation results.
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
from ..training.experience import alignment_prefix, explore
from .demos import Demo, read_demos, save_demos


def _search(task):
    cfg, stage, start, seed, budget, align = task
    with make(dict(cfg, stage=stage, fast_finish=True)) as game:
        prefix = alignment_prefix(game.actions) if align else b""
        record = explore(game, start, random.Random(seed), budget, prefix)
        if record["success"]:
            return Demo(stage, start, record["actions"]), record["steps"]
        return None, record["steps"]


def _verify(task):
    cfg, demo, cases = task
    hits = []
    steps = 0
    with make(dict(cfg, stage=demo.stage)) as env:
        for start in cases:
            env.reset(options=start)
            for k, action in enumerate(demo.moves):
                _, done, timeout, info = env.advance(action)
                steps += 1
                if done or timeout:
                    if info["success"]:
                        hits.append(Demo(demo.stage, start, demo.moves[: k + 1]))
                    break
    return hits, steps


def select(groups, limit):
    """One coherent family per stage. Spread selected openings over its range."""
    result = []
    for stage in STAGES:
        choices = groups[stage]
        if not choices:
            continue
        best = max(choices, key=lambda rows: (len(rows), -len(rows[0].moves)))
        best = sorted(best, key=lambda r: r.start["frames"])
        result.extend(
            best[i] for i in np.linspace(0, len(best) - 1, min(len(best), limit), dtype=int)
        )
    return result


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=2135)
    p.add_argument("--attempts", type=int, default=4)
    p.add_argument("--budget", type=int, default=16000)
    p.add_argument("--checks", type=int, default=16)
    p.add_argument("--limit", type=int, default=6)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument(
        "--all-profiles",
        action="store_true",
        help="Search aligned proposals and compare the existing teacher's successful prefixes",
    )
    args = p.parse_args()
    if min(args.limit, args.checks, args.budget) < 1 or not 1 <= args.attempts <= args.checks <= 64:
        p.error("Choose 1 to 64 training starts and positive budgets")
    rows, spec = read_demos(args.input)
    cfg = spec["env"]
    cases = [s for s in openings(args.seed, 256) if args.all_profiles or s["profile"] == "idle"]
    candidates = [
        x for x in rows if x.stage in STAGES and (args.all_profiles or not x.start["frames"])
    ]
    tasks = [
        (cfg, stage, case, 3527 + i + 32 * j, args.budget, args.all_profiles)
        for j, case in enumerate(cases[: args.attempts])
        for i, stage in enumerate(STAGES)
    ]
    stats = Counter()
    groups = defaultdict(list)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (demo, steps) in enumerate(pool.imap(_search, tasks)):
            stats["search"] += steps
            if demo:
                candidates.append(demo)
                stats["new"] += 1
            if (i + 1) % len(STAGES) == 0:
                print(i + 1, dict(stats), flush=True)
        unique = {(x.stage, bytes(x.moves)): x for x in candidates}
        tests = [(cfg, x, cases[: args.checks]) for x in unique.values()]
        for hits, steps in pool.imap(_verify, tests):
            stats["verify"] += steps
            if hits:
                groups[hits[0].stage].append(hits)
    chosen = select(groups, args.limit)
    print(dict(stats), len(chosen), "traces", Counter(x.stage for x in chosen), flush=True)
    save_demos(
        args.output,
        chosen,
        dict(
            spec,
            seed=args.seed,
            attempts=args.attempts,
            checks=args.checks,
            all_profiles=args.all_profiles,
        ),
    )


if __name__ == "__main__":
    main()
