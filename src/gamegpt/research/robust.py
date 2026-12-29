"""Search action tweaks that work on neighbouring training openings.

The search sees only training starts. Its objective first maximizes the count
of completions, then the weakest progress among the remaining attempts.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..envs import make
from ..envs.mario import STAGES, below_playfield
from ..training.augment import openings
from .demos import Demo, read_demos, save_demos
from .diversity import _verify


def neighborhood(case, cases, count):
    compatible = [c for c in cases if c["profile"] == case["profile"] and c["frames"] % 4 in (0, 1)]
    return sorted(compatible, key=lambda c: abs(c["frames"] - case["frames"]))[:count]


def _score(game, starts, moves):
    failures = []
    steps = 0
    for state in starts:
        game.restore(state)
        for action in moves:
            _, done, timeout, end = game.advance(action)
            steps += 1
            if done or timeout or below_playfield(game._ram()):
                break
        if not end["success"]:
            failures.append((end["progress"], end["steps"] - 1))
    return (
        (-len(failures), tuple(sorted(failures))),
        min((i for _, i in failures), default=0),
        steps,
    )


def _improve(task):
    env, row, cases, budget, seed = task
    rng = random.Random(seed)
    moves = row.moves.copy()
    with make(dict(env, stage=row.stage, fast_finish=True)) as game:
        states = []
        for start in cases:
            game.reset(options=start)
            states.append(game.snapshot())
        best, stop, steps = _score(game, states, moves)
        initial = len(cases) + best[0]
        for _ in range(budget):
            if best[0] == 0:
                break
            # Try moving an existing button transition by a few decisions, or
            # replacing a short span. Keep trajectory duration fixed.
            i = max(0, stop - rng.randrange(1, 49))
            trial = moves.copy()
            count = min(len(trial) - i, rng.choice((1, 1, 2, 3, 4)))
            alt = rng.choice(
                (
                    moves[max(0, i - 1)],
                    moves[min(len(moves) - 1, i + count)],
                    rng.randrange(len(game.actions)),
                )
            )
            trial[i : i + count] = [alt] * count
            if trial == moves:
                continue
            rank, last, used = _score(game, states, trial)
            steps += used
            if rank > best:
                moves, best, stop = trial, rank, last
    demo = Demo(row.stage, row.start, moves)
    verified, cost = _verify((env, demo, cases))
    return verified, steps + cost, initial


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/mario-lab/wide.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--neighbors", type=int, default=6)
    p.add_argument("--anchors", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if min(args.budget, args.anchors, args.workers) < 1 or not 2 <= args.neighbors <= 64:
        p.error("Invalid search budget or neighbourhood size")
    data, spec = read_demos(args.input)
    starts = openings(spec["seed"], 256)
    tasks = []
    groups = defaultdict(list)
    for row in data:
        groups[row.stage].append(row)
    for stage in STAGES:
        group = groups[stage]
        if not group or len(group) >= args.neighbors:
            continue
        for row in group[: args.anchors]:
            neighbors = neighborhood(row.start, starts, args.neighbors)
            tasks.append((spec["env"], row, neighbors, args.budget, 7900 + len(tasks)))
    stats = Counter()
    alternatives = defaultdict(list)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for hits, cost, n in pool.imap(_improve, tasks):
            stats.update(before=n, after=len(hits), steps=cost)
            if len(hits) > n and len(hits) >= len(groups[hits[0].stage]):
                alternatives[hits[0].stage].append(hits)
    chosen = [
        row for stage in STAGES for row in max(alternatives[stage], key=len, default=groups[stage])
    ]
    print(
        f"{len(tasks)} trials, {sum(bool(g) for g in alternatives.values())} improved stages",
        dict(stats),
        flush=True,
    )
    save_demos(args.output, chosen, spec)


if __name__ == "__main__":
    main()
