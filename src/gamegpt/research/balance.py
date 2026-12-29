"""Balance training demonstrations across frame offsets without changing evaluation.

Six-frame decisions preserve parity. If a group has success on only one parity,
try its route one frame earlier or later on *other training openings*. Search a
new suffix after visible divergence. No timing labels are provided to the model.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..envs import make
from ..envs.controls import layout_for
from ..envs.mario import STAGES
from ..training.augment import openings
from ..training.experience import explore
from .demos import read_demos, save_demos
from .intervals import delay, sample, verify


def launch(row, repeat, noop):
    n = next(i for i, a in enumerate(row.moves) if a != noop)
    return row.start["frames"] + n * repeat, row.moves[n:]


def missing_times(rows, repeat, noop):
    times = {launch(row, repeat, noop)[0] for row in rows}
    if not times or len({t % 2 for t in times}) == 2:
        return []
    # Do not assign two departures to the same remainder.
    begin = (max(times) + min(times) - repeat + 1) // 2
    return [t for t in range(begin, begin + repeat) if any(abs(t - u) == 1 for u in times)]


def _follow(env, start, target, moves, baseline=None):
    env.reset(options=start)
    for _ in range(delay(start, target, env.repeat)):
        _, done, timeout, _ = env.advance(env.actions.index(()))
        if done or timeout:
            return [], False, 0
    images = []
    for i, action in enumerate(moves):
        pixels = env._pixels()
        if baseline is None:
            images.append(pixels)
        else:
            distance = np.abs(pixels.astype(np.int16) - baseline[i]).sum()
            images.append((int(distance), i, env.snapshot()))
        _, done, timeout, info = env.advance(action)
        if done or timeout:
            return images, info["success"], env.steps
    return images, False, env.steps


def _branch(task):
    cfg, teacher, start, target, seed, budget = task
    rng = random.Random(seed)
    with make(dict(cfg, stage=teacher.stage, fast_finish=True, stop_on_fall=True)) as game:
        moment, moves = launch(teacher, game.repeat, game.actions.index(()))
        images, success, cost = _follow(game, teacher.start, moment, moves)
        if not success:
            return [], 0, cost
        states, won, steps = _follow(game, start, target, moves[: len(images)], images)
        cost += steps
        if won:
            return moves[: len(states)], len(states), cost
        if not states:
            return [], 0, cost
        # Vary the amount of backtracking. Prefer distinct visible states for
        # branching so that the old and the new action are distinguishable.
        for back in (16, 40, 96, len(states)):
            candidates = states[max(0, len(states) - back) : max(1, len(states) - 5)]
            candidates = sorted(candidates, key=lambda item: -item[0])[:8]
            if not candidates:
                continue
            _, i, snapshot = rng.choice(candidates)
            record = explore(game, start, rng, budget, initial_state=snapshot)
            cost += record["steps"]
            if record["success"]:
                return moves[:i] + record["actions"], i, cost
    return [], 0, cost


def balance(rows, cfg, starts, pool, budget, seed):
    repeat = cfg["repeat"]
    noop = layout_for(cfg).index(())
    by_stage = defaultdict(list)
    for r in rows:
        if r.stage not in STAGES or r.start["profile"] != "idle" or not r.start["frames"]:
            raise ValueError("Balance only independent idle training routes")
        by_stage[r.stage].append(r)
    jobs = []
    for stage in STAGES:
        group = by_stage[stage]
        for target in missing_times(group, repeat, noop):
            source = min(group, key=lambda r: abs(launch(r, repeat, noop)[0] - target))
            start = next(c for c in starts if c["frames"] % repeat == target % repeat)
            jobs.append((cfg, source, start, target, seed + len(jobs), budget))
    stats = Counter(jobs=len(jobs))
    options = defaultdict(list)
    for task, (moves, common, cost) in zip(jobs, pool.imap(_branch, jobs), strict=True):
        stats["search_steps"] += cost
        if moves:
            stage = task[1].stage
            target = task[3]
            subset = [s for s in starts if s["frames"] % repeat == target % repeat]
            options[stage].append((common, (cfg, stage, subset, target, moves)))
    tasks = [(s, n, t) for s, group in options.items() for n, t in group]
    chosen = {}
    for (stage, common, _), (hits, cost) in zip(
        tasks, pool.imap(verify, [t for _, _, t in tasks]), strict=True
    ):
        stats["verification_steps"] += cost
        if hits and (stage not in chosen or common > chosen[stage][0]):
            chosen[stage] = (common, hits)
    added = [r for _, hits in chosen.values() for r in sample(hits, repeat, 3)]
    print(dict(stats, improved=len(chosen), extra=len(added)), flush=True)
    return [*rows, *added]


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--budget", type=int, default=12000)
    p.add_argument("--seed", type=int, default=5181)
    args = p.parse_args()
    rows, spec = read_demos(args.input)
    starts = [s for s in openings(spec["seed"], 256) if s["profile"] == "idle"]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        data = balance(rows, spec["env"], starts, pool, args.budget, args.seed)
    save_demos(args.output, data, dict(spec, balance_seed=args.seed))


if __name__ == "__main__":
    main()
