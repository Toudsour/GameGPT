"""Collect new campaigns by reconnecting an explored opening to a verified suffix.

A clock is used only to filter training proposals. The learned policy has no
clock, route library, stage input or planner. Every accepted demonstration is
played from power-on to final victory without state restores.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ..envs import make
from ..envs.mario import STAGES, Env
from ..training.augment import openings
from ..training.experience import alignment_prefix, explore
from .demos import Demo, read_demos, save_demos


class TrainingConsole(Env):
    elapsed = 0

    def _press(self, buttons, count):
        self.elapsed += count
        super()._press(buttons, count)


def _candidate(task):
    cfg, opening, seed, budget, align = task
    with make(dict(cfg, fast_finish=True)) as game:
        prior = alignment_prefix(game.actions) if align else b""
        path = explore(game, opening, random.Random(seed), budget, prior)
    moves = path["actions"] if path["success"] else []
    return moves, path["steps"]


def _run(task):
    cfg, opening, prefix, suffix, clock = task
    config = cfg.copy()
    config.pop("name")
    with TrainingConsole(**config, continuous=True) as game:
        game.elapsed = 0
        obs, _ = game.reset(options=opening)
        first = sha256(obs).digest()
        moves = []
        for action in prefix:
            _, done, timeout, info = game.advance(action)
            moves.append(action)
            if done or timeout:
                if not info["success"]:
                    return None, first, 0, len(moves)
                game.continue_stage()
                break
        else:
            return None, first, 0, len(moves)
        transition = game.elapsed
        if clock is None or transition != clock:
            return None, first, transition, len(moves)
        cleared = 1
        for action in suffix:
            _, done, timeout, info = game.advance(action)
            moves.append(action)
            if done or timeout:
                if not info["success"]:
                    break
                cleared += 1
                if cleared == len(STAGES):
                    return Demo("campaign", opening, moves), first, transition, len(moves)
                game.continue_stage()
    return None, first, transition, len(moves)


def _starts(cases, case, lead, align):
    if align:
        # The training-only prior attempts to absorb initial displacement.
        # Probe all four profiles near the observed difference in route duration.
        return [s for s in cases if abs(s["frames"] - lead) <= 24]
    group = [s for s in cases if s["profile"] == case["profile"]]
    others = sorted(
        (s for s in group if s != case), key=lambda s: abs(s["frames"] - case["frames"])
    )
    return [case, *(others if case["profile"] == "idle" else others[:3])]


def reference(rows, spec):
    cfg = spec["env"]
    route = next(r for r in rows if r.stage == "campaign" and not r.start["frames"])
    _, _, clock, cut = _run((cfg, route.start, route.moves, [], None))
    if not clock:
        raise ValueError("Teacher must complete the first transition")
    return clock, cut, route.moves[cut:]


def search(rows, spec, workers, count, budget, seed, rounds, align=False):
    cfg = spec["env"]
    clock, cut, suffix = reference(rows, spec)
    cases = openings(seed, count, base=not align)
    found = []
    stats = Counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        paths = []
        for turn in range(rounds):
            offset = (17000 if align else 12000) + turn * len(cases)
            tasks = [(cfg, case, offset + i, budget, align) for i, case in enumerate(cases)]
            proposals = list(pool.imap(_candidate, tasks))
            stats["search_steps"] += sum(cost for _, cost in proposals)
            paths.extend(
                (
                    (moves, case)
                    for (moves, _), case in zip(proposals, cases, strict=True)
                    if 0 < len(moves) < cut
                )
            )
            print(
                f"Pass {turn + 1}, {len(paths)} shorter proposals, {stats['search_steps']} search steps",
                flush=True,
            )
        # Apply each short prefix to its own opening and neighbouring training starts.
        trials = []
        for moves, case in paths:
            lead = (cut - len(moves)) * cfg["repeat"]
            for start in _starts([s for s in cases if s["frames"]], case, lead, align):
                if start["frames"]:
                    trials.append((cfg, start, moves, suffix, clock))
        stats["candidates"] = len(trials)
        print(f"{len(trials)} candidates, time target measured at {clock} frames", flush=True)
        for demo, first, elapsed, cost in pool.imap(_run, trials):
            stats["verification_steps"] += cost
            stats["timing_matches"] += int(elapsed == clock)
            if demo:
                found.append((demo, first))
    # For identical initial observations prefer the same action sequence, maximizing
    # coverage across openings. Do not train contradictory labels on the same state.
    groups = Counter(tuple(d.moves) for d, _ in found)
    assignments = {}
    selected = {}
    for demo, key in sorted(found, key=lambda x: -groups[tuple(x[0].moves)]):
        if assignments.setdefault(key, demo.moves) == demo.moves:
            selected[(demo.start["frames"], demo.start["profile"])] = demo
    print(
        dict(
            stats,
            verified=len(found),
            unique_openings=len(selected),
            families=len({tuple(d.moves) for d in selected.values()}),
            profiles=dict(Counter(r.start["profile"] for r in selected.values())),
        ),
        flush=True,
    )
    return list(selected.values())


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--budget", type=int, default=16000)
    p.add_argument("--seed", type=int, default=2135)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--align", action="store_true")
    args = p.parse_args()
    rows, spec = read_demos(args.input)
    demos = search(
        rows, spec, args.workers, args.count, args.budget, args.seed, args.rounds, args.align
    )
    if not demos:
        raise ValueError("No verified campaign in this budget")
    save_demos(
        args.output, demos, dict(spec, search_seed=args.seed, rounds=args.rounds, align=args.align)
    )


if __name__ == "__main__":
    main()
