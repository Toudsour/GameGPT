"""Counterfactual buttons at training states and bounded recovery demonstrations."""

import argparse
import multiprocessing as mp
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..envs import make
from ..envs.controls import FULL, LAYOUTS, layout_for, remap
from .demos import Demo, read_demos, save_demos


def _responses(env, snapshot, follow):
    """Compare an immediate image and the next one under the same follow-up."""
    hashes = []
    for action in range(len(FULL)):
        env.restore(snapshot)
        image, _, done, timeout, info = env.step(action)
        response = sha256(image)
        if not (done or timeout):
            image, _, _, _, info = env.step(follow)
            response.update(image)
        hashes.append((response.digest(), info["reason"]))
    basic = {hashes[i] for i in remap(LAYOUTS["standard14"], FULL)}
    without_up = {hashes[i] for i in remap(LAYOUTS["standard14"][:-1], FULL)}
    result = Counter(
        states=1,
        distinct14=len(basic),
        distinct36=len(set(hashes)),
        extra=int(len(set(hashes)) > len(basic)),
        up_new=int(basic != without_up),
    )
    for vertical in ("UP", "DOWN"):
        pairs = [(keys, hashes[i]) for i, keys in enumerate(FULL) if vertical in keys]
        result[vertical] = int(
            any(
                hashes[FULL.index(tuple(k for k in keys if k != vertical))] != v
                for keys, v in pairs
            )
        )
    return result


def _finish(env, seq, begin, counts):
    for k in range(begin, len(seq)):
        _, done, timeout, info = env.advance(seq[k])
        counts["branch_steps"] += 1
        if done or timeout:
            return k + 1 if info["success"] else None
    return None


def _branch(env, row, seq, controls, i, new, counts, repair):
    """Accept a correction only if the original continuation actually failed."""
    state = env.snapshot() if repair else None
    n = _finish(env, seq, i + 1, counts)
    if (repair and n is not None) or (not repair and n is None):
        return None
    moves = row.moves.copy()
    moves[i] = new
    if repair:
        counts["requiring_correction"] += 1
        for candidate, action in enumerate(controls):
            if action == seq[i + 1]:
                continue
            env.restore(state)
            alternative = seq.copy()
            alternative[i + 1] = action
            n = _finish(env, alternative, i + 1, counts)
            if n:
                moves[i + 1] = candidate
                break
    if n:
        return Demo(row.stage, row.start, moves[:n], i)
    return None


def _probe(task):
    row, cfg, trials, seed, stride, repair = task
    controls = remap(layout_for(cfg), FULL)
    seq = [controls[m] for m in row.moves]
    target = {**cfg, "controls": "full36", "stage": row.stage}
    target.pop("down_button", None)
    rng = np.random.default_rng(seed)
    result = Counter()
    recovered = []
    original = layout_for(cfg)
    with make(target) as env:
        env.reset(options=row.start)
        jumps = set(rng.choice(len(seq) - 12, size=min(trials, len(seq) - 12), replace=False))
        longest = 0
        for i, action in enumerate(seq):
            if (
                not repair
                and row.start["frames"] == 0
                and i + 1 < len(seq)
                and (i % stride == 0 or FULL[action] == ("DOWN",))
            ):
                snapshot = env.snapshot()
                result.update(_responses(env, snapshot, seq[i + 1]))
                env.restore(snapshot)
            if i in jumps:
                snapshot = env.snapshot()
                new = int(rng.choice([j for j in range(len(original)) if j != row.moves[i]]))
                expected = env.step(action)[0]
                env.restore(snapshot)
                after, _, done, timeout, info = env.step(controls[new])
                result["attempts"] += 1
                if not (timeout or done) and not np.array_equal(expected, after):
                    result["changed"] += 1
                    trace = _branch(env, row, seq, controls, i, new, result, repair)
                    if trace is not None:
                        recovered.append(trace)
                env.restore(snapshot)
            _, done, timeout, info = env.advance(action)
            longest = max(longest, env.stall)
            if done or timeout:
                if not info["success"] or i + 1 != len(seq):
                    raise ValueError("Original replay failed after restoring probe state")
        result["recovered"] = len(recovered)
        result["over64"] = int(longest >= 64)
    return result, longest, recovered


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--stride", type=int, default=24)
    p.add_argument(
        "--repair", action="store_true", help="Repair the next action of failed perturbations"
    )
    args = p.parse_args()
    if min(args.trials, args.workers, args.stride) < 1:
        p.error("Use positive trial, worker and stride counts")
    rows, spec = read_demos(args.input)
    tasks = [
        (row, spec["env"], args.trials, 1234 + i, args.stride, args.repair)
        for i, row in enumerate(rows)
        if row.stage != "campaign"
    ]
    totals, longest, successes = Counter(), 0, []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for stats, length, restored in pool.imap(_probe, tasks):
            totals.update(stats)
            longest = max(longest, length)
            successes.extend(restored)
    print(
        dict(
            totals,
            longest_stall=longest,
            demonstrations=len(tasks),
            recovered_stages=len({r.stage for r in successes}),
        )
    )
    save_demos(args.output, successes, dict(spec, trials=args.trials, repair=args.repair))


if __name__ == "__main__":
    main()
