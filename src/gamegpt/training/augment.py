"""Test the robustness of training trajectories on more training-only starts."""

import argparse
import json
import multiprocessing as mp
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..envs import make
from ..envs.mario import ACTIONS, STAGES, below_playfield
from ..envs.mario_screen import PROFILES, _prefix, start_cases


def openings(seed, count, base=False):
    """Sample from the training phases, independently of the frozen dev/test panels."""
    if not 4 <= count <= 256 or count % 4:
        raise ValueError("Use 4 to 256 paired training starts in multiples of 4")
    rng = np.random.default_rng(seed)
    slots = [64 + 4 * i + j for i in range(32) for j in (0, 1)]
    chosen = rng.choice(slots, size=count // 4, replace=False)
    cases = [_prefix(rng, p, int(t)) for t in chosen for p in PROFILES]
    return (start_cases("base") if base else []) + cases


def try_actions(env, start, actions):
    env.reset(options=start)
    value = 0.0
    longest = 0
    for i, a in enumerate(actions, 1):
        reward, done, timeout, end = env.advance(a)
        value += reward
        longest = i
        if done or timeout or below_playfield(env._ram()):
            break
    if not longest or not end["success"]:
        return None, longest
    return dict(
        success=True,
        progress=end["progress"],
        reward=value,
        actions=actions[:longest],
        steps=longest,
        end=end,
    ), longest


def probe(task):
    path, out, seed, count, base = task
    data = path.read_bytes()
    r = json.loads(data)
    spec = r["spec"]
    stage = spec["stage"]
    target = out / stage / (sha256(data).hexdigest() + ".json")
    if target.exists():
        saved = json.loads(target.read_text())
        if (saved["seed"], saved["count"], saved["base"]) != (seed, count, base):
            raise ValueError("Use a clean output directory when changing openings")
        return stage, saved["hits"], saved["steps"]
    if not r["success"] or spec["start"]["frames"] % 4 not in (0, 1):
        raise ValueError("Expected a successful training trace")
    records = []
    budget = 0
    # Continue briefly if the altered start places the agent just short of the goal.
    actions = r["actions"] + [ACTIONS.index(("RIGHT", "B"))] * 25
    with make(dict(spec["config"], stage=stage)) as env:
        for i, c in enumerate(openings(seed, count, base)):
            result, cost = try_actions(env, c, actions)
            budget += cost
            if result:
                result["spec"] = dict(
                    stage=stage, config=spec["config"], start=c, parent=str(path), index=i
                )
                records.append(result)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(
                source=str(path),
                seed=seed,
                count=count,
                base=base,
                steps=budget,
                hits=len(records),
                successful=records,
            )
        )
    )
    tmp.replace(target)
    return stage, len(records), budget


def choose(source, directory, limit=1):
    """Pick the most robust trace(s) per level, including the original training example."""
    if limit < 1:
        raise ValueError("Invalid number of routes")
    directory.mkdir(parents=True, exist_ok=False)
    selected = {}
    for stage in STAGES:
        options = []
        for f in sorted((source / stage).glob("*.json")):
            d = json.loads(f.read_text())
            p = Path(d["source"])
            data = p.read_bytes()
            if sha256(data).hexdigest() != f.stem:
                raise ValueError(f"Changed training record: {p}")
            origin = json.loads(data)
            options.append((d["hits"], -len(origin["actions"]), d, origin))
        options.sort(key=lambda x: x[:2], reverse=True)
        for rank, (hits, _, d, origin) in enumerate(options[:limit]):
            selected.setdefault(stage, []).append(dict(path=d["source"], hits=hits))
            for k, r in enumerate([origin, *d["successful"]]):
                (directory / f"{stage}-{rank}-{k:03}.json").write_text(json.dumps(r))
    if not selected:
        raise ValueError("No measured training routes")
    print(json.dumps(selected), flush=True)


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=50230)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--select", type=Path)
    ap.add_argument("--limit", type=int, default=1)
    args = ap.parse_args()
    paths = {}
    for folder in args.records:
        if not folder.is_dir():
            ap.error(f"Cannot read records in {folder}")
        for f in sorted(folder.rglob("*.json")):
            raw = f.read_bytes()
            if json.loads(raw)["success"]:
                paths[sha256(raw).hexdigest()] = f
    if not paths:
        ap.error("No successful training trajectories found")
    tasks = [(f, args.output, args.seed, args.count, args.base) for f in paths.values()]
    n = won = used = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for _stage, hits, steps in pool.imap_unordered(probe, tasks):
            n += 1
            won += hits
            used += steps
            if n % 16 == 0 or n == len(tasks):
                print(
                    f"{n}/{len(tasks)} trajectories, {won} successful replays, {used} steps",
                    flush=True,
                )
    if args.select:
        choose(args.output, args.select, args.limit)


if __name__ == "__main__":
    main()
