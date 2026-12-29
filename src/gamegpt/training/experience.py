"""Training-only exploration of the RAM reward. Never consulted during evaluation."""

import argparse
import json
import multiprocessing as mp
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..envs import make
from ..envs.mario import ACTIONS, STAGES, below_playfield, start_cases, training_start


@dataclass
class Branch:
    score: float
    progress: int
    path: bytes
    snapshot: tuple
    grounded: bool


def proposals(rng, count, diverse, actions=ACTIONS):
    """A prior over action durations, with the two most common controls of the 1-1 policy."""
    run = actions.index(("RIGHT", "B"))
    jump = actions.index(("RIGHT", "A", "B"))
    button = rng.choice([run, jump])
    # Unusually long gaps between jumps can uncover alternative paths.
    spacing = rng.choice([0, 0, 0, 1, 2])
    while count:
        action = rng.randrange(len(actions)) if rng.random() < diverse else button
        if spacing and action == run:
            steps = min(count, rng.choice((1, 5, 9, 12, 17, 20, 31, 45)) * spacing)
        else:
            steps = min(count, rng.choice((1, 2, 2, 3, 3, 4, 5, 6, 8, 10)))
        yield from [action] * steps
        button = run if button == jump else jump
        count -= steps


def alignment_prefix(actions=ACTIONS):
    """Candidate for the training search only. Both controls move to the left boundary."""
    left = actions.index(("LEFT",))
    left_run = actions.index(("LEFT", "B"))
    return bytes([left_run] * 7 + [left] * 4 + [left_run] * 3)


def explore(game, start, rng, budget, prefix=b"", *, initial_state=None):
    if initial_state is None:
        game.reset(options=start)
    else:
        game.restore(initial_state)
    score = 0.0
    if budget <= len(prefix):
        raise ValueError("Exploration budget must exceed the candidate prefix length")
    for action in prefix:
        reward, done, timeout, info = game.advance(action)
        score += reward
        if done or timeout:
            raise ValueError("Invalid training prefix")
    root = Branch(score, game.best, prefix, game.snapshot(), True)
    archive = {root.progress // 64: [root]}
    best = root
    used, trials, improved = len(prefix), 0, 0
    while used < budget:
        trials += 1
        age = trials - improved
        head = best.progress // 64
        # Back up farther if a promising high-return prefix leads into a dead end.
        back = min(
            head,
            rng.randrange(min(21, 4 + age // 12))
            if rng.random() < 0.28
            else rng.choice([0, 0, 1, 1, 2, 2, 3, 4, 5]),
        )
        cells = [k for k in archive if k <= head - back]
        candidates = archive[max(cells)] if cells else [root]
        if rng.random() < 0.55:
            ground = [n for n in candidates if n.grounded]
            if ground:
                candidates = ground
        parent = max(rng.choices(candidates, k=rng.choice([1, 1, 2, 4])), key=lambda n: n.score)
        game.restore(parent.snapshot)
        path = bytearray(parent.path)
        value = parent.score
        width = min(budget - used, rng.choice([19, 26, 43, 82]) + 6 * back)
        diversity = rng.choice([0, 0, 0.04, 0.15, 0.35])
        for i, action in enumerate(proposals(rng, width, diversity, game.actions)):
            reward, done, timeout, info = game.advance(action)
            used += 1
            value += reward
            path.append(action)
            if info["success"]:
                return dict(
                    success=True,
                    progress=info["progress"],
                    reward=value,
                    actions=list(path),
                    steps=used,
                    trials=trials,
                    end=info,
                )
            if done or timeout or below_playfield(game._ram()):
                break
            if game.stall > 15 and info["progress"] < best.progress - 192:
                break
            if reward <= 0 or (i % 3 != 2 and i + 1 != width):
                continue
            node = Branch(
                value, info["progress"], bytes(path), game.snapshot(), game._ram()[0x1D] == 0
            )
            if node.progress > best.progress:
                best, improved = node, trials
            elif node.progress == best.progress and node.score > best.score:
                best = node
            cell = archive.setdefault(node.progress // 64, [])
            if len(cell) >= 28:
                # Keep an elite prefix and a moving population of other landings.
                cell.sort(key=lambda n: n.score, reverse=True)
                cell.pop(rng.randrange(3, len(cell)))
            cell.append(node)
    return dict(
        success=False,
        progress=best.progress,
        reward=best.score,
        actions=list(best.path),
        steps=used,
        trials=trials,
    )


def _work(task):
    cfg, stage, out, seed, budget, base, align = task
    path = out / (stage + ".json")
    game_seed = seed * 32 + STAGES.index(stage)
    start = start_cases("base")[0] if base else training_start(np.random.default_rng(game_seed))
    spec = dict(
        stage=stage, seed=game_seed, budget=budget, config=cfg, start=start, version=4, align=align
    )
    out.mkdir(parents=True, exist_ok=True)
    if path.exists():
        record = json.loads(path.read_text())
        if record["spec"] != json.loads(json.dumps(spec)):
            raise ValueError(f"Different exploration run at {path}")
        return stage, record["success"], record["progress"], record["steps"]
    with make(dict(cfg, stage=stage)) as game:
        record = explore(
            game,
            start,
            random.Random(game_seed),
            budget,
            alignment_prefix(game.actions) if align else b"",
        )
        # Verify the entire trace from the start with no jumps between saves.
        _, initial = game.reset(options=start)
        terminal = False
        value = 0.0
        last = initial
        for action in record["actions"]:
            if terminal:
                raise ValueError("Trace continued after terminal state")
            reward, done, timeout, last = game.advance(action)
            value += reward
            terminal = done or timeout
        if (
            last["progress"] != record["progress"]
            or bool(last.get("success")) != record["success"]
            or abs(record["reward"] - value) > 1e-6
        ):
            raise ValueError(f"Failed to replay the selected training trace at {stage}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(spec=spec, **record), indent=2))
    tmp.replace(path)
    return stage, record["success"], record["progress"], record["steps"]


def replay(record):
    """Re-render successful training traces. Each label follows, never precedes, its image."""
    spec = record["spec"]
    start = spec["start"]
    if start["frames"] and start["frames"] % 4 not in (0, 1):
        raise ValueError("Only training prefixes may enter the replay buffer")
    images, rewards = [], []
    with make(dict(spec["config"], stage=spec["stage"])) as game:
        obs, _ = game.reset(options=start)
        terminal = False
        for action in record["actions"]:
            if terminal:
                raise ValueError("Trajectory continued after a terminal event")
            images.append(obs)
            obs, reward, done, timeout, info = game.step(action)
            rewards.append(reward)
            terminal = done or timeout
    if not terminal or not info["success"] or abs(sum(rewards) - record["reward"]) > 1e-5:
        raise ValueError("Imitation requires a replayed successful training episode")
    return (
        np.stack(images),
        np.asarray(record["actions"], np.int64),
        np.asarray(rewards, np.float32),
    )


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/all-stages.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--seeds", type=int, nargs="+", help="Batch into one directory per seed")
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--align", action="store_true", help="Probe a shared training prefix")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    if args.budget < 1 or args.workers < 1 or len(args.stages) != len(set(args.stages)):
        parser.error("Use a positive budget, positive worker count and distinct stages")
    cfg = yaml.safe_load(args.config.read_text())["env"]
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or [args.seed]
    if len(set(seeds)) != len(seeds):
        parser.error("Use distinct seeds")
    tasks = [
        (
            cfg,
            stage,
            args.output / str(seed) if args.seeds else args.output,
            seed,
            args.budget,
            args.base,
            args.align,
        )
        for seed in seeds
        for stage in args.stages
    ]
    found = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for s, won, x, cost in pool.imap_unordered(_work, tasks):
            found += int(won)
            print(f"{s} | success={won} | progress={x} | {cost} search steps", flush=True)
    print(f"Training traces: {found}/{len(tasks)} verified successes", flush=True)


if __name__ == "__main__":
    main()
