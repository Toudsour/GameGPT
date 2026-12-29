"""Reconstruct training demonstrations using the frozen release as teacher."""

import argparse
import gzip
import json
import os
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from ..envs.controls import layout_for, remap
from ..envs.mario import STAGES, start_cases
from ..envs.pool import Pool
from ..training.augment import openings


@dataclass
class Demo:
    stage: str
    start: dict
    moves: list[int]
    # Exclude forced deviations from supervised targets.
    skip: int = -1

    def validate(self):
        frames = self.start["frames"]
        if frames % 4 not in (0, 1) or (not frames and self.start != start_cases("base")[0]):
            raise ValueError("Only training openings may supply demonstrations")
        if self.stage not in (*STAGES, "campaign") or not self.moves:
            raise ValueError("Expected a non-empty training demonstration")
        if not -1 <= self.skip < len(self.moves):
            raise ValueError("Invalid perturbation index")


def mark_departures(rows, source, target, start, stop, length):
    """Replace the end of a wait with a real button, never an extra input token.

    This changes training proposals only. An edited proposal must still pass a
    full replay before any of its actions can enter a gradient update.
    """
    keys = layout_for(target)
    mapping = remap(layout_for(source), keys)
    neutral, up = keys.index(()), keys.index(("UP",))
    result = []
    for i, row in enumerate(rows):
        moves = [mapping[x] for x in row.moves]
        if start <= i < stop and row.stage != "campaign":
            departure = next((j for j, m in enumerate(moves) if m != neutral), 0)
            if departure >= length:
                moves[departure - length : departure] = [up] * length
        result.append(Demo(row.stage, row.start, moves, row.skip))
    return result


def save_demos(path, demos, spec):
    if not demos:
        raise ValueError("No successful training episodes")
    for row in demos:
        row.validate()
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(dict(spec=spec, demos=[asdict(t) for t in demos]), separators=(",", ":"))
    with path.open("xb") as out:
        out.write(gzip.compress(payload.encode(), mtime=0))


def demo_digest(path):
    """Hash the data, not the optional gzip timestamp or destination filename."""
    with gzip.open(path, "rb") as f:
        return sha256(f.read()).hexdigest()


def read_demos(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    rows = [Demo(**data) for data in payload["demos"]]
    for row in rows:
        row.start["buttons"] = tuple(row.start["buttons"])
        row.validate()
    return rows, payload["spec"]


def collect(policy, config, device, cases):
    from ..evaluate import run_trials

    demos = []
    stages = list(STAGES)
    starts = [case for case in cases for _ in stages]

    def record(index, case, moves):
        demos.append(Demo(stages[index % len(stages)], case, list(moves)))

    env = dict(config, monitor_only=True)
    with Pool(env, len(stages), stages=stages) as pool:
        trials = run_trials(
            policy,
            env,
            starts,
            len(stages),
            device,
            shared_pool=pool,
            on_success=record,
            log_every=8,
        )
    print(
        f"{len(demos)}/{len(trials)} successes in {sum(r['steps'] for r in trials)} decisions",
        flush=True,
    )
    return demos


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=Path("checkpoints/best.pt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=5071)
    p.add_argument("--cases", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    import torch

    from ..campaign import play_campaign
    from ..inference import load_policy

    torch.set_num_threads(2)
    t = time.monotonic()
    model, cfg, digest = load_policy(args.teacher, args.device)
    cases = openings(args.seed, args.cases, base=True)
    traces = collect(model, cfg, args.device, cases)
    if sum(r.start["frames"] == 0 for r in traces) != len(STAGES):
        raise RuntimeError("Teacher did not reproduce all independent base stages")
    print(f"Independent elapsed {time.monotonic() - t:.1f}s", flush=True)
    moves = []
    campaign = play_campaign(
        model, cfg, args.device, cases[0], on_success=lambda _, actions: moves.extend(actions)
    )
    if not campaign["success"]:
        raise RuntimeError(f"Teacher completed {campaign['cleared']} campaign stages")
    traces.insert(0, Demo("campaign", cases[0], moves))
    print(
        f"Campaign {len(moves)} decisions. Total {sum(len(r.moves) for r in traces)} samples, "
        f"{time.monotonic() - t:.1f}s",
        flush=True,
    )
    spec = dict(teacher=digest, env=cfg, seed=args.seed, cases=args.cases)
    save_demos(args.output, traces, spec)


if __name__ == "__main__":
    main()
