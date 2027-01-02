"""Generate verified teaching demonstrations using a frozen teacher policy."""

import argparse
import gzip
import json
import os
import time
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from ..envs.mario import STAGES
from ..envs.openings import eval_openings, sample_paired_openings
from ..envs.vec_env import VecEnv


@dataclass
class Demo:
    stage: str
    start: dict
    moves: list[int]

    def validate(self):
        frames = self.start["frames"]
        if frames % 4 not in (0, 1) or (not frames and self.start != eval_openings("base")[0]):
            raise ValueError("Only training openings may supply demonstrations")
        if self.stage not in (*STAGES, "campaign") or not self.moves:
            raise ValueError("Expected a non-empty training demonstration")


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
    """Hash the uncompressed JSON so gzip timestamps or filenames do not change identity."""
    with gzip.open(path, "rb") as f:
        return sha256(f.read()).hexdigest()


def load_demos(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    rows = []
    for item in payload["demos"]:
        if item.get("skip", -1) >= 0:
            raise ValueError("Perturbed demonstrations are not supported")
        row = Demo(stage=item["stage"], start=item["start"], moves=item["moves"])
        row.start["buttons"] = tuple(row.start["buttons"])
        row.validate()
        rows.append(row)
    return rows, payload["spec"]


def collect_demos(policy, config, device, cases):
    from ..eval.evaluator import run_episodes

    demos = []
    stages = list(STAGES)
    starts = [case for case in cases for _ in stages]

    def record(index, case, moves):
        demos.append(Demo(stages[index % len(stages)], case, list(moves)))

    env_config = dict(config, monitor_only=True)
    with VecEnv(env_config, len(stages), stages=stages) as pool:
        trials = run_episodes(
            policy,
            env_config,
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


def generate_teacher_demos(teacher_path, output_path, *, seed=5071, cases=16, device="cuda"):
    import torch

    from ..eval.evaluator import play_campaign
    from ..eval.policy import load_policy

    torch.set_num_threads(2)
    start_time = time.monotonic()
    model, cfg, digest = load_policy(teacher_path, device)
    opening_cases = sample_paired_openings(seed, cases, base=True)
    traces = collect_demos(model, cfg, device, opening_cases)
    if sum(r.start["frames"] == 0 for r in traces) != len(STAGES):
        raise RuntimeError("Teacher did not reproduce all independent base stages")
    print(f"Independent elapsed {time.monotonic() - start_time:.1f}s", flush=True)
    moves = []
    campaign = play_campaign(
        model, cfg, device, opening_cases[0], on_success=lambda _, actions: moves.extend(actions)
    )
    if not campaign["success"]:
        raise RuntimeError(f"Teacher completed {campaign['cleared']} campaign stages")
    traces.insert(0, Demo("campaign", opening_cases[0], moves))
    print(
        f"Campaign {len(moves)} decisions. Total {sum(len(r.moves) for r in traces)} samples, "
        f"{time.monotonic() - start_time:.1f}s",
        flush=True,
    )
    spec = dict(teacher=digest, env=cfg, seed=seed, cases=cases)
    save_demos(output_path, traces, spec)


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("checkpoints/mario-research.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5071)
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    generate_teacher_demos(
        args.teacher, args.output, seed=args.seed, cases=args.cases, device=args.device
    )


if __name__ == "__main__":
    main()
