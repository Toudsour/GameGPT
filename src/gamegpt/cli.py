"""Unified CLI entry point: train, eval, play, demos."""

import argparse
import os
from datetime import datetime
from pathlib import Path

from .config import load_config

DEFAULT_CHECKPOINT = Path("checkpoints/mario-research.pt")


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(prog="gamegpt")
    cmd = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")

    train_cmd = cmd.add_parser("train", parents=[common], help="Run standard RL training pipeline")
    train_cmd.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    train_cmd.add_argument("--run", type=Path)
    train_cmd.add_argument("--updates", type=int, help="Total updates, including resumed updates")
    train_cmd.add_argument("--resume", type=Path)

    eval_cmd = cmd.add_parser(
        "eval",
        parents=[common],
        help="Standard evaluation (dev/test panel, base campaign or stage)",
    )
    eval_cmd.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_CHECKPOINT)
    eval_cmd.add_argument("--split", choices=("base", "dev", "test"), default="dev")
    eval_cmd.add_argument("--cases", type=int, help="Limit dev cases (multiple of 4)")
    eval_cmd.add_argument("--stage", help="Evaluate a single stage, e.g. 1-1")
    eval_cmd.add_argument("--workers", type=int, default=16)
    eval_cmd.add_argument("--compare-to", type=Path, help="Paired control checkpoint (dev only)")
    eval_cmd.add_argument("--output", type=Path)
    eval_cmd.add_argument("--no-graph", action="store_true")

    play_cmd = cmd.add_parser("play", parents=[common], help="Record a greedy gameplay video")
    play_cmd.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_CHECKPOINT)
    play_cmd.add_argument("--stage", help="Start at a specific stage, e.g. 1-2")
    play_cmd.add_argument("--output", type=Path)

    demos_cmd = cmd.add_parser("demos", parents=[common], help="Generate verified teacher demos")
    demos_cmd.add_argument("--teacher", type=Path, default=DEFAULT_CHECKPOINT)
    demos_cmd.add_argument("--output", type=Path, required=True)
    demos_cmd.add_argument("--seed", type=int, default=5071)
    demos_cmd.add_argument("--cases", type=int, default=16)

    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check GPU access or use --device cpu.")

    if args.command == "train":
        config_path = args.resume.parent / "config.yaml" if args.resume else args.config
        config = load_config(config_path)
        if args.updates is not None:
            if args.updates <= 0:
                parser.error("--updates must be positive")
            config["train"]["updates"] = args.updates
        directory = args.run or (
            args.resume.parent
            if args.resume
            else Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        from .pipeline import run_experiment

        run_experiment(config, directory, args.device, args.resume)
    elif args.command == "demos":
        from .data.demos import generate_teacher_demos

        generate_teacher_demos(
            args.teacher, args.output, seed=args.seed, cases=args.cases, device=args.device
        )
    elif args.command == "eval":
        from .eval.evaluator import run_standard_eval

        if not args.checkpoint.is_file():
            parser.error(f"Missing {args.checkpoint}. Supply a trained policy checkpoint.")
        run_standard_eval(
            args.checkpoint,
            device=args.device,
            split=args.split,
            cases=args.cases,
            stage=args.stage,
            workers=args.workers,
            compare_to=args.compare_to,
            output=args.output,
            no_graph=args.no_graph,
        )
    else:
        from .eval.evaluator import record_video

        if not args.checkpoint.is_file():
            parser.error(f"Missing {args.checkpoint}. Supply a trained policy checkpoint.")
        output = args.output
        if output is None and args.checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
            output = Path("outputs") / f"play-{datetime.now().strftime('%Y%m%d-%H%M%S')}.mp4"
        record_video(args.checkpoint, args.device, output, stage=args.stage)


if __name__ == "__main__":
    main()
