"""Unified CLI entry point. Delay importing Torch so emulator workers stay light."""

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

    train_cmd = cmd.add_parser(
        "train", parents=[common], help="Train online RL (PPO/PPG or pixel RL)"
    )
    train_cmd.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    train_cmd.add_argument("--run", type=Path)
    train_cmd.add_argument(
        "--updates", type=int, help="Total updates, including any resumed updates"
    )
    train_cmd.add_argument("--resume", type=Path)

    demos_cmd = cmd.add_parser(
        "demos", parents=[common], help="Generate verified teaching demonstrations from a teacher"
    )
    demos_cmd.add_argument("--teacher", type=Path, default=DEFAULT_CHECKPOINT)
    demos_cmd.add_argument("--output", type=Path, required=True)
    demos_cmd.add_argument("--seed", type=int, default=5071)
    demos_cmd.add_argument("--cases", type=int, default=16)

    campaign_cmd = cmd.add_parser(
        "campaign", parents=[common], help="Play continuously from title through all 32 stages"
    )
    campaign_cmd.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    campaign_cmd.add_argument("--output", type=Path)
    campaign_cmd.add_argument("--split", choices=("base", "dev", "test"), default="base")
    campaign_cmd.add_argument("--limit", type=int, help="Limit development attempts")
    campaign_cmd.add_argument("--reset-history", action="store_true")

    suite_cmd = cmd.add_parser(
        "suite", parents=[common], help="Evaluate a policy independently across all stages"
    )
    suite_cmd.add_argument("--checkpoints", default=[DEFAULT_CHECKPOINT], type=Path, nargs="+")
    suite_cmd.add_argument("--output", required=True, type=Path)
    suite_cmd.add_argument("--split", choices=("base", "dev", "test"), default="dev")
    suite_cmd.add_argument(
        "--cases", type=int, help="Development starts per stage, multiple of four"
    )
    suite_cmd.add_argument("--stages", nargs="+", help="Subset of stages for diagnostics")
    suite_cmd.add_argument("--sample-seed", type=int)
    suite_cmd.add_argument("--no-stall", action="store_true")
    suite_cmd.add_argument("--freeze-frame", action="store_true")

    eval_cmd = cmd.add_parser("evaluate", parents=[common], help="Evaluate a policy on one stage")
    eval_cmd.add_argument("--split", choices=("dev", "test", "base"), default="dev")
    eval_cmd.add_argument("--workers", type=int, default=16)
    eval_cmd.add_argument("--limit", type=int, help="Use only the first N development cases")
    eval_cmd.add_argument("--freeze-frame", action="store_true")

    play_cmd = cmd.add_parser("play", parents=[common], help="Record a greedy gameplay video")
    for sub in (eval_cmd, play_cmd):
        sub.add_argument("--stage", help="Start at a specific stage, e.g. 1-2")

    transfer_cmd = cmd.add_parser(
        "transfer", parents=[common], help="Zero-shot evaluation across all stages"
    )
    transfer_cmd.add_argument("--workers", type=int, default=16)
    transfer_cmd.add_argument("--sample-seed", type=int)
    transfer_cmd.add_argument("--no-stall", action="store_true")

    for sub in (eval_cmd, play_cmd, transfer_cmd):
        sub.add_argument("--checkpoint", type=Path)
        sub.add_argument("--output", type=Path)

    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check GPU access or use --device cpu.")

    if args.command == "demos":
        from .data.demos import generate_teacher_demos

        generate_teacher_demos(
            args.teacher, args.output, seed=args.seed, cases=args.cases, device=args.device
        )
        return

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
        if "intrinsic" in config:
            from .algorithms.pixel_rl import train_pixel_rl

            train_pixel_rl(config, directory, args.device, args.resume)
        else:
            from .algorithms.rl_trainer import train_rl

            train_rl(config, directory, args.device, args.resume)
        return

    if args.command == "campaign":
        from .eval.runner import evaluate_campaign

        output = args.output or Path("outputs") / datetime.now().strftime(
            "campaign-%Y%m%d-%H%M%S.json"
        )
        evaluate_campaign(
            args.checkpoint, output, args.device, args.split, args.limit, args.reset_history
        )
        print(f"Saved {output}")
        return

    if args.command == "suite":
        from .eval.runner import evaluate_suite

        evaluate_suite(
            args.checkpoints,
            args.output,
            args.device,
            args.split,
            count=args.cases,
            stages=args.stages,
            sample_seed=args.sample_seed,
            no_stall=args.no_stall,
            freeze_frame=args.freeze_frame,
        )
        return

    checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    if not checkpoint.is_file():
        parser.error(f"Missing {checkpoint}. Supply a trained policy with --checkpoint.")

    if args.command == "transfer":
        from .eval.runner import evaluate_transfer

        if args.workers < 1:
            parser.error("Use a positive worker count.")
        directory = args.output or Path("outputs") / datetime.now().strftime(
            "transfer-%Y%m%d-%H%M%S"
        )
        evaluate_transfer(
            checkpoint,
            args.device,
            args.workers,
            directory,
            no_stall=args.no_stall,
            sample_seed=args.sample_seed,
        )
        return

    from .eval.runner import evaluate_stage, record_video

    suffix = ".json" if args.command == "evaluate" else ".mp4"
    if args.output is None and checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
        name = args.command + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        args.output = Path("outputs") / (name + suffix)
    if args.output and args.output.suffix.lower() != suffix:
        parser.error(f"Expected a {suffix} output file.")
    if args.command == "evaluate":
        if args.workers < 1 or (args.limit is not None and (args.limit < 1 or args.split != "dev")):
            parser.error("Use positive worker counts and limit development cases only.")
        if args.freeze_frame and args.split != "dev":
            parser.error("--freeze-frame is only available for development cases.")
        evaluate_stage(
            checkpoint,
            args.device,
            args.split,
            args.workers,
            args.limit,
            args.output,
            freeze_frame=args.freeze_frame,
            stage=args.stage,
        )
    else:
        record_video(checkpoint, args.device, args.output, stage=args.stage)


if __name__ == "__main__":
    main()
