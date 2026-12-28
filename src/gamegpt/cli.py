"""Small CLI. Delay importing Torch so emulator workers stay light."""

import argparse
import os
from datetime import datetime
from pathlib import Path

import yaml

DEFAULT_CHECKPOINT = Path("checkpoints/best.pt")


def get_config(path):
    config = yaml.safe_load(path.read_text())
    for section in ("env", "model", "train"):
        if not isinstance(config, dict) or not isinstance(config.get(section), dict):
            raise ValueError(f"Missing {section} mapping")
    train = config["train"]
    for group, keys in (
        ("train", ("envs", "horizon", "updates", "minibatch", "epochs", "save_every")),
        ("model", ("context", "width", "layers", "heads")),
    ):
        for key in keys:
            value = config[group].get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{group}.{key} must be a positive integer")
    for key in ("gamma", "gae_lambda"):
        if not 0 <= train[key] <= 1:
            raise ValueError(f"train.{key} must be in [0, 1]")
    if config["model"]["width"] % config["model"]["heads"]:
        raise ValueError("model.width must be divisible by heads")
    return config


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    ap = argparse.ArgumentParser(prog="gamegpt")
    cmd = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--env", default="mario")
    common.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    study = cmd.add_parser("study", help="Prepare, train, score or promote visual trials")
    study.add_argument(
        "action", choices=("prepare", "fit", "score", "advance", "represent", "lock")
    )
    study.add_argument("--plan", type=Path, default=Path("configs/search50.yaml"))
    study.add_argument("--root", type=Path, default=Path("outputs/search50"))
    study.add_argument("--budget", type=int, default=40)
    study.add_argument("--seed", type=int, default=314159)
    study.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    study.add_argument("--workers", type=int, default=32)
    study.add_argument("--include", nargs="+")
    train = cmd.add_parser("train", parents=[common])
    train.add_argument("--config", type=Path)
    train.add_argument("--run", type=Path)
    train.add_argument("--updates", type=int, help="Total updates, including any resumed updates")
    train.add_argument("--resume", type=Path)
    campaign = cmd.add_parser(
        "campaign", parents=[common], help="Play from the title without level selection or restores"
    )
    campaign.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    campaign.add_argument("--output", type=Path)
    campaign.add_argument("--split", choices=("base", "dev", "test"), default="base")
    campaign.add_argument("--limit", type=int, help="Limit development attempts")
    campaign.add_argument("--reset-history", action="store_true")
    imitate = cmd.add_parser("imitate", parents=[common], help="Fit successful training rollouts")
    imitate.add_argument("--config", type=Path, default=Path("configs/all-stages.yaml"))
    imitate.add_argument("--run", type=Path, required=True)
    imitate.add_argument("--records", type=Path, required=True, nargs="+")
    imitate.add_argument("--epochs", type=int, default=120)
    imitate.add_argument("--per-stage", type=int, default=1)
    imitate.add_argument(
        "--continuous",
        action="store_true",
        help="Verify and learn a complete sequential training route",
    )
    imitate.add_argument("--workers", type=int, default=6)
    imitate.add_argument("--campaign-records", type=Path, help="Also learn one continuous route")
    imitate.add_argument("--learning-rate", type=float, default=0.00022)
    suite = cmd.add_parser("suite", help="Measure a single shared policy on all training stages")
    suite.add_argument("--checkpoints", default=[DEFAULT_CHECKPOINT], type=Path, nargs="+")
    suite.add_argument("--output", required=True, type=Path)
    suite.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    suite.add_argument("--split", choices=("base", "dev", "test"), default="dev")
    suite.add_argument("--cases", type=int, help="Development starts per stage, multiple of four")
    suite.add_argument("--stages", nargs="+", help="Subset for development diagnostics")
    suite.add_argument(
        "--freeze", type=Path, help="Write the best development policy to this directory"
    )
    suite.add_argument("--sample-seed", type=int)
    suite.add_argument("--no-stall", action="store_true")
    suite.add_argument("--freeze-frame", action="store_true")
    average = cmd.add_parser("average", help="Average policy weights from one training run")
    average.add_argument("--run", required=True, type=Path)
    average.add_argument("--updates", required=True, type=int, nargs="+")
    average.add_argument("--output", required=True, type=Path)
    rank = cmd.add_parser("rank", help="Rank screen-only candidates on development images")
    rank.add_argument("--checkpoints", type=Path, required=True, nargs="+")
    rank.add_argument("--output", type=Path, required=True)
    rank.add_argument("--workers", type=int, default=32)
    rank.add_argument("--cases", type=int, default=128)
    rank.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    evaluate = cmd.add_parser("evaluate", parents=[common])
    evaluate.add_argument("--split", choices=("dev", "test", "base"), default="dev")
    evaluate.add_argument("--workers", type=int, default=16)
    evaluate.add_argument("--limit", type=int, help="Use only the first N development cases")
    evaluate.add_argument(
        "--freeze-frame",
        action="store_true",
        help="Development control that repeats the initial image for all decisions",
    )
    play = cmd.add_parser("play", parents=[common])
    for mode in (evaluate, play):
        mode.add_argument("--stage", help="Start at a specific stage, e.g. 1-2")
    transfer = cmd.add_parser(
        "transfer", parents=[common], help="Evaluate every stage without training"
    )
    transfer.add_argument("--workers", type=int, default=16)
    compare = cmd.add_parser("compare", help="Paired zero-shot evaluation of frozen checkpoints")
    compare.add_argument("--plan", type=Path, required=True)
    compare.add_argument("--cohort", required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    compare.add_argument("--workers", type=int, default=32)
    compare.add_argument("--sample-seed", type=int)
    compare.add_argument("--no-stall", action="store_true")
    compare.add_argument("--targets-only", action="store_true")
    transfer.add_argument(
        "--sample-seed",
        type=int,
        help="Sample from policy logits with a fixed seed instead of greedy actions",
    )
    transfer.add_argument(
        "--no-stall",
        action="store_true",
        help="Sensitivity check: keep the time limit, disable the stall cutoff",
    )
    for mode in (evaluate, play, transfer):
        mode.add_argument("--checkpoint", type=Path)
        mode.add_argument("--output", type=Path)
    args = ap.parse_args()
    import torch

    torch.set_num_threads(2)
    if args.command == "average":
        from .checkpoint import average_policies

        average_policies(args.run, args.updates, args.output)
        print(args.output)
        return
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable. Check GPU access or use --device cpu.")
    if args.command == "campaign":
        from .campaign import evaluate_campaign

        output = args.output or Path("outputs") / datetime.now().strftime(
            "campaign-%Y%m%d-%H%M%S.json"
        )
        evaluate_campaign(
            args.checkpoint, output, args.device, args.split, args.limit, args.reset_history
        )
        print(f"Saved {output}")
        return
    if args.command == "imitate":
        from .training.imitate import fit

        fit(
            get_config(args.config),
            args.run,
            args.device,
            args.records,
            args.per_stage,
            args.epochs,
            args.learning_rate,
            args.workers,
            continuous=args.continuous,
            campaign=args.campaign_records,
        )
        return
    if args.command == "suite":
        from .suite import benchmark

        benchmark(
            args.checkpoints,
            args.output,
            args.device,
            args.split,
            count=args.cases,
            stages=args.stages,
            freeze=args.freeze,
            sample_seed=args.sample_seed,
            no_stall=args.no_stall,
            freeze_frame=args.freeze_frame,
        )
        return
    if args.command == "study":
        from .study import advance, fit, lock, prepare, represent, score

        if args.action == "prepare":
            prepare(args.plan, args.root)
        elif args.action == "fit":
            fit(args.root, args.budget, args.seed, args.device, args.include)
        elif args.action == "represent":
            represent(args.root, args.seed, args.device, args.include)
        elif args.action == "score":
            score(args.root, args.budget, args.seed, args.device, args.workers, args.include)
        elif args.action == "lock":
            lock(args.root)
        else:
            advance(args.root, args.budget, args.seed)
        return
    if args.command == "rank":
        from .training.selection import rank

        rank(args.checkpoints, args.output, args.device, args.workers, args.cases)
        return
    if args.command == "compare":
        from .comparison import compare

        compare(
            args.plan,
            args.cohort,
            args.output,
            args.device,
            args.workers,
            sample_seed=args.sample_seed,
            no_stall=args.no_stall,
            targets_only=args.targets_only,
        )
        return
    if args.command == "train":
        path = args.config or (
            args.resume.parent / "config.yaml"
            if args.resume
            else Path("configs") / f"{args.env}.yaml"
        )
        config = get_config(path)
        if "intrinsic" in config:
            from .training.explore import run
        else:
            from .training.trainer import run
        if args.updates is not None:
            if args.updates <= 0:
                ap.error("--updates must be positive")
            config["train"]["updates"] = args.updates
        directory = args.run or (
            args.resume.parent
            if args.resume
            else Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        run(config, directory, args.device, args.resume)
    else:
        from .evaluate import evaluate, play

        checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
        if not checkpoint.is_file():
            ap.error(f"Missing {checkpoint}. Supply a trained policy with --checkpoint.")
        if args.command == "transfer":
            from .transfer import benchmark

            if args.workers < 1:
                ap.error("Use a positive worker count.")
            directory = args.output or Path("outputs") / datetime.now().strftime(
                "transfer-%Y%m%d-%H%M%S"
            )
            benchmark(
                checkpoint,
                args.device,
                args.workers,
                directory,
                no_stall=args.no_stall,
                sample_seed=args.sample_seed,
            )
            return
        suffix = ".json" if args.command == "evaluate" else ".mp4"
        if args.output is None and checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
            name = args.command + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            args.output = Path("outputs") / (name + suffix)
        if args.output and args.output.suffix.lower() != suffix:
            ap.error(f"Expected a {suffix} output file.")
        if args.command == "evaluate":
            if args.workers < 1 or (
                args.limit is not None and (args.limit < 1 or args.split != "dev")
            ):
                ap.error("Use positive worker counts and limit development cases only.")
            if args.freeze_frame and args.split != "dev":
                ap.error("--freeze-frame is only available for development cases.")
            evaluate(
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
            play(checkpoint, args.device, args.output, stage=args.stage)


if __name__ == "__main__":
    main()
