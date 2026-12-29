"""Paired online updates with optional imitation and a separate phasic critic."""

import argparse
import copy
import os
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import monotonic

from ..cli import get_config
from ..envs import mario
from ..envs.controls import layout_for
from ..envs.pool import Pool
from .data import Corpus, replay_sampler
from .freeze import development_key
from .measure import measure
from .offline import append_result, design, scores


class CapturedRollout:
    """Fixed-shape forward pass. Parameter tensors stay live through optimizer steps."""

    def __init__(self, model, history):
        import torch

        self.frames = history.frames.clone()
        self.previous = history.previous.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                model(self.frames, self.previous)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.logits, self.values = model(self.frames, self.previous)

    def __call__(self, frames, previous):
        self.frames.copy_(frames)
        self.previous.copy_(previous)
        self.graph.replay()
        return self.logits, self.values.clone()


def fit(cfg, pool, device, clean=None, recovery=None):
    import torch

    from ..training.trainer import build_learner, step

    t = monotonic()
    train = cfg["train"]
    seed = train["seed"]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model, optimizer, history, phase = build_learner(cfg, pool, device)
    actor = CapturedRollout(model, history) if history.frames.is_cuda else None
    replay = None
    if clean is not None:
        replay = replay_sampler(clean, recovery, train["replay_batch"], seed + 1001)
    wins = episodes = updates = 0
    entropy = []
    progress = defaultdict(list)
    freq = torch.zeros(pool.actions, dtype=torch.long, device=device)
    for update in range(1, train["updates"] + 1):
        stats, rows, actions = step(
            pool, model, optimizer, history, train, phase, replay=replay, actor=actor
        )
        freq.scatter_add_(0, actions, torch.ones_like(actions))
        wins += sum(r["success"] for r in rows)
        for row in rows:
            progress[row.get("stage", "single")].append(row["progress"])
        episodes += len(rows)
        updates += stats["updates_used"]
        entropy.append(stats["entropy"])
        if update in (1, train["updates"]) or update % 32 == 0:
            print(
                f"  {update} updates, {wins}/{episodes} online, entropy {entropy[-1]:.3f}, {monotonic() - t:.1f}s",
                flush=True,
            )
    if phase:
        phase.finish(model, optimizer)
    torch.set_float32_matmul_precision("highest")
    counts = freq.tolist()
    controls = layout_for(cfg["env"])
    diagnostics = dict(
        steps=sum(counts),
        train_sec=round(monotonic() - t, 2),
        updates=updates,
        online_wins=wins,
        episodes=episodes,
        entropy=round(mean(entropy), 5),
        up=sum(c for c, m in zip(counts, controls, strict=True) if "UP" in m),
        down=sum(c for c, m in zip(counts, controls, strict=True) if "DOWN" in m),
    )
    if not train.get("initialize"):
        diagnostics["mean_stage_progress"] = (
            round(mean(mean(v) for v in progress.values()), 2) if progress else 0.0
        )
    return model, diagnostics


def parent_replay(path, files, config, device):
    """Rebuild exactly the supervised windows that initialized an online comparison."""
    import torch

    from .demos import demo_digest
    from .refine import supervised_data

    previous = torch.load(path, map_location="meta", weights_only=True)["config"]
    settings = previous.get("refinement", {})
    digests = [
        demo_digest(f)
        if settings.get("input_format") == "json-sha256"
        else sha256(f.read_bytes()).hexdigest()
        for f in files
    ]
    if settings.get("inputs") != digests:
        raise ValueError("Supply the parent's original demonstration archives, in order")
    windows, _, _ = supervised_data(files, settings, config, device, 8)
    if len(windows.valid) != settings["samples"]:
        raise ValueError("Reconstructed replay differs from the initialization corpus")
    return windows


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/research.yaml"))
    p.add_argument("--clean", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--perturbed", type=Path, default=Path("outputs/mario-lab/recovery.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--parent", type=Path, help="Start from a refined policy with the same architecture"
    )
    p.add_argument(
        "--extra",
        type=Path,
        nargs="*",
        default=[],
        help="Matching demonstration files used to refine the parent",
    )
    p.add_argument(
        "--scratch",
        nargs="+",
        choices=["cnn", "joint", "factor"],
        help="Start at random weights and explore the full action space",
    )
    p.add_argument(
        "--modes", nargs="+", choices=["online", "replay", "recovery"], default=["online"]
    )
    p.add_argument("--algorithms", nargs="+", choices=["ppo", "ppg"], default=["ppo"])
    p.add_argument("--optimizers", nargs="+", choices=["adam", "adamw"], default=["adam"])
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--seeds", nargs="+", type=int, default=[314159, 271828])
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--rate", type=float, default=7.5e-6)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument(
        "--focus",
        type=int,
        default=0,
        help="Sample only N decisions immediately after forced actions",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--keep", type=Path, help="Export one trial, or just the best eligible policy for a sweep"
    )
    args = p.parse_args()
    if args.focus < 0 or (args.focus and "recovery" not in args.modes):
        p.error("Choose a positive response length for recovery replay")
    if args.updates < 1 or args.rate <= 0 or args.weight < 0:
        p.error("Positive budget and learning rate required")
    from itertools import product

    if args.scratch and (args.modes != ["online"] or args.scale != 1):
        p.error("Use --scale 1 and online sampling for the random-start control")
    if (args.parent and args.scratch) or (args.extra and not args.parent):
        p.error(
            "Parent and random initialization are mutually exclusive; extra files require a parent"
        )
    trials = list(product(args.algorithms, args.modes, args.optimizers, args.seeds))
    if args.keep and (args.keep.exists() or len(args.scratch or []) > 1):
        p.error("Choose a fresh export path and a single action layout")
    import torch

    from ..suite import _cases

    torch.set_num_threads(2)
    source = get_config(args.config)
    if args.parent:
        source["train"].update(
            initialize=str(args.parent),
            initialize_sha256=sha256(args.parent.read_bytes()).hexdigest(),
        )
    cases = _cases(mario, "dev", args.cases) + mario.start_cases("base")
    for name in args.scratch or [None]:
        config = design(source, name) if name else source
        compare(config, name, trials, cases, args)


def compare(config, name, trials, cases, args):
    from ..checkpoint import save_atomic
    from ..training.trainer import stage_schedule

    env = config["env"]
    actions = layout_for(env)
    best = None
    clean = perturbed = None
    if set(args.modes) != {"online"}:
        if args.parent:
            clean = parent_replay(args.parent, [args.clean, *args.extra], config, args.device)
        else:
            clean = Corpus.read(args.clean, args.device).windows(
                actions, config["model"]["context"]
            )
    if "recovery" in args.modes:
        perturbed = Corpus.read(args.perturbed, args.device).windows(
            actions, config["model"]["context"]
        )
        if args.focus:
            perturbed.after_deviation(args.focus)
    with Pool(
        dict(env, fast_finish=True), config["train"]["envs"], stages=stage_schedule(config)
    ) as pool:
        for algorithm, mode, optimizer, seed in trials:
            cfg = copy.deepcopy(config)
            cfg["train"].update(
                algorithm=algorithm,
                optimizer=optimizer,
                seed=seed,
                learning_rate=args.rate,
                initial_logit_scale=args.scale,
                replay_batch=128,
                replay_weight=args.weight if mode != "online" else 0,
                updates=args.updates,
            )
            print(algorithm, mode, optimizer, seed, flush=True)
            model, metrics = fit(
                cfg,
                pool,
                args.device,
                None if mode == "online" else clean,
                perturbed if mode == "recovery" else None,
            )
            stats = measure(model, env, cases, args.device)
            append_result(
                args.output,
                dict(
                    **({"scratch": name} if name else {}),
                    **({"parent": cfg["train"]["initialize_sha256"]} if args.parent else {}),
                    **({"focus": args.focus, "source": args.perturbed.name} if args.focus else {}),
                    algorithm=algorithm,
                    mode=mode,
                    optimizer=optimizer,
                    seed=seed,
                    lr=args.rate,
                    scale=args.scale,
                    replay_weight=cfg["train"]["replay_weight"],
                    **metrics,
                    **scores(stats),
                ),
            )
            key = development_key(stats)
            if args.keep and (
                len(trials) == 1 or (key is not None and (best is None or key > best))
            ):
                best = key
                args.keep.parent.mkdir(parents=True, exist_ok=True)
                save_atomic(
                    dict(
                        model=model.state_dict(),
                        config=cfg,
                        shape=pool.shape,
                        actions=pool.actions,
                        iteration=args.updates,
                    ),
                    args.keep,
                )


if __name__ == "__main__":
    main()
