"""Online RL training (PPO / PPG), checkpointing and paired algorithm sweeps."""

import argparse
import copy
import hashlib
import io
import json
import os
import time
from collections import defaultdict, deque
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from ..config import apply_preset, load_config
from ..data.dataset import TrajectoryCorpus, make_demo_replay
from ..envs import get_backend, mario
from ..envs.controls import layout_for, validate_interface
from ..envs.vec_env import VecEnv
from ..eval.fast_eval import evaluate_panel
from ..eval.policy import save_checkpoint
from ..eval.runner import select_eval_cases
from ..models import Agent, History
from . import ppo
from .pixel_rl import reconcile_metrics
from .ppg import PPGTrainer, build_optimizer


def stage_schedule(config):
    """Assign a fixed stage per environment lane so histories never cross levels."""
    train = config["train"]
    stages = train.get("stages")
    if stages is None:
        return None
    env = config["env"]
    available = get_backend(env["name"]).STAGES
    if stages == "all":
        stages = list(available)
    if (
        not isinstance(stages, list)
        or not stages
        or "stage" in env
        or any(s not in available for s in stages)
        or train["envs"] % len(stages)
    ):
        raise ValueError("Choose valid stages whose count divides train.envs")
    return stages * (train["envs"] // len(stages))


def initialize_policy(policy, pool, config):
    train = config["train"]
    data = Path(train["initialize"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != train.get("initialize_sha256"):
        raise ValueError("Initialization policy digest changed")
    init = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    source, target = layout_for(init["config"]["env"]), layout_for(config["env"])
    if (
        init["shape"] != pool.shape
        or init["actions"] != len(source)
        or pool.actions != len(target)
        or source != target
        or init["config"]["model"] != config["model"]
        or init["config"]["env"]["name"] != config["env"]["name"]
    ):
        raise ValueError("Incompatible initialization policy")
    policy.load_state_dict(init["model"])


def summarize_by_stage(outcomes):
    totals = {}
    for item in outcomes:
        row = totals.setdefault(item["stage"], dict(episodes=0, wins=0, progress=0, max_progress=0))
        row["episodes"] += 1
        row["wins"] += int(item["success"])
        row["progress"] += item["progress"]
        row["max_progress"] = max(row["max_progress"], item["progress"])
        if not item["success"]:
            reason = item["reason"]
            row[reason] = row.get(reason, 0) + 1
    return totals


def save_training_state(
    model, optimizer, pool, history, config, iteration, directory, recent, episodes, ppg=None
):
    policy = dict(
        model=model.state_dict(),
        config=config,
        iteration=iteration,
        shape=pool.shape,
        actions=pool.actions,
    )
    save_checkpoint(policy, directory / f"policy-{iteration:06d}.pt")
    full = dict(
        **policy,
        optimizer=optimizer.state_dict(),
        env_states=pool.call("snapshot", [None] * pool.count),
        frames=history.frames,
        previous=history.previous,
        rng=torch.get_rng_state(),
        recent=list(recent),
        episodes=episodes,
        cuda_rng=torch.cuda.get_rng_state() if history.frames.is_cuda else None,
    )
    if ppg is not None:
        full["phasic"] = ppg.state_dict()
    save_checkpoint(full, directory / "latest.pt")


def build_learner(config, pool, device, *, resume=False):
    train = config["train"]
    validate_interface(config["env"], pool.actions, config["model"])
    algorithm = train.get("algorithm", "ppo")
    if algorithm not in ("ppo", "ppg"):
        raise ValueError(f"Unknown algorithm {algorithm!r}")
    policy = Agent(pool.shape, pool.actions, **config["model"]).to(device)
    if not resume and train.get("initialize"):
        initialize_policy(policy, pool, config)
    optimizer = build_optimizer(policy, train)
    history = History(pool.reset(train["seed"]), policy.context, device)
    ppg = PPGTrainer(policy, train) if algorithm == "ppg" else None
    return policy, optimizer, history, ppg


def train_step(pool, policy, optimizer, history, train_cfg, ppg, *, aux_loss_fn=None, actor=None):
    batch, outcomes = ppo.collect_rollout(
        pool,
        policy,
        history,
        train_cfg,
        history.frames.device,
        critic=ppg.critic if ppg else None,
        actor=actor,
    )
    if ppg:
        stats = ppg.update(policy, optimizer, batch, aux_loss_fn=aux_loss_fn)
    else:
        stats = ppo.ppo_update(policy, optimizer, batch, train_cfg, aux_loss_fn=aux_loss_fn)
    return stats, outcomes, batch[2]


class CUDAGraphRollout:
    """Fixed-shape rollout forward pass captured into a CUDA graph."""

    def __init__(self, model, history):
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


def run_online_loop(cfg, pool, device, demos=None, *, aux_loss_fn=None):
    """Run an in-memory online RL experiment on a shared VecEnv pool."""
    start_time = time.monotonic()
    train_cfg = cfg["train"]
    seed = train_cfg["seed"]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    model, optimizer, history, ppg = build_learner(cfg, pool, device)
    actor = CUDAGraphRollout(model, history) if history.frames.is_cuda else None
    if demos is not None:
        if aux_loss_fn is not None:
            raise ValueError("Provide either demonstrations or a custom auxiliary loss")
        aux_loss_fn = make_demo_replay(demos, train_cfg["replay_batch"], seed + 1001)
    wins = episodes = updates = 0
    entropies = []
    progress = defaultdict(list)
    freq = torch.zeros(pool.actions, dtype=torch.long, device=device)
    for update in range(1, train_cfg["updates"] + 1):
        stats, rows, actions = train_step(
            pool, model, optimizer, history, train_cfg, ppg, aux_loss_fn=aux_loss_fn, actor=actor
        )
        freq.scatter_add_(0, actions, torch.ones_like(actions))
        wins += sum(r["success"] for r in rows)
        for row in rows:
            progress[row.get("stage", "single")].append(row["progress"])
        episodes += len(rows)
        updates += stats["updates_used"]
        entropies.append(stats["entropy"])
        if update in (1, train_cfg["updates"]) or update % 32 == 0:
            print(
                f"  {update} updates, {wins}/{episodes} online, entropy {entropies[-1]:.3f}, {time.monotonic() - start_time:.1f}s",
                flush=True,
            )
    if ppg:
        ppg.run_auxiliary_phase(model, optimizer)
    torch.set_float32_matmul_precision("highest")
    counts = freq.tolist()
    controls = layout_for(cfg["env"])
    diagnostics = dict(
        steps=sum(counts),
        train_sec=round(time.monotonic() - start_time, 2),
        updates=updates,
        online_wins=wins,
        episodes=episodes,
        entropy=round(mean(entropies), 5),
        up=sum(c for c, keys in zip(counts, controls, strict=True) if "UP" in keys),
        down=sum(c for c, keys in zip(counts, controls, strict=True) if "DOWN" in keys),
    )
    if not train_cfg.get("initialize"):
        diagnostics["mean_stage_progress"] = (
            round(mean(mean(v) for v in progress.values()), 2) if progress else 0.0
        )
    return model, diagnostics


def train_rl(config, directory, device, resume=None):
    """Run full checkpointed online PPO or PPG training with TensorBoard logging."""
    device = torch.device(device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    continuing = resume and Path(resume).resolve() == (directory / "latest.pt").resolve()
    if not continuing and (directory / "config.yaml").exists():
        raise FileExistsError("Run already exists. Use --resume or a new --run directory.")
    if (directory / "STOP").exists():
        raise RuntimeError(f"Move {directory / 'STOP'} before starting a new run or resuming.")
    train_cfg = config["train"]
    torch.manual_seed(train_cfg["seed"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    stages = stage_schedule(config)
    with VecEnv(config["env"], train_cfg["envs"], stages=stages) as pool:
        policy, optimizer, history, ppg = build_learner(config, pool, device, resume=resume)
        start = episodes = 0
        recent = deque(maxlen=100)
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            if "env_states" not in state:
                raise ValueError("Resume from latest.pt, which includes optimizer and game state.")
            prior = state["config"]
            prior["train"]["updates"] = train_cfg["updates"]
            if prior != config:
                raise ValueError("Resume configuration does not match the checkpoint.")
            policy.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if ppg:
                ppg.load_state_dict(state["phasic"])
            pool.call("restore", state["env_states"])
            history.frames = state["frames"].to(device)
            history.previous = state["previous"].to(device)
            torch.set_rng_state(state["rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            start, episodes = state["iteration"], state["episodes"]
            if start >= train_cfg["updates"]:
                raise ValueError(f"Choose --updates greater than the saved update {start}.")
            recent.extend(state["recent"])
            if continuing:
                reconcile_metrics(directory / "metrics.jsonl", start)
        (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        parameters = sum(p.numel() for p in policy.parameters())
        print(
            f"{device} | {parameters:,} parameters | {pool.count} environments | starting at {start}",
            flush=True,
        )
        with (
            SummaryWriter(
                str(directory / "events"),
                purge_step=start * pool.count * train_cfg["horizon"] + 1 if continuing else None,
            ) as writer,
            (directory / "metrics.jsonl").open("a") as log,
        ):
            timer = time.monotonic()
            batch_size = pool.count * train_cfg["horizon"]
            for iteration in range(start + 1, train_cfg["updates"] + 1):
                stats, outcomes, _ = train_step(pool, policy, optimizer, history, train_cfg, ppg)
                recent.extend(outcomes)
                episodes += len(outcomes)
                progress = [x["progress"] for x in recent] or [0]
                wins = sum(x["success"] for x in outcomes)
                stats.update(
                    steps=iteration * batch_size,
                    episodes=episodes,
                    wins=wins,
                    win_rate=sum(x["success"] for x in recent) / max(len(recent), 1),
                    mean_progress=float(np.mean(progress)),
                    max_progress=max(progress),
                    steps_per_second=(iteration - start) * batch_size / (time.monotonic() - timer),
                )
                for key, value in stats.items():
                    writer.add_scalar(key, value, stats["steps"])
                if stages:
                    stats["by_stage"] = summarize_by_stage(outcomes)
                print(
                    json.dumps(dict(iteration=iteration, **stats), allow_nan=False),
                    file=log,
                    flush=True,
                )
                print(
                    f"{iteration:4} | {stats['steps']:9,} steps | {episodes:6} episodes | "
                    f"progress {stats['mean_progress']:.0f}/{stats['max_progress']} | "
                    f"wins {wins} recent {stats['win_rate']:.0%} | H {stats['entropy']:.2f} | "
                    f"KL {stats['kl']:.4f} | {stats['steps_per_second']:.0f} steps/s",
                    flush=True,
                )
                if (
                    iteration % train_cfg["save_every"] == 0
                    or iteration == train_cfg["updates"]
                    or (directory / "STOP").exists()
                ):
                    save_training_state(
                        policy,
                        optimizer,
                        pool,
                        history,
                        config,
                        iteration,
                        directory,
                        recent,
                        episodes,
                        ppg,
                    )
                    if (directory / "STOP").exists():
                        return


def _run_sweep(config, preset_name, trials, cases, args):
    from .bc import append_csv_row, flatten_eval_scores

    env_cfg = config["env"]
    actions = layout_for(env_cfg)
    demos = (
        TrajectoryCorpus.from_archive(args.demos, args.device).build_windows(
            actions, config["model"]["context"]
        )
        if "replay" in args.modes
        else None
    )
    with VecEnv(env_cfg, config["train"]["envs"], stages=stage_schedule(config)) as pool:
        for algorithm, mode, optimizer, seed in trials:
            cfg = copy.deepcopy(config)
            cfg["train"].update(
                algorithm=algorithm,
                optimizer=optimizer,
                seed=seed,
                learning_rate=args.rate,
                replay_batch=128,
                replay_weight=args.weight if mode == "replay" else 0,
                updates=args.updates,
            )
            print(algorithm, mode, optimizer, seed, flush=True)
            model, metrics = run_online_loop(
                cfg, pool, args.device, demos if mode == "replay" else None
            )
            stats = evaluate_panel(model, env_cfg, cases, args.device)
            append_csv_row(
                args.output,
                dict(
                    **({"scratch": preset_name} if preset_name else {}),
                    **({"init": cfg["train"]["initialize_sha256"]} if args.init else {}),
                    algorithm=algorithm,
                    mode=mode,
                    optimizer=optimizer,
                    seed=seed,
                    lr=args.rate,
                    replay_weight=cfg["train"]["replay_weight"],
                    **metrics,
                    **flatten_eval_scores(stats),
                ),
            )
            if args.keep:
                args.keep.parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint(
                    dict(
                        model=model.state_dict(),
                        config=cfg,
                        shape=pool.shape,
                        actions=pool.actions,
                        iteration=args.updates,
                    ),
                    args.keep,
                )


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    parser.add_argument("--demos", type=Path, help="Optional demonstration archive for replay mode")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Optional initial policy checkpoint")
    parser.add_argument(
        "--scratch",
        nargs="+",
        choices=["cnn", "joint", "factor"],
        help="Start from random weights with the selected architecture preset",
    )
    parser.add_argument("--modes", nargs="+", choices=["online", "replay"], default=["online"])
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "ppg"], default=["ppo"])
    parser.add_argument("--optimizers", nargs="+", choices=["adam", "adamw"], default=["adam"])
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=[314159, 271828])
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--rate", type=float, default=7.5e-6)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep", type=Path, help="Export a single trial checkpoint")
    args = parser.parse_args()
    if args.updates < 1 or args.rate <= 0 or args.weight < 0:
        parser.error("Positive budget and learning rate required")
    if "replay" in args.modes and not args.demos:
        parser.error("Replay mode requires --demos")
    if args.init and args.scratch:
        parser.error("--init and --scratch are mutually exclusive")
    trials = list(product(args.algorithms, args.modes, args.optimizers, args.seeds))
    if args.keep and (args.keep.exists() or len(trials) != 1 or len(args.scratch or []) > 1):
        parser.error("Use a fresh export path with a single trial")
    torch.set_num_threads(2)
    source = load_config(args.config)
    if args.init:
        source["train"].update(
            initialize=str(args.init),
            initialize_sha256=hashlib.sha256(args.init.read_bytes()).hexdigest(),
        )
    cases = select_eval_cases(mario, "dev", args.cases) + mario.eval_openings("base")
    for preset in args.scratch or [None]:
        config = apply_preset(source, preset) if preset else source
        _run_sweep(config, preset, trials, cases, args)


if __name__ == "__main__":
    main()
