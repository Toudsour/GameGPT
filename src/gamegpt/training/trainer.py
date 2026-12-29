"""Run management, metrics and exact-boundary checkpoints."""

import hashlib
import io
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from ..checkpoint import save_atomic
from ..envs import adapter
from ..envs.controls import layout_for, remap, validate_interface
from ..envs.pool import Pool
from ..model import Agent, History
from . import ppo
from .explore import reconcile_metrics
from .phasic import Phasic, optimizer_for


def stage_schedule(config):
    """Keep stage assignment fixed so snapshots and action histories never cross levels."""
    train = config["train"]
    stages = train.get("stages")
    if stages is None:
        return None
    env = config["env"]
    available = adapter(env["name"]).STAGES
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


def expand_controller(weights, source, target):
    """Preserve common logits exactly. Added rows start below the mean logit."""
    index = remap(source, target)
    result = dict(weights)
    for name in ("control.weight", "policy.weight", "policy.bias"):
        old = weights[name]
        offset = int(name == "control.weight")
        avg = old[offset:].mean(dim=0)
        if name == "policy.bias":
            avg = avg - 2.0
        new = avg.expand(len(target) + offset, *old.shape[1:]).clone()
        new[:offset] = old[:offset]
        new[[i + offset for i in index]] = old[offset:]
        result[name] = new
    return result


def initialize_policy(policy, pool, config):
    train = config["train"]
    data = Path(train["initialize"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != train["initialize_sha256"]:
        raise ValueError("Initialization policy digest changed")
    init = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    src = init["config"]["env"]
    dst = config["env"]
    source, target = layout_for(src), layout_for(dst)
    expand = train.get("expand_controls", False) and not policy.factorized
    if (
        init["shape"] != pool.shape
        or init["actions"] != len(source)
        or pool.actions != len(target)
        or (source != target and not expand)
        or init["config"]["model"] != config["model"]
        or init["config"]["env"]["name"] != config["env"]["name"]
    ):
        raise ValueError("Incompatible initialization policy")
    weights = init["model"]
    if source != target:
        weights = expand_controller(weights, source, target)
    policy.load_state_dict(weights)
    if "initial_logit_scale" in train:
        scale = float(train["initial_logit_scale"])
        if not 0 < scale <= 1:
            raise ValueError("initial_logit_scale must be in (0, 1]")
        # Preserve greedy choices but reopen exploration after supervised fitting.
        with torch.no_grad():
            policy.policy.weight.mul_(scale)
            policy.policy.bias.mul_(scale)


def by_stage(outcomes):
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


def checkpoint(
    model, optimizer, pool, history, config, iteration, directory, recent, episodes, phase=None
):
    policy = dict(
        model=model.state_dict(),
        config=config,
        iteration=iteration,
        shape=pool.shape,
        actions=pool.actions,
    )
    save_atomic(policy, directory / f"policy-{iteration:06d}.pt")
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
    if phase is not None:
        full["phasic"] = phase.state_dict()
    save_atomic(full, directory / "latest.pt")


def build_learner(config, pool, device, *, resume=False):
    train = config["train"]
    validate_interface(config["env"], pool.actions, config["model"])
    algorithm = train.get("algorithm", "ppo")
    if algorithm not in ("ppo", "ppg"):
        raise ValueError(f"Unknown algorithm {algorithm!r}")
    policy = Agent(pool.shape, pool.actions, **config["model"]).to(device)
    if not resume and train.get("initialize"):
        initialize_policy(policy, pool, config)
    optimizer = optimizer_for(policy, train)
    history = History(pool.reset(train["seed"]), policy.context, device)
    phase = Phasic(policy, train) if algorithm == "ppg" else None
    return policy, optimizer, history, phase


def step(pool, policy, optimizer, history, train, phase, *, replay=None, actor=None):
    batch, outcomes = ppo.collect(
        pool,
        policy,
        history,
        train,
        history.frames.device,
        critic=phase.critic if phase else None,
        actor=actor,
    )
    if phase:
        stats = phase.update(policy, optimizer, batch, replay=replay)
    else:
        stats = ppo.update(policy, optimizer, batch, train, replay=replay)
    return stats, outcomes, batch[2]


def run(config, directory, device, resume=None):
    device = torch.device(device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    continuing = resume and Path(resume).resolve() == (directory / "latest.pt").resolve()
    if not continuing and (directory / "config.yaml").exists():
        raise FileExistsError("Run already exists. Use --resume or a new --run directory.")
    if (directory / "STOP").exists():
        raise RuntimeError(f"Move {directory / 'STOP'} before starting a new run or resuming.")
    train = config["train"]
    torch.manual_seed(train["seed"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    stages = stage_schedule(config)
    env = config["env"].copy()
    for option in ("fast_finish", "stop_on_fall"):
        if train.get(option):
            env[option] = True
    replay = None
    if train.get("replay_weight", 0):
        from .imitate import replay_loss

        replay = replay_loss(config, device)
    with Pool(env, train["envs"], stages=stages) as pool:
        policy, optimizer, history, phase = build_learner(config, pool, device, resume=resume)
        start = episodes = 0
        recent = deque(maxlen=100)
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            if "env_states" not in state:
                raise ValueError("Resume from latest.pt, which includes optimizer and game state.")
            prior = state["config"]
            prior["train"]["updates"] = train["updates"]
            if prior != config:
                raise ValueError("Resume configuration does not match the checkpoint.")
            policy.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if phase:
                phase.load_state_dict(state["phasic"])
            pool.call("restore", state["env_states"])
            history.frames = state["frames"].to(device)
            history.previous = state["previous"].to(device)
            torch.set_rng_state(state["rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            start, episodes = state["iteration"], state["episodes"]
            if start >= train["updates"]:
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
                purge_step=start * pool.count * train["horizon"] + 1 if continuing else None,
            ) as writer,
            (directory / "metrics.jsonl").open("a") as log,
        ):
            timer = time.monotonic()
            batch_size = pool.count * train["horizon"]
            for iteration in range(start + 1, train["updates"] + 1):
                stats, outcomes, _ = step(
                    pool, policy, optimizer, history, train, phase, replay=replay
                )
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
                    stats["by_stage"] = by_stage(outcomes)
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
                    iteration % train["save_every"] == 0
                    or iteration == train["updates"]
                    or (directory / "STOP").exists()
                ):
                    checkpoint(
                        policy,
                        optimizer,
                        pool,
                        history,
                        config,
                        iteration,
                        directory,
                        recent,
                        episodes,
                        phase,
                    )
                    if (directory / "STOP").exists():
                        return
