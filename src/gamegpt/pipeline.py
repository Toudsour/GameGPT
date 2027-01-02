"""Single standard training & periodic dev-evaluation pipeline."""

import hashlib
import io
import json
import subprocess
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from .algorithms import build_algorithm, build_aux_loss, ppo
from .config import normalize_config
from .envs import get_backend
from .envs.controls import layout_for, validate_interface
from .envs.vec_env import VecEnv
from .eval.evaluator import evaluate_panel, select_eval_cases
from .eval.policy import save_checkpoint
from .models import History, build_model
from .rewards import build_reward


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def reconcile_metrics(path: Path, start: int):
    """Keep only complete logged updates through the last atomic checkpoint."""
    if not path.exists():
        return
    lines = path.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if not line.endswith("\n") or json.loads(line)["iteration"] > start:
            with (path.parent / "interrupted.jsonl").open("a") as archive:
                archive.writelines(lines[i:])
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(lines[:i]))
            tmp.replace(path)
            break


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


class ExperimentRunner:
    """Unique training loop for all rewards, models, algorithms and auxiliary losses."""

    def __init__(self, config, directory, device, *, resume=None, aux_loss_fn=None, pool=None):
        self.config = normalize_config(config)
        self.directory = Path(directory) if directory is not None else None
        self.device = torch.device(device)
        self.resume = Path(resume) if resume is not None else None
        self.custom_aux_loss_fn = aux_loss_fn
        self.shared_pool = pool

    def _is_pixels_only(self):
        reward_cfg = self.config["reward"]
        return reward_cfg.get("type", "extrinsic") not in (
            "extrinsic",
            "mixed",
        ) and reward_cfg.get("pixels_only", True)

    def _step(self, pool, model, history, reward_source, algorithm, iteration, batch_cfg, aux_fn):
        train_cfg, algo_cfg = self.config["train"], self.config["algorithm"]
        rollout = ppo.collect_rollout(
            pool,
            model,
            self.device,
            train_cfg["horizon"],
            history=history,
            seed=train_cfg["seed"] + (iteration - 1) * pool.count,
            pixels_only=reward_source.pixels_only,
            cache_embeddings=train_cfg.get("cache_embeddings", False),
            video_size=reward_source.reference_size if reward_source.needs_video else None,
            compact=bool(algo_cfg.get("chunk_size")),
        )
        rewards, reward_stats = reward_source.compute(rollout)
        batch = ppo.build_gae_batch(rollout, rewards, batch_cfg, critic=algorithm.critic)
        wm_targets = (
            (rollout.next_frames, (~rollout.dones).flatten())
            if algo_cfg.get("world_model_weight", 0.0) > 0
            else None
        )
        stats = algorithm.update(model, batch, aux_loss_fn=aux_fn, world_model_targets=wm_targets)
        stats.update(reward_stats)
        return stats, rollout

    def _save_checkpoints(
        self, model, algorithm, reward_source, pool, history, iteration, recent, episodes, best_dev
    ):
        policy = dict(
            model=model.state_dict(),
            config=self.config,
            iteration=iteration,
            shape=pool.shape,
            actions=pool.actions,
        )
        if reward_source.pixels_only:
            policy["source"] = "pixels"
        save_checkpoint(policy, self.directory / f"policy-{iteration:06d}.pt")
        state = dict(
            **policy,
            algorithm=algorithm.state_dict(),
            reward=reward_source.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
            best_dev=best_dev,
        )
        if not reward_source.pixels_only:
            state.update(
                env_states=pool.call("snapshot", [None] * pool.count),
                frames=history.frames,
                previous=history.previous,
                recent=list(recent),
                episodes=episodes,
            )
        save_checkpoint(state, self.directory / "latest.pt")

    def _setup(self, pool):
        cfg = self.config
        train_cfg, algo_cfg = cfg["train"], cfg["algorithm"]
        validate_interface(cfg["env"], pool.actions, cfg["model"])
        reward_source = build_reward(cfg["reward"], pool.shape, pool.actions, self.device)
        if (
            reward_source.reference_size is not None
            and reward_source.reference_size != pool.shape
            and reward_source.pixels_only
            and not algo_cfg.get("chunk_size")
        ):
            raise ValueError("Separate sensor and reward views require compact rollouts")
        model = build_model(pool.shape, pool.actions, cfg["model"])
        if sum(p.numel() for p in model.parameters()) > train_cfg.get(
            "parameter_limit", float("inf")
        ):
            raise ValueError("Policy exceeds parameter_limit")
        model = model.to(self.device)
        if self.resume is None and train_cfg.get("initialize"):
            initialize_policy(model, pool, cfg)
        algorithm = build_algorithm(model, algo_cfg, envs=pool.count, horizon=train_cfg["horizon"])
        aux_fn = (
            self.custom_aux_loss_fn
            if self.custom_aux_loss_fn is not None
            else build_aux_loss(cfg, self.device)
        )
        history = (
            None
            if reward_source.pixels_only
            else History(pool.reset(train_cfg["seed"]), model.context, self.device)
        )
        return model, reward_source, algorithm, aux_fn, history

    def run(self):
        cfg = self.config
        train_cfg, algo_cfg, eval_cfg = cfg["train"], cfg["algorithm"], cfg.get("eval", {})
        persist = self.directory is not None
        continuing = False
        if persist:
            self.directory.mkdir(parents=True, exist_ok=True)
            continuing = (
                self.resume is not None
                and self.resume.resolve() == (self.directory / "latest.pt").resolve()
            )
            if not continuing and (self.directory / "config.yaml").exists():
                raise FileExistsError("Run already exists. Use --resume or a new --run directory.")
            if (self.directory / "STOP").exists():
                raise RuntimeError(f"Move {self.directory / 'STOP'} before starting or resuming.")
        torch.manual_seed(train_cfg["seed"])
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        pixels_only = self._is_pixels_only()
        stages = None if pixels_only else stage_schedule(cfg)
        pool_ctx = (
            nullcontext(self.shared_pool)
            if self.shared_pool is not None
            else VecEnv(cfg["env"], train_cfg["envs"], pixels_only=pixels_only, stages=stages)
        )
        with pool_ctx as pool:
            model, reward_source, algorithm, aux_fn, history = self._setup(pool)
            if reward_source.pixels_only != pixels_only:
                raise ValueError("Reward pixels_only setting does not match environment pool")
            start = episodes = total_wins = total_updates = 0
            recent = deque(maxlen=100)
            entropies = []
            best_dev = None
            if self.resume is not None:
                state = torch.load(self.resume, map_location="cpu", weights_only=True)
                prior = normalize_config(state["config"])
                prior["train"]["updates"] = train_cfg["updates"]
                if prior != cfg or "algorithm" not in state:
                    raise ValueError("Resume configuration does not match the checkpoint.")
                if not pixels_only and "env_states" not in state:
                    raise ValueError("Resume from latest.pt, which includes game state.")
                if pixels_only and state.get("source") != "pixels":
                    raise ValueError("Resume only from a matching pixel-only checkpoint.")
                start = state["iteration"]
                if start >= train_cfg["updates"]:
                    raise ValueError(f"Choose --updates greater than the saved update {start}.")
                model.load_state_dict(state["model"])
                algorithm.load_state_dict(state["algorithm"])
                reward_source.load_state_dict(state.get("reward", {}))
                if not pixels_only:
                    pool.call("restore", state["env_states"])
                    history.frames = state["frames"].to(self.device)
                    history.previous = state["previous"].to(self.device)
                    episodes = state["episodes"]
                    recent.extend(state["recent"])
                best_dev = state.get("best_dev")
                torch.set_rng_state(state["rng"])
                if self.device.type == "cuda" and state["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"])
                if continuing:
                    reconcile_metrics(self.directory / "metrics.jsonl", start)

            batch_size = pool.count * train_cfg["horizon"]
            batch_cfg = {**algo_cfg, "envs": pool.count, "horizon": train_cfg["horizon"]}
            eval_every = int(eval_cfg.get("every", 0)) if persist else 0
            backend = get_backend(cfg["env"]["name"])
            dev_cases = (
                select_eval_cases(backend, "dev", eval_cfg.get("cases", 8))
                + backend.eval_openings("base")
                if eval_every > 0
                else None
            )
            eval_env_cfg = {**getattr(backend, "DEFAULT_LIMITS", {}), **cfg["env"]}
            param_count = sum(p.numel() for p in model.parameters())
            if persist:
                (self.directory / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                (self.directory / "meta.json").write_text(
                    json.dumps(
                        dict(
                            git_commit=git_commit(),
                            device=str(self.device),
                            parameters=param_count,
                            algorithm=algo_cfg["name"],
                            reward=cfg["reward"]["type"],
                            pixels_only=pixels_only,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
            print(
                f"{self.directory or 'in-memory'} | {algo_cfg['name']} | {cfg['reward']['type']} | "
                f"{self.device} | {param_count:,} params | {pool.count}x{train_cfg['horizon']} | start={start}",
                flush=True,
            )
            timer = time.monotonic()
            writer_ctx = (
                SummaryWriter(
                    str(self.directory / "events"),
                    purge_step=start * batch_size + 1 if continuing else None,
                )
                if persist
                else nullcontext()
            )
            log_ctx = (self.directory / "metrics.jsonl").open("a") if persist else nullcontext()
            with writer_ctx as writer, log_ctx as log:
                for iteration in range(start + 1, train_cfg["updates"] + 1):
                    stats, rollout = self._step(
                        pool, model, history, reward_source, algorithm, iteration, batch_cfg, aux_fn
                    )
                    total_updates += stats["updates_used"]
                    entropies.append(stats["entropy"])
                    stats["steps"] = iteration * batch_size
                    stats["steps_per_second"] = (
                        (iteration - start) * batch_size / (time.monotonic() - timer)
                    )
                    if not pixels_only:
                        recent.extend(rollout.outcomes)
                        episodes += len(rollout.outcomes)
                        wins = sum(x["success"] for x in rollout.outcomes)
                        total_wins += wins
                        progress = [x["progress"] for x in recent] or [0]
                        stats.update(
                            episodes=episodes,
                            wins=wins,
                            win_rate=sum(x["success"] for x in recent) / max(len(recent), 1),
                            mean_progress=float(np.mean(progress)),
                            max_progress=max(progress),
                        )
                    if persist:
                        for key, value in stats.items():
                            if isinstance(value, (int, float)):
                                writer.add_scalar(key, value, stats["steps"])
                        if stages:
                            stats["by_stage"] = summarize_by_stage(rollout.outcomes)
                        print(
                            json.dumps(dict(iteration=iteration, **stats), allow_nan=False),
                            file=log,
                            flush=True,
                        )
                    if pixels_only:
                        print(
                            f"{iteration:4d} | {stats['steps']:,} | coverage {stats['low_coverage']:.1f}/"
                            f"{stats['mean_coverage']:.1f}/{stats['high_coverage']:.1f} | "
                            f"H {stats['entropy']:.2f} | KL {stats['kl']:.4f} | {stats['steps_per_second']:.0f}/s",
                            flush=True,
                        )
                    elif persist or iteration in (1, train_cfg["updates"]) or iteration % 32 == 0:
                        print(
                            f"{iteration:4} | {stats['steps']:9,} steps | {episodes:6} ep | "
                            f"prog {stats['mean_progress']:.0f}/{stats['max_progress']} | "
                            f"wins {stats['wins']} ({stats['win_rate']:.0%}) | "
                            f"H {stats['entropy']:.2f} | KL {stats['kl']:.4f} | {stats['steps_per_second']:.0f}/s",
                            flush=True,
                        )
                    if eval_every > 0 and (
                        iteration % eval_every == 0 or iteration == train_cfg["updates"]
                    ):
                        model.eval()
                        dev = evaluate_panel(
                            model, eval_env_cfg, dev_cases, str(self.device), graph=False
                        )
                        model.train()
                        suite, camp = dev["suite"], dev["campaign"]
                        for k, v in (
                            ("eval/suite_win_rate", suite["wins"] / max(suite["attempts"], 1)),
                            ("eval/suite_coverage", suite["coverage"]),
                            ("eval/campaign_win_rate", camp["wins"] / max(camp["cases"], 1)),
                            ("eval/campaign_depth", camp["depth"]),
                        ):
                            writer.add_scalar(k, v, stats["steps"])
                        with (self.directory / "eval_dev.jsonl").open("a") as eval_log:
                            print(
                                json.dumps(dict(iteration=iteration, steps=stats["steps"], **dev)),
                                file=eval_log,
                                flush=True,
                            )
                        key = [camp["wins"], camp["depth"], suite["wins"]]
                        if best_dev is None or key > best_dev:
                            best_dev = key
                            best = dict(
                                model=model.state_dict(),
                                config=cfg,
                                iteration=iteration,
                                shape=pool.shape,
                                actions=pool.actions,
                                dev_score=dev,
                            )
                            if pixels_only:
                                best["source"] = "pixels"
                            save_checkpoint(best, self.directory / "best_dev.pt")
                    if persist:
                        stop = (self.directory / "STOP").exists()
                        if (
                            stop
                            or iteration == train_cfg["updates"]
                            or iteration % train_cfg["save_every"] == 0
                        ):
                            self._save_checkpoints(
                                model,
                                algorithm,
                                reward_source,
                                pool,
                                history,
                                iteration,
                                recent,
                                episodes,
                                best_dev,
                            )
                            if stop:
                                break
            if not persist:
                algorithm.finish(model)
            torch.set_float32_matmul_precision("highest")
            summary = dict(
                steps=(train_cfg["updates"] - start) * batch_size,
                train_sec=round(time.monotonic() - timer, 2),
                updates=total_updates,
                online_wins=total_wins,
                episodes=episodes,
                entropy=round(mean(entropies), 5) if entropies else 0.0,
            )
            return model, summary


def run_experiment(config, directory, device, resume=None, *, aux_loss_fn=None, pool=None):
    """Run any declarative RL experiment through the single unified ExperimentRunner."""
    return ExperimentRunner(
        config, directory, device, resume=resume, aux_loss_fn=aux_loss_fn, pool=pool
    ).run()
