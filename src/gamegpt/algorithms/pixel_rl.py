"""Fixed-duration, pixel-only RL driven purely by intrinsic motivation."""

import json
from pathlib import Path
from time import monotonic

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from ..envs.controls import validate_interface
from ..envs.vec_env import VecEnv
from ..eval.policy import save_checkpoint
from ..models import Agent, History, reduce_gray
from . import ppo
from .intrinsic import RND, ForwardDynamics, VisualGoalBank, downsample_features, episodic_novelty
from .ppg import build_optimizer


def reconcile_metrics(path, start):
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


@torch.no_grad()
def collect_pixel_rollout(pool, model, device, seed, horizon):
    history = History(pool.reset(seed), model.context, device)
    frames, controls, actions, logps, values = ([] for _ in range(5))
    ongoing = torch.zeros(pool.count, dtype=torch.bool, device=device)
    for _ in range(horizon):
        frames.append(history.frames)
        controls.append(history.previous)
        logits, value = model(history.frames, history.previous)
        action = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        logps.append(logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1))
        values.append(value)
        actions.append(action)
        obs = pool.step_frames(action.cpu().tolist())
        history.advance(obs, action, ongoing)
    video = torch.stack([window[:, -1] for window in [*frames, history.frames]])
    batch = tuple(torch.cat(seq) for seq in (frames, controls, actions, logps))
    return batch, torch.stack(values), video


def history_windows(sequence, context, fill):
    """Return a view of independent sliding windows in time-major order."""
    prefix = sequence.new_full((context - 1, *sequence.shape[1:]), fill)
    return torch.cat((prefix, sequence)).unfold(0, context, 1).movedim(-1, 2).flatten(0, 1)


@torch.no_grad()
def collect_compact_rollout(pool, model, device, seed, horizon, reference_size):
    """Encode each observation once while keeping a fixed reference resolution for scoring."""
    frames, controls, actions, logps, values, video = ([] for _ in range(6))
    previous = torch.full((pool.count,), -1, device=device, dtype=torch.long)
    tokens = model.position.new_zeros(pool.count, model.context, model.position.size(-1))
    obs = torch.as_tensor(pool.reset(seed), device=device)
    for _ in range(horizon):
        video.append(reduce_gray(obs, reference_size))
        current = reduce_gray(obs, model.input_size)
        frames.append(current)
        controls.append(previous)
        encoded = model.encode(current[:, None], previous[:, None])
        tokens = torch.cat((tokens[:, 1:], encoded), dim=1)
        logits, value = model.decide(tokens)
        previous = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        actions.append(previous)
        values.append(value)
        logps.append(logits.log_softmax(-1).gather(1, previous[:, None]).squeeze(1))
        obs = torch.as_tensor(pool.step_frames(previous.cpu().tolist()), device=device)
    video.append(reduce_gray(obs, reference_size))
    batch = (
        history_windows(torch.stack(frames), model.context, 0),
        history_windows(torch.stack(controls), model.context, -2),
        torch.cat(actions),
        torch.cat(logps),
    )
    return batch, torch.stack(values), torch.stack(video)


def compute_intrinsic_targets(bonus, values, train_cfg, scale):
    rewards = scale * (bonus - bonus.mean())
    end = torch.zeros_like(values, dtype=torch.bool)
    end[-1] = True
    adv, returns = ppo.compute_gae(
        rewards,
        values,
        end,
        torch.zeros_like(values[0]),
        train_cfg["gamma"],
        train_cfg["gae_lambda"],
    )
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return adv.flatten(), returns.flatten()


def train_pixel_rl(config, directory, device, resume=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "config.yaml").exists() and not (
        resume and Path(resume).resolve() == (directory / "latest.pt").resolve()
    ):
        raise FileExistsError("Choose an unused run directory or resume its latest.pt")
    if (directory / "STOP").exists():
        raise RuntimeError("Move the STOP file before resuming.")
    train_cfg = config["train"]
    settings = config["intrinsic"]
    mode = settings["method"]
    if train_cfg.get("algorithm", "ppo") != "ppo":
        raise ValueError("Use the scored training configuration for phasic policy gradients")
    if mode not in ("rnd", "episodic", "dynamics", "controllability", "goals"):
        raise ValueError(f"Unknown intrinsic method {mode}")
    device = torch.device(device)
    torch.manual_seed(train_cfg["seed"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with VecEnv(config["env"], train_cfg["envs"], pixels_only=True) as pool:
        validate_interface(config["env"], pool.actions, config["model"])
        model = Agent(pool.shape, pool.actions, **config["model"])
        if sum(p.numel() for p in model.parameters()) > train_cfg.get(
            "parameter_limit", float("inf")
        ):
            raise ValueError("Policy exceeds parameter_limit")
        model = model.to(device)
        reference_size = tuple(settings.get("reference_size", pool.shape))
        if reference_size != pool.shape and not train_cfg.get("chunk_size"):
            raise ValueError("Separate sensor and reward views require compact rollouts")
        optimizer = build_optimizer(model, train_cfg)
        auxiliary = aux_opt = None
        if mode == "rnd":
            auxiliary = RND(reference_size).to(device)
            aux_opt = torch.optim.Adam(
                auxiliary.predictor.parameters(), lr=settings["predictor_lr"]
            )
        elif mode in ("dynamics", "controllability"):
            auxiliary = ForwardDynamics(reference_size, pool.actions).to(device)
            aux_opt = torch.optim.Adam(auxiliary.parameters(), lr=settings["predictor_lr"])
        elif mode == "goals":
            auxiliary = VisualGoalBank(reference_size).to(device)
        start = 0
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            prior = state["config"]
            prior["train"]["updates"] = train_cfg["updates"]
            if prior != config or state.get("source") != "pixels" or "optimizer" not in state:
                raise ValueError("Resume only from the matching screen-only training run.")
            start = state["iteration"]
            if start >= train_cfg["updates"]:
                raise ValueError("Total updates must exceed saved update")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if auxiliary is not None:
                auxiliary.load_state_dict(state["auxiliary"])
            if aux_opt is not None:
                aux_opt.load_state_dict(state["aux_opt"])
            torch.set_rng_state(state["rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
        (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        batch_size = train_cfg["horizon"] * pool.count
        if resume:
            reconcile_metrics(directory / "metrics.jsonl", start)
        print(
            f"{directory} | {mode} | {device} | {sum(p.numel() for p in model.parameters()):,} parameters | {pool.count} x {train_cfg['horizon']} frames",
            flush=True,
        )
        timer = monotonic()
        with (
            SummaryWriter(
                str(directory / "events"), purge_step=start * batch_size + 1 if resume else None
            ) as writer,
            (directory / "metrics.jsonl").open("a") as log,
        ):
            for iteration in range(start + 1, train_cfg["updates"] + 1):
                seed = train_cfg["seed"] + (iteration - 1) * pool.count
                if train_cfg.get("chunk_size"):
                    batch, values, video = collect_compact_rollout(
                        pool, model, device, seed, train_cfg["horizon"], reference_size
                    )
                else:
                    batch, values, video = collect_pixel_rollout(
                        pool, model, device, seed, train_cfg["horizon"]
                    )
                features = downsample_features(video)
                novelty = episodic_novelty(features)
                scores = novelty.sum(0)
                diagnostics = {}
                if mode == "rnd":
                    bonus, raw_error = auxiliary.score_and_update(features, aux_opt)
                    diagnostics["rnd_error"] = raw_error
                elif mode in ("dynamics", "controllability"):
                    bonus, diagnostics = auxiliary.score_and_update(
                        features,
                        batch[2],
                        novelty,
                        aux_opt,
                        use_controllability=mode == "controllability",
                    )
                elif mode == "goals":
                    bonus, diagnostics = auxiliary.score_and_store(features, novelty)
                else:
                    bonus = novelty
                adv, returns = compute_intrinsic_targets(
                    bonus, values, train_cfg, settings["scale"]
                )
                stats = ppo.ppo_update(model, optimizer, (*batch, adv, returns), train_cfg)
                stats.update(
                    iteration=iteration,
                    steps=batch_size * iteration,
                    mean_coverage=scores.mean().item(),
                    low_coverage=scores.quantile(0.2).item(),
                    high_coverage=scores.max().item(),
                    bonus=bonus.mean().item(),
                    steps_per_second=(iteration - start) * batch_size / (monotonic() - timer),
                )
                stats.update(diagnostics)
                for key, value in stats.items():
                    writer.add_scalar(key, value, stats["steps"])
                print(json.dumps(stats, allow_nan=False), file=log, flush=True)
                print(
                    f"{iteration:4d} | {stats['steps']:,} | coverage {stats['low_coverage']:.1f} / {stats['mean_coverage']:.1f} / {stats['high_coverage']:.1f} | H {stats['entropy']:.2f} | KL {stats['kl']:.4f} | {stats['steps_per_second']:.0f} steps/s",
                    flush=True,
                )
                stop = (directory / "STOP").exists()
                if (
                    stop
                    or iteration == train_cfg["updates"]
                    or iteration % train_cfg["save_every"] == 0
                ):
                    policy = dict(
                        config=config,
                        model=model.state_dict(),
                        iteration=iteration,
                        shape=pool.shape,
                        actions=pool.actions,
                        source="pixels",
                    )
                    save_checkpoint(policy, directory / f"policy-{iteration:06d}.pt")
                    state = dict(
                        **policy,
                        optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    )
                    if auxiliary is not None:
                        state["auxiliary"] = auxiliary.state_dict()
                    if aux_opt is not None:
                        state["aux_opt"] = aux_opt.state_dict()
                    save_checkpoint(state, directory / "latest.pt")
                    if stop:
                        break
