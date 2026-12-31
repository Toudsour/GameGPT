"""Counterfactual two-action world-model training and joint PPO optimization."""

import argparse
import copy
import os
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..data.dataset import TrajectoryCorpus, make_demo_replay
from ..data.demos import demo_digest
from ..envs import mario
from ..envs.controls import layout_for
from ..envs.openings import sample_paired_openings
from ..envs.vec_env import VecEnv
from .world_model import weighted_frame_loss

if TYPE_CHECKING:
    from torch import Tensor


class ActionPairBatch(NamedTuple):
    frames: "Tensor"
    previous: "Tensor"
    actions: "Tensor"  # [state, main / alternative]
    future: "Tensor"  # [state, main / alternative, offset, height, width]

    def select(self, ids):
        return ActionPairBatch(*(x[ids] for x in self))


def collect_action_pairs(model, pool, cases, steps, seed):
    """Sample a counterfactual action from the exact same simulator state without altering history."""
    import torch

    from ..models import History

    device = model.position.device
    lanes = pool.count
    if model.actions != pool.actions or model.input_size != tuple(pool.shape):
        raise ValueError("Mismatched policy and simulator interfaces")
    rng = np.random.default_rng(seed)
    rows = []
    with torch.no_grad():
        for case in cases:
            initial = pool.call("begin", [case] * lanes)
            obs = np.stack([image for image, _ in initial])
            history = History(obs, model.context, device)
            active = np.ones(lanes, dtype=bool)
            for _ in range(steps):
                logits, _ = model(history.frames, history.previous)
                actions = logits.argmax(-1)
                main_act = actions.cpu().numpy()
                alt_act = (main_act + rng.integers(1, model.actions, size=lanes)) % model.actions
                choices = np.stack((main_act, alt_act), axis=1)
                args = [
                    pair if live else None
                    for pair, live in zip(choices.tolist(), active, strict=True)
                ]
                results = pool.call("frame_branches", args)
                active = np.array([row is not None for row in results])
                if not active.any():
                    break
                valid = [
                    i for i, row in enumerate(results) if row is not None and row[1] is not None
                ]
                if valid:
                    idx = torch.tensor(valid, device=device)
                    targets = np.stack([results[i] for i in valid])
                    rows.append(
                        ActionPairBatch(
                            history.frames[idx],
                            history.previous[idx],
                            torch.as_tensor(choices[valid], device=device),
                            torch.as_tensor(targets, device=device),
                        )
                    )
                obs[active] = np.stack([row[0][-1] for row in results if row is not None])
                history.advance(obs, actions, torch.as_tensor(~active, device=device))
    if not rows:
        raise ValueError("No valid state pairs")
    return ActionPairBatch(*(torch.cat(column) for column in zip(*rows, strict=True)))


def paired_effect_loss(model, sample, static_weight=0.0):
    import torch.nn.functional as F

    prediction = model.predict_change(sample.frames, sample.previous, sample.actions).float()
    target = (sample.future.float() - sample.frames[:, -1, None, None].float()) / 255
    effect = target[:, 1] - target[:, 0]
    predicted_effect = prediction[:, 1] - prediction[:, 0]
    error = F.smooth_l1_loss(predicted_effect, effect, beta=0.05, reduction="none")
    changed = effect != 0
    focus = (error * changed).sum() / changed.sum().clamp_min(1)
    loss = weighted_frame_loss(prediction, target) + error.mean() + 0.1 * focus
    if static_weight:
        loss = loss + static_weight * (predicted_effect.abs() * ~changed).mean()
    return loss


def evaluate_action_pairs(model, data, batch_size):
    """Score counterfactual action-effect accuracy, counting ties as half-correct."""
    import torch

    model.eval()
    device = data.frames.device
    offsets = model.frame_head.offsets
    totals = torch.zeros(len(offsets), 8, dtype=torch.float64, device=device)
    with torch.no_grad():
        for ids in torch.arange(len(data.frames), device=device).split(batch_size):
            sample = data.select(ids)
            delta = model.predict_change(sample.frames, sample.previous, sample.actions)
            predicted = (sample.frames[:, -1, None, None].float() / 255 + delta).clamp(0, 1)
            truth = sample.future.float() / 255
            true_effect = truth[:, 1] - truth[:, 0]
            pred_effect = predicted[:, 1] - predicted[:, 0]
            dot = (true_effect * pred_effect).sum((-2, -1))
            mask = true_effect != 0
            distinct = mask.any((-2, -1))
            correct = ((dot > 0).float() + 0.5 * (dot == 0)) * distinct
            residual = (pred_effect - true_effect).abs()
            error = (predicted - truth).abs()
            totals[:, 0] += distinct.sum(0)
            totals[:, 1] += correct.sum(0)
            for j, value in enumerate(
                (mask, true_effect.abs(), residual, residual * mask, error[:, 0], error[:, 1]),
                start=2,
            ):
                totals[:, j] += value.sum((0, 2, 3))
    pixels = data.frames[:, -1].numel()
    report = {}
    for offset, row in zip(offsets, totals.tolist(), strict=True):
        distinct, correct, count, magnitude, residual, focused, main_err, alt_err = row
        report[str(offset)] = dict(
            distinct=int(distinct),
            assignment=correct / distinct if distinct else None,
            changed_fraction=count / pixels,
            effect_mae=residual / pixels,
            zero_effect_mae=magnitude / pixels,
            changed_effect_mae=focused / count if count else None,
            main_mae=main_err / pixels,
            alternative_mae=alt_err / pixels,
        )
    return report


def fit_paired_head(
    model, data, epochs, batch_size, learning_rate, static_weight=0.0, *, on_epoch=None
):
    import torch

    model.requires_grad_(False)
    head = model.frame_head.requires_grad_(True).train()
    device = data.frames.device
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate * 0.05
    )
    curve = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(data.frames), device=device).split(batch_size):
            loss = paired_effect_loss(model, data.select(ids), static_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
        schedule.step()
        curve.append(float(total / len(data.frames)))
        print(f"Paired epoch {epoch + 1} loss {curve[-1]:.6f}", flush=True)
        if on_epoch is not None:
            on_epoch(epoch + 1, curve[-1])
            head.train()
    return curve


def make_pair_replay(data, batch_size, seed, static_weight=0.0):
    """Sample counterfactual pairs with an independent RNG stream."""
    import torch

    device = data.frames.device
    rng = torch.Generator(device=device).manual_seed(seed)

    def aux_loss(model):
        ids = torch.randint(len(data.frames), (batch_size,), device=device, generator=rng)
        return paired_effect_loss(model, data.select(ids), static_weight)

    return aux_loss


def combine_replay_objectives(windows, seed, forecast_loss_fn, weight):
    """Combine demonstration action replay with an optional world-model auxiliary loss."""
    imitate = make_demo_replay(windows, 128, seed + 1001)

    def combined(model):
        ce = imitate(model)
        if forecast_loss_fn is None:
            return ce
        return ce + weight * forecast_loss_fn(model)

    return combined


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True, help="Policy with a trained frame head")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--dev-cases", type=int, default=4)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument(
        "--epochs", type=int, default=8, help="Use 0 to run PPO from an existing head"
    )
    parser.add_argument(
        "--check-every", type=int, default=0, help="Evaluate and save heads every N epochs"
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--head-rate", type=float, default=0.0004)
    parser.add_argument(
        "--static-weight",
        type=float,
        default=0.0,
        help="L1 penalty where both actions produced identical pixels",
    )
    parser.add_argument(
        "--updates", type=int, default=8, help="PPO updates per arm, 0 for head only"
    )
    parser.add_argument(
        "--joint-only",
        action="store_true",
        help="Skip the PPO control arm without world-model loss",
    )
    parser.add_argument("--rate", type=float, default=0.000001)
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument(
        "--action-demos",
        type=Path,
        help="Replay verified action labels in both PPO arms (128 per minibatch)",
    )
    args = parser.parse_args()
    if (
        min(args.batch, args.steps, args.head_rate, args.rate, args.weight) <= 0
        or min(args.epochs, args.updates, args.static_weight, args.check_every) < 0
        or not (args.epochs or args.updates)
    ):
        parser.error("Choose a positive head or PPO budget, with nonnegative weights and budgets")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    if (args.joint_only or args.action_demos) and not args.updates:
        parser.error("Joint training and action replay require PPO updates")
    import torch

    from ..eval.policy import load_policy, save_checkpoint
    from ..eval.runner import save_json_atomic, select_eval_cases
    from . import rl_trainer

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model, env_config, digest = load_policy(args.init, args.device)
    if model.frame_head is None or model.frame_head.offsets != (1, env_config["repeat"]):
        parser.error("Expected a forecast policy with first-frame and action-repeat targets")
    policy = torch.load(args.init, map_location="cpu", weights_only=True)
    train_cases = sample_paired_openings(args.seed, args.cases, base=True)
    dev_cases = select_eval_cases(mario, "dev", args.dev_cases)
    args.output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    settings = {k: v for k, v in vars(args).items() if k not in ("init", "output", "action_demos")}
    demo_windows = None
    if args.action_demos:
        corpus = TrajectoryCorpus.from_archive(
            args.action_demos, args.device, size=model.input_size, context=model.context
        )
        demo_windows = corpus.build_windows(layout_for(env_config), model.context)
        settings.update(
            action_demos=demo_digest(args.action_demos),
            action_samples=len(demo_windows.valid),
            action_batch=128,
            action_weight=1.0,
        )
    with VecEnv(env_config, len(mario.STAGES), stages=mario.STAGES) as pool:
        data = collect_action_pairs(model, pool, train_cases, args.steps, args.seed)
        valid = collect_action_pairs(model, pool, dev_cases, args.steps, args.seed + 1)
        settings.update(parent=digest, train_pairs=len(data.frames), dev_pairs=len(valid.frames))
        print(settings, flush=True)
        result = dict(config=settings, collection_seconds=monotonic() - start)
        result["baseline"] = evaluate_action_pairs(model, valid, args.batch)
        print("Baseline", result["baseline"], flush=True)

        def export(name, net, *, head_epochs=args.epochs, **stats):
            config = dict(
                policy["config"], branches=dict(settings, arm=name, head_epochs=head_epochs)
            )
            path = args.output / f"{name}.pt"
            save_checkpoint(dict(policy, config=config, model=net.state_dict()), path)
            result[name] = dict(
                dev=evaluate_action_pairs(net, valid, args.batch),
                sha256=sha256(path.read_bytes()).hexdigest(),
                **stats,
            )
            result["elapsed_seconds"] = monotonic() - start
            save_json_atomic(args.output / "metrics.json", result)
            print(name, result[name], flush=True)

        def check_head(epoch, loss):
            if args.check_every and epoch < args.epochs and epoch % args.check_every == 0:
                export(f"head-{epoch:03d}", model, head_epochs=epoch, train_loss=loss)

        initial, initial_digest = args.init, digest
        if args.epochs:
            result["loss"] = fit_paired_head(
                model,
                data,
                args.epochs,
                args.batch,
                args.head_rate,
                args.static_weight,
                on_epoch=check_head,
            )
            state = model.state_dict()
            if any(
                not torch.equal(v, state[k].cpu())
                for k, v in policy["model"].items()
                if not k.startswith("frame_head.")
            ):
                raise RuntimeError("Frozen parameters changed during head training")
            export("paired", model)
            initial, initial_digest = args.output / "paired.pt", result["paired"]["sha256"]
        if not args.updates:
            return
        for name, weight in (("control", 0.0), ("joint", args.weight)):
            if args.joint_only and name == "control":
                continue
            cfg = copy.deepcopy(policy["config"])
            cfg["train"].update(
                initialize=str(initial),
                initialize_sha256=initial_digest,
                seed=args.seed,
                envs=pool.count,
                updates=args.updates,
                learning_rate=args.rate,
                replay_weight=weight,
            )
            aux = (
                make_pair_replay(data, args.batch, args.seed + 2, args.static_weight)
                if weight
                else None
            )
            if demo_windows is not None:
                cfg["train"]["replay_weight"] = 1.0
                aux = combine_replay_objectives(demo_windows, args.seed, aux, weight)
            net, stats = rl_trainer.run_online_loop(cfg, pool, args.device, aux_loss_fn=aux)
            export(name, net, ppo=stats)


if __name__ == "__main__":
    main()
