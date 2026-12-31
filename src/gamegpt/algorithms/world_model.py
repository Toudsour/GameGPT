"""Train and evaluate a frame-delta world-model head on transitions from a frozen policy."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..envs import mario
from ..envs.openings import sample_paired_openings
from ..envs.vec_env import VecEnv

if TYPE_CHECKING:
    from torch import Tensor


class TransitionBatch(NamedTuple):
    hidden: "Tensor"
    spatial: "Tensor"
    current: "Tensor"
    actions: "Tensor"
    future: "Tensor"

    def select(self, indices):
        return TransitionBatch(*(x[indices] for x in self))

    def delta(self):
        return (self.future.float() - self.current[:, None].float()) / 255


def collect_transitions(model, pool, cases, steps, *, noise=0.0, seed=0):
    """Collect uninterrupted frame-pair transitions across all stage lanes."""
    import torch

    rng = np.random.default_rng(seed)
    rows = []
    device = model.position.device
    lanes = pool.count
    if tuple(pool.shape) != model.input_size or pool.actions != model.actions:
        raise ValueError("Expected matching policy and environment interfaces")
    with torch.no_grad():
        for case in cases:
            starts = pool.call("begin", [case] * lanes)
            frames = np.stack([image for image, _ in starts])
            active = np.ones(lanes, dtype=bool)
            tokens = model.position.new_zeros(lanes, model.context, model.position.size(-1))
            previous = torch.full((lanes, 1), -1, device=device, dtype=torch.long)
            for _ in range(steps):
                current = torch.as_tensor(frames, device=device)
                latest, spatial = model.encode(current[:, None], previous, return_map=True)
                tokens = torch.cat((tokens[:, 1:], latest), dim=1)
                hidden = model.policy_features(tokens)
                moves = model.heads(hidden)[0].argmax(-1).cpu().numpy()
                if noise:
                    change = rng.random(lanes) < noise
                    moves[change] = rng.integers(model.actions, size=change.sum())
                actions = torch.as_tensor(moves, device=device)
                results = pool.call(
                    "frame_pair", [int(moves[i]) if active[i] else None for i in range(lanes)]
                )
                active = np.array([r is not None for r in results])
                if not active.any():
                    break
                idx = torch.as_tensor(np.flatnonzero(active), device=device)
                pairs = np.stack([r for r in results if r is not None])
                rows.append(
                    TransitionBatch(
                        hidden[idx],
                        spatial[idx],
                        current[idx],
                        actions[idx],
                        torch.as_tensor(pairs, device=device),
                    )
                )
                frames[active] = pairs[:, -1]
                previous = actions[:, None]
    if not rows:
        raise ValueError("No uninterrupted transitions")
    return TransitionBatch(*(torch.cat(column) for column in zip(*rows, strict=True)))


def weighted_frame_loss(prediction, change, alpha=5.0, *, mask=None):
    import torch.nn.functional as F

    error = F.smooth_l1_loss(prediction.float(), change, reduction="none", beta=0.05)
    weighted = (1 + alpha * change.abs()) * error
    if mask is None:
        return weighted.mean()
    per_step = weighted.flatten(1).mean(1)
    return (per_step * mask).sum() / mask.sum().clamp_min(1)


def fit_frame_head(head, data, epochs, batch_size, learning_rate):
    import torch

    head.train()
    device = data.actions.device
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate * 0.05
    )
    losses = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(data.actions), device=device).split(batch_size):
            sample = data.select(ids)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                prediction = head(*sample[:-1])
            loss = weighted_frame_loss(prediction, sample.delta())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
        schedule.step()
        losses.append(float(total / len(data.actions)))
        print(f"Epoch {epoch + 1} loss {losses[-1]:.6f}", flush=True)
    return losses


def evaluate_frame_head(head, data, batch_size, seed):
    """Compare reconstructed images and action/context ablation controls."""
    import torch

    head.eval()
    device = data.actions.device
    ids = torch.arange(len(data.actions), device=device)
    rng = torch.Generator(device=device).manual_seed(seed)
    permutation = torch.randperm(len(ids), device=device, generator=rng)
    names = ("copy", "forecast", "shuffled_action", "shuffled_hidden")
    totals = torch.zeros(len(names), len(head.offsets), 4, device=device, dtype=torch.float64)
    with torch.no_grad():
        for part in ids.split(batch_size):
            sample = data.select(part)
            current = sample.current[:, None].float() / 255
            future = sample.future.float() / 255
            changed = current != future
            estimates = (
                current,
                current + head(*sample[:-1]),
                current + head(*sample[:3], data.actions[permutation[part]]),
                current + head(data.hidden[permutation[part]], *sample[1:4]),
            )
            for sums, image in zip(totals, estimates, strict=True):
                err = (image.clamp(0, 1) - future).abs()
                for j, metric in enumerate((err, err.square(), err * changed, changed)):
                    sums[:, j] += metric.sum((0, 2, 3))
    pixels = data.current.numel()
    report = {}
    for name, values in zip(names, totals.tolist(), strict=True):
        report[name] = {}
        for offset, (absolute, squared, moving, count) in zip(head.offsets, values, strict=True):
            report[name][str(offset)] = dict(
                mae=absolute / pixels,
                mse=squared / pixels,
                changed_mae=moving / count if count else None,
                changed_fraction=count / pixels,
            )
    return report


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("checkpoints/mario-research.pt"))
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--dev-cases", type=int, default=4)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rate", type=float, default=0.002)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.steps) < 1 or args.rate <= 0 or not 0 <= args.noise <= 1:
        parser.error("Expected positive training settings and noise between 0 and 1")
    if args.output.exists():
        parser.error("Choose a new experiment directory")
    import torch

    from ..eval.policy import load_policy, save_checkpoint
    from ..eval.runner import select_eval_cases

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    train_cases = sample_paired_openings(args.seed, args.cases, base=True)
    dev_cases = select_eval_cases(mario, "dev", args.dev_cases)
    model, env_config, digest = load_policy(args.init, args.device)
    model.requires_grad_(False)
    model.add_frame_head((1, env_config["repeat"]))
    head = model.frame_head
    start = monotonic()
    with VecEnv(env_config, len(mario.STAGES), stages=mario.STAGES) as pool:
        data = collect_transitions(
            model, pool, train_cases, args.steps, noise=args.noise, seed=args.seed
        )
        print(f"Training transitions {len(data.actions)}", flush=True)
        valid = collect_transitions(model, pool, dev_cases, args.steps)
        print(f"Development transitions {len(valid.actions)}", flush=True)
    collected = monotonic()
    losses = fit_frame_head(head, data, args.epochs, args.batch, args.rate)
    scores = evaluate_frame_head(head, valid, args.batch, args.seed)
    settings = {k: v for k, v in vars(args).items() if k not in ("init", "output")}
    config = dict(
        parent=digest,
        stages=len(mario.STAGES),
        train_samples=len(data.actions),
        dev_samples=len(valid.actions),
        **settings,
    )
    result = dict(
        config=config,
        parameters=sum(p.numel() for p in head.parameters()),
        collection_seconds=collected - start,
        total_seconds=monotonic() - start,
        train_loss=losses,
        dev=scores,
    )
    policy = torch.load(args.init, weights_only=True, map_location="cpu")
    state = model.cpu().state_dict()
    if any(not torch.equal(v, state[k]) for k, v in policy["model"].items()):
        raise RuntimeError("Frozen policy parameters changed")
    policy["model"] = state
    policy["config"]["model"]["frame_offsets"] = list(head.offsets)
    policy["config"]["forecast"] = config
    args.output.mkdir(parents=True, exist_ok=False)
    save_checkpoint(policy, args.output / "policy.pt")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
