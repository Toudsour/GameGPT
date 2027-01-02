"""Offline behavior cloning and architecture/world-model comparison experiments."""

import argparse
import csv
import os
from pathlib import Path
from time import monotonic

from ..config import MODEL_PRESETS, apply_preset, load_config
from ..data.dataset import TrajectoryCorpus
from ..data.demos import demo_digest
from ..envs import mario
from ..envs.controls import layout_for
from ..eval.evaluator import evaluate_panel
from ..models.world_model import weighted_frame_loss


def chunked_bc_forward(model, images, previous, actions=None):
    """Run causal policy windows and optional frame prediction over a contiguous chunk."""
    if actions is None:
        encoded = model.encode(images, previous)
    else:
        encoded, maps = model.encode(
            images.flatten(0, 1)[:, None], previous.reshape(-1, 1), return_map=True
        )
        encoded = encoded.reshape(*previous.shape, -1)
    tokens = encoded.unfold(1, model.context, 1).transpose(2, 3).flatten(0, 1)
    if actions is None:
        return *model.decide(tokens), None
    hidden = model.policy_features(tokens)
    logits, values = model.heads(hidden)
    spatial = maps.unflatten(0, previous.shape)[:, model.context - 1 :].flatten(0, 1)
    current = images[:, model.context - 1 :].flatten(0, 1)
    prediction = model.frame_head(hidden, spatial, current, actions.clamp_min(0))
    return logits, values, prediction


def train_bc(
    model,
    windows,
    epochs,
    learning_rate,
    seed,
    *,
    batch_size=512,
    chunk_size=16,
    base_only=False,
    value_weight=0.05,
    frame_weight=0.0,
):
    import torch
    import torch.nn.functional as F

    device = windows.labels.device
    if batch_size % chunk_size or not epochs:
        raise ValueError("A chunk must divide the batch and epochs must be positive")
    positions, labels, returns, ids = windows.chunks(chunk_size, base_only=base_only, with_ids=True)
    targets = windows.corpus.targets
    if frame_weight and (
        targets is None or model.frame_head is None or targets.offsets != model.frame_head.offsets
    ):
        raise ValueError("Frame supervision requires matching captured targets and frame head")
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, eps=1e-6, fused=device.type == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=learning_rate * 0.04
    )
    start_time = monotonic()
    model.train()
    for epoch in range(1, epochs + 1):
        stats = torch.zeros(3, device=device)
        order = torch.randperm(len(positions), device=device, generator=rng)
        for idx in order.split(batch_size // chunk_size):
            where = positions[idx]
            target = labels[idx].flatten()
            images = windows.corpus.frames[where]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, values, prediction = chunked_bc_forward(
                    model, images, windows.previous[where], target if frame_weight else None
                )
            mask = target != -100
            denom = mask.sum().clamp_min(1)
            ce = F.cross_entropy(logits, target, reduction="sum")
            vf = F.smooth_l1_loss(values, returns[idx].flatten(), reduction="none")
            loss = (ce + value_weight * (vf * mask).sum()) / denom
            if frame_weight:
                selected = ids[idx].flatten()
                current = images[:, model.context - 1 :].flatten(0, 1)
                change = (targets.images[selected].float() - current[:, None].float()) / 255
                loss = loss + frame_weight * weighted_frame_loss(
                    prediction, change, mask=mask & targets.valid[selected]
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            stats += torch.stack((ce.detach(), (logits.argmax(1) == target).sum(), mask.sum()))
        schedule.step()
        if epoch in (1, epochs) or epoch % 10 == 0:
            ce_val, correct, total = stats.tolist()
            if not 0 <= ce_val < 1e9:
                raise FloatingPointError("Non-finite cross entropy")
            print(
                f"  epoch {epoch} CE {ce_val / total:.4f}, accuracy {correct / total:.3%}, {monotonic() - start_time:.1f}s",
                flush=True,
            )
    return dict(
        samples=int(total),
        epochs=epochs,
        train_accuracy=round(correct / total, 6),
        train_sec=round(monotonic() - start_time, 2),
    )


def append_csv_row(path, row):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with path.open() as f:
            if next(csv.reader(f)) != list(row):
                raise ValueError("Use a separate file for different experiment types")
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def flatten_eval_scores(stats):
    levels = stats["suite"]
    continuous = stats["campaign"]
    return dict(
        base=levels["base"],
        wins=levels["wins"],
        attempts=levels["attempts"],
        coverage=levels["coverage"],
        weak8=round(levels["weak8"], 5),
        campaign_base=continuous["base"],
        campaign_mean=continuous["depth"],
        campaign_wins=continuous["wins"],
        campaign_cases=continuous["cases"],
    )


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/teacher.json.gz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", nargs="+", choices=list(MODEL_PRESETS), required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seeds", nargs="+", type=int, default=[314159])
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--rate", type=float, default=0.00022)
    parser.add_argument(
        "--frame-weight", type=float, default=0.1, help="Only used in the forecast trial"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep", type=Path, help="Optional single-model export")
    parser.add_argument("--keep-dir", type=Path, help="New directory for all trial checkpoints")
    args = parser.parse_args()
    if args.keep and (len(args.trials) * len(args.seeds) != 1 or args.keep.exists()):
        parser.error("Use a new path and one design and seed for export")
    capture = "forecast" in args.trials
    if capture and args.frame_weight <= 0:
        parser.error("Choose a positive frame loss weight for the forecast trial")
    if args.keep_dir:
        if args.keep or args.keep_dir.exists():
            parser.error("Choose a new checkpoint directory without --keep")
        args.keep_dir.mkdir(parents=True)
    import torch

    from ..eval.evaluator import select_eval_cases
    from ..eval.policy import save_checkpoint
    from ..models import build_model

    torch.set_num_threads(2)
    config = load_config(Path("configs/ppo.yaml"))
    cases = select_eval_cases(mario, "dev", args.cases) + mario.eval_openings("base")
    dataset = None
    digest = demo_digest(args.input)
    for name in args.trials:
        cfg = apply_preset(config, name)
        actions = layout_for(cfg["env"])
        size = tuple(cfg["env"].get("image_size", (56, 60)))
        if dataset is None or dataset.frames.shape[-2:] != size:
            dataset = TrajectoryCorpus.from_archive(
                args.input, args.device, size=size, capture_frames=capture
            )
        windows = dataset.build_windows(actions, cfg["model"]["context"])
        weight = args.frame_weight if name == "forecast" else 0.0
        if weight:
            print(
                "Valid frame targets",
                int((dataset.targets.valid & (windows.labels != -100)).sum()),
                flush=True,
            )
        for seed in args.seeds:
            cfg["train"]["seed"] = seed
            torch.manual_seed(seed)
            torch.set_float32_matmul_precision("high")
            model = build_model(size, len(actions), cfg["model"]).to(args.device)
            count = sum(x.numel() for x in model.parameters())
            print(name, seed, count, "parameters", flush=True)
            info = train_bc(model, windows, args.epochs, args.rate, seed, frame_weight=weight)
            torch.set_float32_matmul_precision("highest")
            result = evaluate_panel(model, cfg["env"], cases, args.device)
            append_csv_row(
                args.output,
                dict(
                    name=name,
                    seed=seed,
                    parameters=count,
                    lr=args.rate,
                    **info,
                    **flatten_eval_scores(result),
                ),
            )
            destination = args.keep_dir / f"{name}-{seed}.pt" if args.keep_dir else args.keep
            if destination:
                cfg["offline"] = dict(demos=digest, frame_weight=weight, lr=args.rate, **info)
                save_checkpoint(
                    dict(
                        model=model.state_dict(),
                        shape=size,
                        actions=len(actions),
                        config=cfg,
                        iteration=args.epochs,
                        source="imitation",
                    ),
                    destination,
                )


if __name__ == "__main__":
    main()
