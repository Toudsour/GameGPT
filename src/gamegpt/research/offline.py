"""Matched teacher-data experiments. Only aggregate scores are written by default."""

import argparse
import copy
import csv
import os
from pathlib import Path
from time import monotonic

from ..cli import get_config
from ..envs import mario
from ..envs.controls import layout_for
from .data import Corpus
from .measure import measure

DESIGNS = {
    "cnn": {},
    "joint": {},
    "factor": {"factorized": True},
    **{f"h{n}": {"context": n} for n in (1, 4, 16, 32)},
    "medium": {"width": 384, "layers": 7, "heads": 6},
    "large": {"width": 640, "layers": 9, "heads": 10},
    "high": {"visual_grid": [7, 8]},
    "vit": {"encoder": "vit"},
    "vit-high": {"encoder": "vit"},
}


def design(config, name):
    cfg = copy.deepcopy(config)
    cfg["model"].update(DESIGNS[name])
    if name in ("factor", "joint"):
        cfg["env"]["controls"] = "full36"
    if name in ("high", "vit-high"):
        cfg["env"]["image_size"] = [112, 120]
    for key in ("initialize", "initialize_sha256", "expand_controls"):
        cfg["train"].pop(key, None)
    return cfg


def fit(
    model, windows, epochs, rate, seed, *, batch=512, chunk=16, base_only=False, value_weight=0.05
):
    import torch
    import torch.nn.functional as F

    device = windows.labels.device
    if batch % chunk or not epochs:
        raise ValueError("A chunk must divide the batch and epochs must be positive")
    positions, labels, returns = windows.chunks(chunk, base_only=base_only)
    rng = torch.Generator(device=device).manual_seed(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=rate, eps=1e-6, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=rate * 0.04)
    t = monotonic()
    model.train()
    for epoch in range(1, epochs + 1):
        stats = torch.zeros(3, device=device)
        order = torch.randperm(len(positions), device=device, generator=rng)
        for idx in order.split(batch // chunk):
            where = positions[idx]
            target = labels[idx].flatten()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = model.encode(windows.corpus.frames[where], windows.previous[where])
                # Each decision receives a full window, sharing only visual embeddings.
                tokens = z.unfold(1, model.context, 1).transpose(2, 3).flatten(0, 1)
                logits, values = model.decide(tokens)
            mask = target != -100
            denom = mask.sum().clamp_min(1)
            ce = F.cross_entropy(logits, target, reduction="sum")
            vf = F.smooth_l1_loss(values, returns[idx].flatten(), reduction="none")
            loss = (ce + value_weight * (vf * mask).sum()) / denom
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            stats += torch.stack((ce.detach(), (logits.argmax(1) == target).sum(), mask.sum()))
        schedule.step()
        if epoch in (1, epochs) or epoch % 10 == 0:
            ce, correct, n = stats.tolist()
            if not 0 <= ce < 1e9:
                raise FloatingPointError("Non-finite cross entropy")
            print(
                f"  epoch {epoch} CE {ce / n:.4f}, accuracy {correct / n:.3%}, {monotonic() - t:.1f}s",
                flush=True,
            )
    return dict(
        samples=int(n),
        epochs=epochs,
        train_accuracy=round(correct / n, 6),
        train_sec=round(monotonic() - t, 2),
    )


def append_result(path, row):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with path.open() as f:
            if next(csv.reader(f)) != list(row):
                raise ValueError("Use a separate file for different experiment types")
    with path.open("a", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if f.tell() == 0:
            out.writeheader()
        out.writerow(row)


def scores(stats):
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", nargs="+", choices=list(DESIGNS), required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seeds", nargs="+", type=int, default=[314159])
    p.add_argument("--cases", type=int, default=8)
    p.add_argument("--rate", type=float, default=0.00022)
    p.add_argument("--device", default="cuda")
    p.add_argument("--keep", type=Path, help="Optional single-model export")
    args = p.parse_args()
    if args.keep and (len(args.trials) * len(args.seeds) != 1 or args.keep.exists()):
        p.error("Use a new path and one design and seed for export")
    import torch

    from ..checkpoint import save_atomic
    from ..model import Agent
    from ..suite import _cases

    torch.set_num_threads(2)
    config = get_config(Path("configs/research.yaml"))
    cases = _cases(mario, "dev", args.cases) + mario.start_cases("base")
    dataset = None
    for name in args.trials:
        cfg = design(config, name)
        actions = layout_for(cfg["env"])
        size = tuple(cfg["env"].get("image_size", (56, 60)))
        if dataset is None or dataset.frames.shape[-2:] != size:
            dataset = Corpus.read(args.input, args.device, size=size)
        windows = dataset.windows(actions, cfg["model"]["context"])
        for seed in args.seeds:
            cfg["train"]["seed"] = seed
            torch.manual_seed(seed)
            torch.set_float32_matmul_precision("high")
            model = Agent(size, len(actions), **cfg["model"]).to(args.device)
            count = sum(x.numel() for x in model.parameters())
            print(name, seed, count, "parameters", flush=True)
            info = fit(model, windows, args.epochs, args.rate, seed)
            torch.set_float32_matmul_precision("highest")
            result = measure(model, cfg["env"], cases, args.device)
            append_result(
                args.output,
                dict(
                    name=name, seed=seed, parameters=count, lr=args.rate, **info, **scores(result)
                ),
            )
            if args.keep:
                save_atomic(
                    dict(
                        model=model.state_dict(),
                        shape=size,
                        actions=len(actions),
                        config=cfg,
                        iteration=args.epochs,
                        source="imitation",
                    ),
                    args.keep,
                )


if __name__ == "__main__":
    main()
