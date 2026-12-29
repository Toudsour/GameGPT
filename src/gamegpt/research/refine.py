"""Fit a single image policy to verified trajectories and rehearse weak decisions."""

import argparse
import os
from collections import defaultdict, deque
from hashlib import blake2b
from pathlib import Path
from time import monotonic

import numpy as np

from ..envs.controls import layout_for
from .data import Corpus
from .demos import demo_digest, mark_departures, read_demos
from .offline import fit


def training_mix(teacher, extras, copies, keep_other, fill_missing=False, both_phases=False):
    rows, spec = read_demos(teacher)
    selected = [r for r in rows if r.start["frames"] == 0]
    phases = defaultdict(set)
    for row in rows:
        if row.start["frames"]:
            phases[row.stage, row.start["profile"]].add(row.start["frames"] % 2)
    supported = {key for key, seen in phases.items() if len(seen) > int(both_phases)}
    openings = set()
    original = len(selected)
    for path in extras:
        added, metadata = read_demos(path)
        if metadata["env"] != spec["env"] or metadata["teacher"] != spec["teacher"]:
            raise ValueError("Different teacher or environment in demonstration file")
        families = defaultdict(list)
        for row in added:
            if row.skip >= 0:
                raise ValueError("Use the online recovery sampler for perturbed demonstrations")
            if (
                fill_missing
                and row.stage != "campaign"
                and (row.stage, row.start["profile"]) in supported
            ):
                continue
            start = (
                row.stage,
                row.start["frames"],
                row.start["buttons"],
                row.start["hold"],
                row.start["release"],
            )
            if start in openings:
                continue
            openings.add(start)
            families[(row.stage, tuple(row.moves))].append(row)
        for group in families.values():
            if group[0].stage == "campaign":
                indices = np.linspace(0, len(group) - 1, min(copies, len(group)), dtype=int)
                selected.extend(group[i] for i in indices)
            else:
                selected.extend(group)
    priority = len(selected)
    if keep_other:
        selected.extend(r for r in rows if r.start["frames"])
    return selected, spec, original, priority


def conflicts(windows):
    """A deterministic policy cannot assign two targets to identical model inputs."""
    labels = windows.labels.cpu().numpy()
    frames = windows.corpus.frames.cpu().numpy()
    prev = windows.previous.cpu().numpy()
    seen = {}
    discard = []
    cursor = 0
    for n, offset in zip(
        windows.corpus.lengths,
        windows.ends.cpu().numpy()[np.cumsum([0, *windows.corpus.lengths[:-1]])],
        strict=True,
    ):
        context = deque(maxlen=windows.context)
        for i in range(n):
            frame = blake2b(frames[offset + i], digest_size=16).digest()
            context.append((frame, int(prev[offset + i])))
            key = tuple(context)
            label = int(labels[cursor + i])
            if seen.setdefault(key, label) != label:
                discard.append(cursor + i)
        cursor += n
    return discard


def remove_conflicts(windows):
    import torch

    discard = conflicts(windows)
    windows.labels[discard] = -100
    windows.valid = torch.nonzero(windows.labels != -100).flatten()
    return discard


def encoded_windows(model, windows):
    """Share visual embeddings during no-gradient reviews of training data."""
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("Review cached embeddings without gradient tracking")
    model.eval()
    encoded = []
    for start in range(0, len(windows.previous), 1024):
        interval = slice(start, start + 1024)
        encoded.append(
            model.encode(windows.corpus.frames[interval, None], windows.previous[interval, None])[
                :, 0
            ]
        )
    tokens = torch.cat(encoded)
    for ends in windows.ends.split(1024):
        yield tokens[ends[:, None] + windows.offsets]


def margins(model, windows):
    """Training diagnostics only. Never evaluate a candidate using teacher actions."""
    import torch

    with torch.no_grad():
        out = []
        for tokens, targets in zip(
            encoded_windows(model, windows), windows.labels.split(1024), strict=True
        ):
            logits, _ = model.decide(tokens)
            y = targets.clamp_min(0)[:, None]
            gold = logits.gather(1, y).squeeze(-1)
            other = logits.scatter(1, y, -torch.inf).amax(1)
            out.append((gold - other).masked_fill(targets == -100, torch.inf))
        return torch.cat(out)


def rehearse(model, windows, original, priority, passes, rate, seed, vision_only=False):
    import torch
    import torch.nn.functional as F

    device = windows.labels.device
    rng = torch.Generator(device=device).manual_seed(seed)
    if vision_only:
        model.requires_grad_(False)
        model.vision.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=rate, eps=1e-6, weight_decay=0.0, fused=device.type == "cuda"
    )
    best = None
    best_state = None
    for i in range(passes + 1):
        gap = margins(model, windows)
        if gap.isnan().any():
            raise FloatingPointError("Non-finite decision scores")
        errors = gap <= 0
        old = int(errors[:original].sum())
        key = int(errors[:priority].sum())
        low = float(gap[:priority].min())
        order = (key + 2 * old, key, -low)
        if best is None or order < best:
            best = order
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            report = dict(
                pass_index=i,
                anchor_errors=old,
                priority_errors=key,
                minimum_margin=round(low, 4),
                errors=int(errors.sum()),
            )
        if i % 5 == 0 or i == passes or not key:
            print(
                f"  review {i}, base {old}, priority {key}, all {int(errors.sum())}, minimum {low:.3f}",
                flush=True,
            )
        if i == passes or (key == 0 and low > 0.12):
            break
        model.train()
        # Focus on the low-margin tail, mixing in fresh correct examples to limit drift.
        weak = torch.nonzero(gap[:priority] < 1.25).flatten()
        if not len(weak):
            break
        idx = weak[torch.randperm(len(weak), generator=rng, device=device)]
        lr = rate * min(1.0, (passes - i) / max(1, passes // 2))
        opt.param_groups[0]["lr"] = lr
        for part in idx.split(128):
            uniform = windows.valid[
                torch.randint(len(windows.valid), (128,), device=device, generator=rng)
            ]
            images, previous, labels = windows.at(torch.cat((part, uniform)))
            logits, _ = model(images, previous)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
    model.load_state_dict(best_state)
    return report


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--init", type=Path, default=Path("outputs/mario-lab/expanded.pt"))
    p.add_argument("--extra", nargs="*", type=Path, default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--copies", type=int, default=1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--passes", type=int, default=32)
    p.add_argument("--rate", type=float, default=4e-5)
    p.add_argument("--review-rate", type=float, default=8e-6)
    p.add_argument(
        "--seed",
        type=int,
        nargs="+",
        default=[314159],
        help="Multiple seeds share the immutable demonstration corpus",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--vision-only", action="store_true")
    p.add_argument("--priority-only", action="store_true")
    p.add_argument(
        "--fill-missing",
        action="store_true",
        help="Only add independent examples to stage/profile combinations absent from teacher training successes",
    )
    p.add_argument("--thin", action="store_true", help="Drop identical action-cloning tails")
    p.add_argument(
        "--both-phases",
        action="store_true",
        help="With --fill-missing, require successful even and odd training starts",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument(
        "--up-before-move",
        type=int,
        default=0,
        help="Replace N final idle decisions in extra independent training routes with UP",
    )
    args = p.parse_args()
    if args.both_phases and not args.fill_missing:
        p.error("--both-phases is a coverage criterion for --fill-missing")
    outputs = run_paths(args.output, args.seed)
    if (
        any(dest.exists() for dest in outputs)
        or min(args.workers, args.copies) < 1
        or min(args.passes, args.epochs, args.up_before_move) < 0
    ):
        p.error("Use fresh outputs, positive workers/copies and nonnegative budgets")
    import torch

    torch.set_num_threads(2)
    meta = torch.load(args.init, map_location="meta", weights_only=True)
    settings = dict(
        copies=args.copies,
        up_before_move=args.up_before_move,
        both_phases=args.both_phases,
        priority_only=args.priority_only,
        fill_missing=args.fill_missing,
        thin=args.thin,
    )
    windows, original, priority = supervised_data(
        [args.teacher, *args.extra], settings, meta["config"], args.device, args.workers
    )
    for seed, destination in zip(args.seed, outputs, strict=True):
        train_candidate(args, meta, windows, original, priority, seed, destination)


def run_paths(output, seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct")
    if len(seeds) == 1:
        return [output]
    return [output.with_name(f"{output.stem}-{seed}{output.suffix}") for seed in seeds]


def supervised_data(files, settings, config, device, workers):
    rows, spec, original_rows, priority_rows = training_mix(
        files[0],
        files[1:],
        settings["copies"],
        not settings["priority_only"],
        settings.get("fill_missing", False),
        settings.get("both_phases", False),
    )
    print(len(rows), "training trajectories to verify", flush=True)
    env = config["env"]
    context = config["model"]["context"]
    shape = config["model"].get("input_size") or env.get("image_size", (56, 60))
    source = spec["env"]
    if settings.get("up_before_move"):
        rows = mark_departures(
            rows, source, env, original_rows, priority_rows, settings["up_before_move"]
        )
        source = env
    corpus = Corpus.render(
        rows,
        source,
        device,
        context=context,
        size=shape,
        workers=workers,
        thin_for_bc=settings.get("thin", False),
    )
    original = sum(corpus.lengths[:original_rows])
    priority = sum(corpus.lengths[:priority_rows])
    windows = corpus.windows(layout_for(env), context)
    discard = remove_conflicts(windows)
    print(
        "Original, priority, total",
        original,
        priority,
        len(windows.labels),
        "conflicts",
        sum(i < priority for i in discard),
        len(discard),
        flush=True,
    )
    return windows, original, priority


def train_candidate(args, meta, windows, original, priority, seed, output):
    import torch

    from ..checkpoint import save_atomic
    from ..inference import load_policy

    t = monotonic()
    torch.manual_seed(seed)
    model, _, digest = load_policy(args.init, args.device)
    print(f"Seed {seed}", flush=True)
    if args.epochs:
        torch.set_float32_matmul_precision("high")
        fit(model, windows, args.epochs, args.rate, seed, batch=256, chunk=8, value_weight=0.0)
    torch.set_float32_matmul_precision("highest")
    report = rehearse(
        model,
        windows,
        original,
        priority,
        args.passes,
        args.review_rate,
        seed,
        args.vision_only,
    )
    print(report, round(monotonic() - t, 1), "seconds", flush=True)
    cfg = meta["config"].copy()
    cfg["refinement"] = dict(
        parent=digest,
        seed=seed,
        samples=len(windows.valid),
        priority=priority,
        epochs=args.epochs,
        rate=args.rate,
        passes=args.passes,
        review_rate=args.review_rate,
        vision_only=args.vision_only,
        copies=args.copies,
        priority_only=args.priority_only,
        fill_missing=args.fill_missing,
        thin=args.thin,
        both_phases=getattr(args, "both_phases", False),
        up_before_move=getattr(args, "up_before_move", 0),
        input_format="json-sha256",
        inputs=[demo_digest(path) for path in [args.teacher, *args.extra]],
        **report,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(
        dict(
            model=model.state_dict(),
            config=cfg,
            shape=meta["shape"],
            actions=model.actions,
            iteration=args.epochs,
            source="imitation",
        ),
        output,
    )


if __name__ == "__main__":
    main()
