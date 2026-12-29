"""Run compact development panels or a single frozen acceptance test."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import monotonic

from ..envs import mario
from ..envs.controls import layout_for
from .panels import new_pool, panel, summarize


def breakdown(scores, cases, continuous):
    """Small group totals only. Never persist per-trial outcomes or controls."""

    result = {}
    for profile in mario.PROFILES:
        selected = scores[:-1][[case["profile"] == profile for case in cases[:-1]]]
        if not len(selected):
            continue
        wins = int((selected == len(mario.STAGES)).sum()) if continuous else int(selected.sum())
        result[profile] = dict(wins=wins, attempts=int(selected.size))
    if not continuous:
        counts = scores[:-1].sum(0)
        result["stage_wins"] = {
            stage: int(n) for stage, n in zip(mario.STAGES, counts, strict=True)
        }
        result["minimum_rate"] = float(counts.min() / (len(scores) - 1))
        result["unpassed"] = [stage for stage, wins in result["stage_wins"].items() if not wins]
        result["by_world"] = counts.reshape(-1, 4).sum(1).tolist()
    return result


def paired(candidate, reference, cases):
    """Resample openings within profile, preserving the 32 paired stage outcomes."""
    import numpy as np

    rng = np.random.default_rng(8691)
    blocks = []
    for profile in mario.PROFILES:
        ids = [i for i, c in enumerate(cases[:-1]) if c["profile"] == profile]
        if ids:
            blocks.append(rng.choice(ids, (5000, len(ids))))
    indices = np.concatenate(blocks, axis=1)

    def difference(key, win=False):
        a, b = candidate[key][:-1], reference[key][:-1]
        if a.shape != b.shape or len(a) != len(cases) - 1:
            raise ValueError("Mismatched paired panels")
        if win:
            a, b = a == len(mario.STAGES), b == len(mario.STAGES)
        diff = a.mean(1) - b.mean(1)
        limits = np.quantile(diff[indices].mean(1), [0.025, 0.975])
        return dict(
            delta=float(diff.mean()),
            interval95=limits.tolist(),
            improved=int((a > b).sum()),
            regressed=int((a < b).sum()),
        )

    return dict(
        stage_rate=difference("suite"),
        campaign_rate=difference("campaign", True),
        depth=difference("campaign"),
    )


def measure(model, env, cases, device, graph=True, *, groups=False, raw=None):
    results = {}
    for continuous in (False, True):
        start = monotonic()
        key = "campaign" if continuous else "suite"
        with new_pool(env, continuous, workers=min(len(cases), 16)) as pool:
            scores, steps = panel(model, pool, cases, device, campaign=continuous, graph=graph)
        summary = summarize(scores, continuous)
        summary.update(decisions=steps, seconds=round(monotonic() - start, 2))
        print(key, summary, flush=True)
        if groups:
            summary["groups"] = breakdown(scores, cases, continuous)
        if raw is not None:
            raw[key] = scores
        results[key] = summary
    return results


def audit(model, cfg, device, cases, depths):
    """Check single-console inference on base and the first win per profile."""
    from collections import Counter

    from ..campaign import play_campaign

    controls = layout_for(cfg)
    actions = Counter()
    selected = {"base": len(cases) - 1}
    for i, case in enumerate(cases[:-1]):
        if depths[i, 0] == len(mario.STAGES):
            selected.setdefault(case["profile"], i)
    matched = 0
    for i in selected.values():
        counts = Counter()
        result = play_campaign(
            model, cfg, device, cases[i], on_success=lambda _, a, total=counts: total.update(a)
        )
        matched += int(result["cleared"] == depths[i, 0])
        if result["success"]:
            actions.update(counts)
    return dict(
        checked=len(selected),
        matched=matched,
        decisions=sum(actions.values()),
        up=sum(n for i, n in actions.items() if "UP" in controls[i]),
        down=sum(n for i, n in actions.items() if "DOWN" in controls[i]),
        b_only=sum(n for i, n in actions.items() if controls[i] == ("B",)),
    )


def migrate(config, output, device):
    from types import SimpleNamespace

    from ..checkpoint import save_atomic
    from ..cli import get_config
    from ..envs.controls import layout_for
    from ..model import Agent
    from ..training.trainer import initialize_policy

    cfg = get_config(config)
    shape = (56, 60)
    actions = len(layout_for(cfg["env"]))
    model = Agent(shape, actions, **cfg["model"]).to(device)
    initialize_policy(model, SimpleNamespace(actions=actions, shape=shape), cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    save_atomic(
        dict(model=model.state_dict(), actions=actions, config=cfg, shape=shape, iteration=0),
        output,
    )


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--migrate", type=Path, help="Create a migrated policy from a training config")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cases", type=int)
    p.add_argument("--test-sha256", help="Use the complete holdout only with a frozen digest")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--compare-release",
        action="store_true",
        help="Paired comparison to the published reference on the identical panel",
    )
    p.add_argument("--no-graph", action="store_true")
    p.add_argument(
        "--audit",
        action="store_true",
        help="Cross-check batch results with ordinary single-console deployment",
    )
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Choose a fresh summary path")
    import torch

    from ..inference import load_policy
    from ..suite import _cases

    torch.set_num_threads(2)
    if args.migrate:
        migrate(args.migrate, args.checkpoint, args.device)
    net, cfg, digest = load_policy(args.checkpoint, args.device)
    split = "test" if args.test_sha256 else "dev"
    if split == "test" and digest != args.test_sha256:
        raise ValueError("Weights changed since freezing")
    cases = _cases(mario, split, args.cases) + mario.start_cases("base")
    print(split, digest, flush=True)
    ref = {}
    if args.compare_release:
        reference, settings, ref_digest = load_policy(Path("checkpoints/best.pt"), args.device)
        if (
            ref_digest
            != json.loads(Path("results/summary.json").read_text())["checkpoint"]["sha256"]
        ):
            raise ValueError("Reference differs from published weights")
        if any(
            cfg.get(k) != settings.get(k) for k in ("name", "repeat", "max_steps", "stall_steps")
        ):
            raise ValueError("Use identical game timing for comparisons")
        summary = measure(
            reference, settings, cases, args.device, not args.no_graph, groups=True, raw=ref
        )
    raw = {}
    result = measure(net, cfg, cases, args.device, not args.no_graph, groups=True, raw=raw)
    if ref:
        result["reference"] = dict(sha256=ref_digest, **summary)
        result["paired"] = paired(raw, ref, cases)
        print("Paired changes", result["paired"], flush=True)
    if args.audit:
        result["audit"] = audit(net, cfg, args.device, cases, raw["campaign"])
        print("Single console audit", result["audit"], flush=True)
    if digest != sha256(args.checkpoint.read_bytes()).hexdigest():
        raise ValueError("Weights changed during evaluation")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        protocol = dict(
            device=args.device,
            torch=str(torch.__version__),
            strategy="greedy",
            image_size=list(net.input_size),
            context=net.context,
            actions=net.actions,
            parameters=sum(p.numel() for p in net.parameters()),
            controls=cfg.get("controls", "release12" if cfg.get("down_button") else "legacy12"),
            repeat=cfg["repeat"],
            max_steps=cfg.get("max_steps", mario.LIMITS["max_steps"]),
            cases_sha256=sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        )
        with args.output.open("x") as f:
            json.dump(
                dict(split=split, sha256=digest, protocol=protocol, **result),
                f,
                indent=2,
                allow_nan=False,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
