"""Fast CUDA-graph batched evaluation across independent stages and campaigns."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from ..envs import mario
from ..envs.controls import layout_for
from ..envs.vec_env import VecEnv


class CUDAGraphActor:
    """Recompute only ready lanes; a CUDA graph eliminates per-layer launch overhead."""

    def __init__(self, model, shape, lanes, device, graph=True):
        import torch

        self.model = model
        self.images = torch.zeros(lanes, 1, *shape, device=device, dtype=torch.uint8)
        self.ready = torch.zeros(lanes, 1, device=device, dtype=torch.bool)
        self.reset = torch.zeros_like(self.ready)
        self.previous = torch.full((lanes, 1), -1, device=device, dtype=torch.long)
        self.tokens = model.position.new_zeros(lanes, model.context, model.position.size(-1))
        self.graph = None
        if graph and self.images.is_cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._advance()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._advance()

    def _advance(self):
        import torch

        previous = self.previous.masked_fill(self.reset, -1)
        latest = self.model.encode(self.images, previous)
        past = self.tokens[:, 1:].masked_fill(self.reset[..., None], 0.0)
        window = torch.cat((past, latest), 1)
        logits, _ = self.model.decide(window)
        self.tokens.copy_(torch.where(self.ready[..., None], window, self.tokens))
        self.previous.copy_(torch.where(self.ready, logits.argmax(-1, keepdim=True), self.previous))

    def act(self, images, ready, reset):
        import torch

        self.images[:, 0].copy_(torch.from_numpy(images))
        self.ready[:, 0].copy_(torch.from_numpy(ready))
        self.reset[:, 0].copy_(torch.from_numpy(reset))
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        return self.previous[:, 0].tolist()


def create_eval_pool(env_config, campaign=False, workers=8):
    cfg = dict(env_config, monitor_only=True)
    if campaign:
        return VecEnv(dict(cfg, continuous=True), workers)
    return VecEnv(cfg, len(mario.STAGES), stages=mario.STAGES)


def _run_async_panel(pool, actor, cases, campaign):
    lanes = pool.count
    limit = len(mario.STAGES) if campaign else 1
    stride = lanes if campaign else 1
    index = list(range(lanes)) if campaign else [0] * lanes
    scores = np.full((len(cases), 1 if campaign else lanes), -1, dtype=np.int16)
    depths = [0] * lanes
    obs = np.zeros((lanes, *pool.shape), dtype=np.uint8)
    pending = {}
    steps = 0

    def request(lane, command, arg):
        pool.send(lane, command, arg)
        pending[lane] = command

    def begin(lane):
        depths[lane] = 0
        if index[lane] < len(cases):
            request(lane, "campaign" if campaign else "begin", cases[index[lane]])

    for lane in range(lanes):
        begin(lane)
    while pending:
        ready = np.zeros(lanes, dtype=bool)
        reset = np.zeros(lanes, dtype=bool)
        deadline = monotonic() + 0.002
        while pending:
            replies = pool.poll_ready(
                pending, None if not ready.any() else max(0, deadline - monotonic())
            )
            if not replies:
                break
            for lane, result in replies:
                command = pending.pop(lane)
                if command in ("begin", "campaign"):
                    obs[lane], _ = result
                    reset[lane] = True
                elif command == "next":
                    obs[lane] = result
                else:
                    obs[lane], _, terminal, timeout, info = result
                    if terminal or timeout:
                        depths[lane] += int(info["success"])
                        if info["success"] and depths[lane] < limit:
                            request(lane, "next", None)
                        else:
                            scores[index[lane], 0 if campaign else lane] = depths[lane]
                            index[lane] += stride
                            begin(lane)
                        continue
                ready[lane] = True
            if ready.sum() >= max(1, lanes * 3 // 4) or (ready.any() and monotonic() >= deadline):
                break
        if ready.any():
            moves = actor.act(obs, ready, reset)
            for lane in np.flatnonzero(ready):
                request(int(lane), "trial", moves[lane])
                steps += 1
    if np.any(scores < 0):
        raise RuntimeError("Incomplete evaluation")
    return scores, steps


def run_panel(model, pool, cases, device, *, campaign=False, graph=True):
    import torch

    if not cases or model.actions != pool.actions:
        raise ValueError("Need matched controls and non-empty panel")
    with torch.inference_mode():
        model.eval()
        actor = CUDAGraphActor(model, pool.shape, pool.count, device, graph)
        return _run_async_panel(pool, actor, cases, campaign)


def summarize_panel(scores, campaign):
    """Last row holds the base start, kept separate from dev/test rates."""
    if len(scores) < 2:
        raise ValueError("Expected separate original and held-out starts")
    held = scores[:-1]
    result = dict(base=int(scores[-1].sum()), cases=len(held))
    if campaign:
        result.update(
            wins=int((held == len(mario.STAGES)).sum()),
            depth=float(held.mean()),
            farthest=int(held.max()),
            histogram=dict(sorted(Counter(map(int, held[:, 0])).items())),
        )
    else:
        rates = held.mean(0)
        result.update(
            wins=int(held.sum()),
            attempts=int(held.size),
            coverage=int((rates > 0).sum()),
            stable=int((rates >= 0.9).sum()),
            weak8=float(np.sort(rates)[:8].mean()),
        )
    return result


def group_breakdown(scores, cases, continuous):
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


def paired_bootstrap(candidate, reference, cases):
    """Resample openings within profile, preserving paired stage outcomes."""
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


def evaluate_panel(model, env_config, cases, device, graph=True, *, groups=False, raw=None):
    results = {}
    for continuous in (False, True):
        start = monotonic()
        key = "campaign" if continuous else "suite"
        with create_eval_pool(env_config, continuous, workers=min(len(cases), 16)) as pool:
            scores, steps = run_panel(model, pool, cases, device, campaign=continuous, graph=graph)
        summary = summarize_panel(scores, continuous)
        summary.update(decisions=steps, seconds=round(monotonic() - start, 2))
        print(key, summary, flush=True)
        if groups:
            summary["groups"] = group_breakdown(scores, cases, continuous)
        if raw is not None:
            raw[key] = scores
        results[key] = summary
    return results


def audit_single_console(model, cfg, device, cases, depths):
    """Cross-check batched results against single-console campaign deployment."""
    from .runner import play_campaign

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


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int)
    parser.add_argument("--test-sha256", help="Use holdout split only with a frozen digest")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-to", type=Path, help="Control checkpoint for paired dev run")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--audit", action="store_true", help="Cross-check single-console play")
    args = parser.parse_args()
    if args.compare_to and args.test_sha256:
        parser.error("Custom controls are for development comparisons only")
    if args.output and args.output.exists():
        parser.error("Choose a fresh summary path")
    import torch

    from .policy import load_policy
    from .runner import select_eval_cases

    torch.set_num_threads(2)
    net, cfg, digest = load_policy(args.checkpoint, args.device)
    split = "test" if args.test_sha256 else "dev"
    if split == "test" and digest != args.test_sha256:
        raise ValueError("Weights changed since freezing")
    cases = select_eval_cases(mario, split, args.cases) + mario.eval_openings("base")
    print(split, digest, flush=True)
    ref = {}
    if args.compare_to:
        reference_path = args.compare_to
        reference, settings, ref_digest = load_policy(reference_path, args.device)
        if any(
            cfg.get(k) != settings.get(k) for k in ("name", "repeat", "max_steps", "stall_steps")
        ):
            raise ValueError("Use identical game timing for comparisons")
        summary = evaluate_panel(
            reference, settings, cases, args.device, not args.no_graph, groups=True, raw=ref
        )
    raw = {}
    result = evaluate_panel(net, cfg, cases, args.device, not args.no_graph, groups=True, raw=raw)
    if ref:
        if ref_digest != sha256(reference_path.read_bytes()).hexdigest():
            raise ValueError("Control weights changed during evaluation")
        result["reference"] = dict(sha256=ref_digest, **summary)
        result["paired"] = paired_bootstrap(raw, ref, cases)
        print("Paired changes", result["paired"], flush=True)
    if args.audit:
        result["audit"] = audit_single_console(net, cfg, args.device, cases, raw["campaign"])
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
            max_steps=cfg.get("max_steps", mario.DEFAULT_LIMITS["max_steps"]),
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
