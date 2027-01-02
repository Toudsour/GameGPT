"""Unified evaluation engine: batched dev/test panels, single-stage eval, campaign and video."""

import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import imageio_ffmpeg
import numpy as np
import torch

from ..envs import get_backend, make_env, mario
from ..envs.vec_env import VecEnv
from .policy import GreedyPolicy, SampledPolicy, load_policy


def save_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def select_eval_cases(backend, split, count=None):
    if split != "dev" and count is not None:
        raise ValueError("Only development evaluations support a case limit")
    if split == "base":
        return []
    cases = backend.eval_openings(split)
    if count is None:
        return cases
    if not 0 < count <= len(cases) or count % 4:
        raise ValueError("Choose a positive multiple of four within the development set")
    return [c for i in range(count // 4) for c in cases[4 * (i * len(cases) // count) :][:4]]


def summarize_episodes(rows):
    count = len(rows)
    wins = sum(r["success"] for r in rows)
    return dict(
        wins=wins,
        attempts=count,
        rate=wins / count,
        mean_progress=sum(r["progress"] for r in rows) / count,
        max_progress=max(r["progress"] for r in rows),
    )


@torch.inference_mode()
def run_episodes(
    model,
    env_config,
    cases,
    workers,
    device,
    *,
    freeze_frame=False,
    sample_seed=None,
    shared_pool=None,
    log_every=1,
    on_success=None,
):
    rows = []
    generator = (
        None if sample_seed is None else torch.Generator(device=device).manual_seed(sample_seed)
    )
    with VecEnv(env_config, workers) if shared_pool is None else nullcontext(shared_pool) as pool:
        for first in range(0, len(cases), workers):
            group = cases[first : first + workers]
            start = pool.call("begin", group + [None] * (workers - len(group)))
            if "stage" in env_config:
                for _, info in start[: len(group)]:
                    if info["stage"] != env_config["stage"]:
                        raise RuntimeError("The requested level was not loaded")
            initial = np.stack(
                [s[0] if s is not None else np.zeros(pool.shape, np.uint8) for s in start]
            )
            policy = (
                GreedyPolicy(model, workers, device)
                if generator is None
                else SampledPolicy(model, workers, device, generator)
            )
            obs = initial
            active = [s is not None for s in start]
            choices = [bytearray() for _ in group]
            while any(active):
                action = policy.act(initial if freeze_frame else obs)
                controls = [a if live else None for a, live in zip(action, active, strict=True)]
                results = pool.call("trial", controls)
                obs = np.zeros_like(initial)
                for i, result in enumerate(results):
                    if result is None:
                        continue
                    choices[i].append(controls[i])
                    obs[i], _, terminal, timeout, info = result
                    if terminal or timeout:
                        active[i] = False
                        if on_success is not None and info["success"]:
                            on_success(first + i, group[i], bytes(choices[i]))
                        rows.append(
                            dict(
                                index=first + i,
                                start=group[i],
                                initial_progress=start[i][1]["progress"],
                                first_image=start[i][1].get("reference_hash")
                                or hashlib.sha256(initial[i]).hexdigest(),
                                controls_sha256=hashlib.sha256(choices[i]).hexdigest(),
                                **info,
                            )
                        )
            if log_every and (len(rows) == len(cases) or (first // workers + 1) % log_every == 0):
                print(
                    f"{len(rows)}/{len(cases)} completed | {sum(r['success'] for r in rows)} wins",
                    flush=True,
                )
    return sorted(rows, key=lambda r: r["index"])


def play_campaign(model, config, device, opening, reset_history=False, *, on_success=None):
    stages = get_backend(config["name"]).STAGES
    if config.get("stage", stages[0]) != stages[0]:
        raise ValueError("A campaign must start at the beginning")
    rows = []
    with make_env(dict(config, continuous=True, monitor_only=True)) as env:
        obs, _ = env.reset(options=opening)
        for stage in stages:
            if reset_history or not rows:
                policy = GreedyPolicy(model, 1, device)
            controls = bytearray()
            start_hash = hashlib.sha256(obs).hexdigest()
            lives = env.lives + 1
            while True:
                action = policy.act(np.stack([obs]))[0]
                controls.append(action)
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    break
            if on_success is not None and info["success"]:
                on_success(stage, bytes(controls))
            rows.append(
                dict(
                    stage=stage,
                    first_image=start_hash,
                    initial_lives=lives,
                    controls_sha256=hashlib.sha256(controls).hexdigest(),
                    **info,
                )
            )
            if not info["success"] or stage == stages[-1]:
                break
            obs = env.continue_stage()
    return dict(
        start=opening,
        stages=rows,
        cleared=sum(r["success"] for r in rows),
        success=len(rows) == len(stages) and rows[-1]["success"],
        decisions=sum(r["steps"] for r in rows),
    )


@torch.inference_mode()
def record_video(checkpoint, device, output=None, stage=None):
    model, config, _ = load_policy(checkpoint, device)
    if stage is not None:
        config["stage"] = stage
    path = output or Path(checkpoint).with_suffix(f".{stage}.mp4" if stage else ".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with make_env(config) as env:
        obs, _ = env.reset(options=get_backend(config["name"]).eval_openings("base")[0])
        policy = GreedyPolicy(model, 1, device)
        controls = bytearray()
        height, width, _ = env.render().shape
        video = imageio_ffmpeg.write_frames(
            str(path),
            (width, height),
            fps=env.metadata["render_fps"],
            codec="libx264",
            quality=9,
            macro_block_size=1,
            output_params=["-vf", "scale=iw*3:ih*3:flags=neighbor", "-movflags", "+faststart"],
        )
        video.send(None)
        try:
            env.on_frame = lambda rgb: video.send(np.ascontiguousarray(rgb))
            env.on_frame(env.render())
            while True:
                action = policy.act(np.stack([obs]))[0]
                controls.append(action)
                obs, _, terminal, timeout, info = env.step(action)
                if terminal or timeout:
                    break
        finally:
            env.on_frame = None
            video.close()
        info["controls_sha256"] = hashlib.sha256(controls).hexdigest()
        print(json.dumps(info), path)
        return info


class CUDAGraphActor:
    """Recompute only ready lanes; a CUDA graph eliminates per-layer launch overhead."""

    def __init__(self, model, shape, lanes, device, graph=True):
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
        previous = self.previous.masked_fill(self.reset, -1)
        latest = self.model.encode(self.images, previous)
        past = self.tokens[:, 1:].masked_fill(self.reset[..., None], 0.0)
        window = torch.cat((past, latest), 1)
        logits, _ = self.model.decide(window)
        self.tokens.copy_(torch.where(self.ready[..., None], window, self.tokens))
        self.previous.copy_(torch.where(self.ready, logits.argmax(-1, keepdim=True), self.previous))

    def act(self, images, ready, reset):
        self.images[:, 0].copy_(torch.from_numpy(images))
        self.ready[:, 0].copy_(torch.from_numpy(ready))
        self.reset[:, 0].copy_(torch.from_numpy(reset))
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        return self.previous[:, 0].tolist()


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


def summarize_panel(scores, campaign):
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
        result["stage_wins"] = {s: int(n) for s, n in zip(mario.STAGES, counts, strict=True)}
        result["minimum_rate"] = float(counts.min() / (len(scores) - 1))
        result["unpassed"] = [s for s, w in result["stage_wins"].items() if not w]
        result["by_world"] = counts.reshape(-1, 4).sum(1).tolist()
    return result


def paired_bootstrap(candidate, reference, cases):
    rng = np.random.default_rng(8691)
    blocks = [
        rng.choice(ids, (5000, len(ids)))
        for profile in mario.PROFILES
        if (ids := [i for i, c in enumerate(cases[:-1]) if c["profile"] == profile])
    ]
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
    cfg = dict(env_config, monitor_only=True)
    for continuous in (False, True):
        start = monotonic()
        key = "campaign" if continuous else "suite"
        pool_ctx = (
            VecEnv(dict(cfg, continuous=True), min(len(cases), 16))
            if continuous
            else VecEnv(cfg, len(mario.STAGES), stages=mario.STAGES)
        )
        with pool_ctx as pool, torch.inference_mode():
            model.eval()
            if not cases or model.actions != pool.actions:
                raise ValueError("Need matched controls and non-empty panel")
            actor = CUDAGraphActor(model, pool.shape, pool.count, device, graph)
            scores, steps = _run_async_panel(pool, actor, cases, continuous)
        summary = summarize_panel(scores, continuous)
        summary.update(decisions=steps, seconds=round(monotonic() - start, 2))
        print(key, summary, flush=True)
        if groups:
            summary["groups"] = group_breakdown(scores, cases, continuous)
        if raw is not None:
            raw[key] = scores
        results[key] = summary
    return results


def run_standard_eval(
    checkpoint,
    *,
    device="cuda",
    split="dev",
    cases=None,
    stage=None,
    workers=16,
    compare_to=None,
    output=None,
    no_graph=False,
):
    """Canonical evaluation entry point for dev/test panels, base campaign, or single stage."""
    checkpoint = Path(checkpoint)
    if compare_to and split == "test":
        raise ValueError("Paired --compare-to is for development comparisons only")
    if output and Path(output).exists():
        raise FileExistsError("Choose a fresh output path")
    torch.set_num_threads(2)
    model, env_cfg, digest = load_policy(checkpoint, device)
    backend = get_backend(env_cfg["name"])
    env_cfg = {**getattr(backend, "DEFAULT_LIMITS", {}), **env_cfg, "monitor_only": True}

    if stage is not None:
        env_cfg["stage"] = stage
        openings = (
            backend.eval_openings("base")
            if split == "base"
            else select_eval_cases(backend, split, cases)
        )
        rows = run_episodes(model, env_cfg, openings, min(workers, len(openings)), device)
        result = dict(
            split=split,
            stage=stage,
            sha256=digest,
            summary=summarize_episodes(rows),
            episodes=rows,
        )
        print(json.dumps(result["summary"]), flush=True)
    elif split == "base":
        result = play_campaign(model, env_cfg, device, backend.eval_openings("base")[0])
        result.update(split="base", sha256=digest)
        print(
            f"Base campaign: {result['cleared']}/32 stages in {result['decisions']} steps",
            flush=True,
        )
    else:
        openings = select_eval_cases(backend, split, cases) + backend.eval_openings("base")
        ref = {}
        if compare_to:
            ref_path = Path(compare_to)
            ref_model, ref_cfg, ref_digest = load_policy(ref_path, device)
            ref_cfg = {**getattr(backend, "DEFAULT_LIMITS", {}), **ref_cfg, "monitor_only": True}
            if any(
                env_cfg.get(k) != ref_cfg.get(k)
                for k in ("name", "repeat", "max_steps", "stall_steps")
            ):
                raise ValueError("Use identical game timing for comparisons")
            ref_summary = evaluate_panel(
                ref_model, ref_cfg, openings, device, not no_graph, groups=True, raw=ref
            )
        raw = {}
        panel_result = evaluate_panel(
            model, env_cfg, openings, device, not no_graph, groups=True, raw=raw
        )
        result = dict(
            split=split,
            sha256=digest,
            protocol=dict(
                device=str(device),
                image_size=list(model.input_size),
                context=model.context,
                actions=model.actions,
                parameters=sum(p.numel() for p in model.parameters()),
                repeat=env_cfg["repeat"],
                max_steps=env_cfg["max_steps"],
            ),
            **panel_result,
        )
        if ref:
            result["reference"] = dict(sha256=ref_digest, **ref_summary)
            result["paired"] = paired_bootstrap(raw, ref, openings)
            print("Paired changes", result["paired"], flush=True)

    if output:
        out = Path(output)
        out.parent.mkdir(exist_ok=True, parents=True)
        save_json_atomic(out, result)
    return result
