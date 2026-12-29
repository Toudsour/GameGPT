"""Freeze a policy and run the preregistered starting conditions to completion."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

from .envs import adapter, make
from .envs.pool import Pool
from .inference import GreedyPolicy, SampledPolicy, load_policy


def summarize(rows):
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
def run_trials(
    model,
    env,
    cases,
    workers,
    device,
    freeze_frame=False,
    *,
    sample_seed=None,
    shared_pool=None,
    log_every=1,
    on_success=None,
):
    rows = []
    generator = (
        None if sample_seed is None else torch.Generator(device=device).manual_seed(sample_seed)
    )
    with Pool(env, workers) if shared_pool is None else nullcontext(shared_pool) as pool:
        for first in range(0, len(cases), workers):
            group = cases[first : first + workers]
            start = pool.call("begin", group + [None] * (workers - len(group)))
            if "stage" in env:
                for _, info in start[: len(group)]:
                    if info["stage"] != env["stage"]:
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


def evaluate(
    checkpoint, device, split, workers, limit=None, output=None, freeze_frame=False, stage=None
):
    if split != "dev" and (limit is not None or freeze_frame):
        raise ValueError("Only development trials can be limited or have visual feedback removed.")
    checkpoint = Path(checkpoint)
    model, env, digest = load_policy(checkpoint, device)
    if stage is not None:
        env["stage"] = stage
    cases = adapter(env["name"]).start_cases(split)[:limit]
    rows = run_trials(model, env, cases, min(workers, len(cases)), device, freeze_frame)
    profiles = sorted({case["profile"] for case in cases})
    groups = {
        name: summarize([r for r in rows if r["start"]["profile"] == name]) for name in profiles
    }
    summary = summarize(rows)
    data = dict(
        split=split,
        observation="first_frame" if freeze_frame else "live",
        device=str(device),
        checkpoint=str(checkpoint),
        sha256=digest,
        summary=summary,
        groups=groups,
        episodes=rows,
    )
    label = f"{split}-{limit}" if limit else split
    if stage is not None:
        data["stage"] = stage
        label = f"{stage}.{label}"
    if freeze_frame:
        label += "-frozen"
    path = output or checkpoint.with_suffix(f".{label}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary), path)
    return data


@torch.inference_mode()
def play(checkpoint, device, output=None, stage=None):
    model, config, _ = load_policy(checkpoint, device)
    if stage is not None:
        config["stage"] = stage
    path = output or Path(checkpoint).with_suffix(f".{stage}.mp4" if stage else ".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    with make(config) as env:
        obs, _ = env.reset(options=adapter(config["name"]).start_cases("base")[0])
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
