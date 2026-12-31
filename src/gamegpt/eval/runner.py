"""Standard single-stage, campaign, multi-stage suite and zero-shot transfer evaluation."""

import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import imageio_ffmpeg
import numpy as np
import torch

from ..envs import get_backend, make_env
from ..envs.vec_env import VecEnv
from .policy import GreedyPolicy, SampledPolicy, load_policy


def save_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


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


@torch.inference_mode()
def run_episodes(
    model,
    env_config,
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


def evaluate_stage(
    checkpoint, device, split, workers, limit=None, output=None, freeze_frame=False, stage=None
):
    if split != "dev" and (limit is not None or freeze_frame):
        raise ValueError("Only development trials can be limited or have visual feedback removed.")
    checkpoint = Path(checkpoint)
    model, env_config, digest = load_policy(checkpoint, device)
    if stage is not None:
        env_config["stage"] = stage
    cases = get_backend(env_config["name"]).eval_openings(split)[:limit]
    rows = run_episodes(model, env_config, cases, min(workers, len(cases)), device, freeze_frame)
    profiles = sorted({case["profile"] for case in cases})
    groups = {
        name: summarize_episodes([r for r in rows if r["start"]["profile"] == name])
        for name in profiles
    }
    summary = summarize_episodes(rows)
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


def evaluate_campaign(checkpoint, output, device, split="base", limit=None, reset_history=False):
    if output.exists():
        raise FileExistsError("Choose a fresh campaign report path")
    model, cfg, digest = load_policy(checkpoint, device)
    cases = get_backend(cfg["name"]).eval_openings(split)
    if limit is not None and (split != "dev" or not 0 < limit <= len(cases)):
        raise ValueError("Only development sets can be limited")
    output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(
        checkpoint=str(checkpoint),
        sha256=digest,
        device=device,
        split=split,
        reset_history=reset_history,
        episodes=[],
        finished=False,
    )
    for index, case in enumerate(cases[:limit]):
        row = play_campaign(model, cfg, device, case, reset_history)
        report["episodes"].append(dict(index=index, **row))
        print(
            f"{index + 1}: {row['cleared']} stages | {row['decisions']} decisions | {row['stages'][-1]['reason']}",
            flush=True,
        )
        save_json_atomic(output, report)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise ValueError("Campaign checkpoint changed")
    rows = report["episodes"]
    report.update(
        finished=True,
        wins=sum(r["success"] for r in rows),
        attempts=len(rows),
        max_cleared=max(r["cleared"] for r in rows),
    )
    save_json_atomic(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}), flush=True)
    return report


def summarize_suite(stages, cases, base, rows):
    if len(rows) != (len(cases) + 1) * len(stages):
        raise ValueError("Missing trial results")
    results = {}
    outcomes = Counter()
    wins = base_wins = cleared = stable = attempts = 0
    for i, stage in enumerate(stages):
        trials = rows[i :: len(stages)]
        for j, (row, start) in enumerate(zip(trials, [*cases, base], strict=True)):
            if row["index"] != i + j * len(stages) or row["start"] != start:
                raise ValueError("Unexpected trial order or opening")
            if row["success"] != (row["reason"] == "success"):
                raise ValueError("Inconsistent terminal state")
            row["index"] = j if j < len(cases) else "base"
        original = trials.pop()
        base_wins += int(original["success"])
        counted = trials if cases else [original]
        reasons = Counter(r["reason"] for r in counted)
        outcomes.update(reasons)
        stage_wins = reasons["success"]
        wins += stage_wins
        attempts += len(counted)
        cleared += int(stage_wins > 0)
        stable += int(10 * stage_wins >= 9 * len(counted))
        gains = [r["progress"] - r["initial_progress"] for r in counted]
        results[stage] = dict(
            wins=stage_wins,
            attempts=len(counted),
            rate=stage_wins / len(counted),
            base_success=original["success"],
            outcomes=dict(reasons),
            median_gain=median(gains),
            max_gain=max(gains),
            median_steps=median(r["steps"] for r in counted),
            base=original,
            episodes=trials,
        )
    totals = dict(
        wins=wins,
        attempts=attempts,
        rate=wins / attempts,
        outcomes=dict(outcomes),
        base_wins=base_wins,
        stages=len(stages),
        stages_cleared=cleared,
        stages_at_90=stable if cases else None,
    )
    return totals, results


def evaluate_suite(
    checkpoints,
    directory,
    device,
    split="dev",
    *,
    count=None,
    stages=None,
    sample_seed=None,
    no_stall=False,
    freeze_frame=False,
):
    if not checkpoints:
        raise ValueError("Supply a frozen policy")
    if split == "test" and (len(checkpoints) != 1 or stages or freeze_frame):
        raise ValueError("Use one fixed policy on all levels and real frames for the test")
    _, cfg, _ = load_policy(checkpoints[0], device)
    backend = get_backend(cfg["name"])
    stages = list(backend.STAGES if stages is None else stages)
    if not stages or len(set(stages)) != len(stages) or not set(stages) <= set(backend.STAGES):
        raise ValueError("Choose valid, distinct stages")
    cases = select_eval_cases(backend, split, count)
    base = backend.eval_openings("base")[0]
    lanes = stages * min(32 // len(stages), 1 + len(cases))
    if not lanes:
        raise ValueError("At most 32 stages per suite")
    starts = [case for case in [*cases, base] for _ in stages]
    env_config = {**backend.DEFAULT_LIMITS, **cfg, "monitor_only": True}
    env_config.pop("stage", None)
    if no_stall:
        env_config["stall_steps"] = env_config["max_steps"] + 1
    spec = dict(
        split=split,
        stages=stages,
        cases_per_stage=len(cases),
        workers=len(lanes),
        device=str(device),
        sample_seed=sample_seed,
        freeze_frame=freeze_frame,
        max_steps=env_config["max_steps"],
        stall_steps=env_config["stall_steps"],
        repeat=env_config["repeat"],
        case_hash=hashlib.sha256(json.dumps(starts, sort_keys=True).encode()).hexdigest(),
    )
    if env_config.get("down_button"):
        spec["down_button"] = True
    if "controls" in env_config:
        spec["controls"] = env_config["controls"]
    directory.mkdir(exist_ok=True, parents=True)
    report = directory / "summary.json"
    if report.exists() and json.loads(report.read_text())["spec"] != spec:
        raise ValueError("Evaluation settings changed, use a fresh output directory")
    summary = dict(spec=spec, policies=[], finished=False)
    with VecEnv(env_config, len(lanes), stages=lanes) as pool:
        for path in checkpoints:
            policy, config, digest = load_policy(path, device)
            if config != cfg or policy.actions != pool.actions:
                raise ValueError("All candidates must have compatible evaluation interfaces")
            if any(r["sha256"] == digest for r in summary["policies"]):
                continue
            output = directory / (digest + ".json")
            if output.exists():
                saved = json.loads(output.read_text())
                if saved["spec"] != spec or saved["sha256"] != digest:
                    raise ValueError("Cached measurement does not match this protocol")
                total = saved["summary"]
            else:
                print(f"{path} | {digest[:12]} | {split}", flush=True)
                rows = run_episodes(
                    policy,
                    env_config,
                    starts,
                    len(lanes),
                    device,
                    freeze_frame,
                    sample_seed=sample_seed,
                    shared_pool=pool,
                    log_every=8,
                )
                total, results = summarize_suite(stages, cases, base, rows)
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError("Checkpoint changed during evaluation")
                save_json_atomic(
                    output,
                    dict(
                        spec=spec,
                        checkpoint=str(path),
                        sha256=digest,
                        summary=total,
                        results=results,
                    ),
                )
            summary["policies"].append(
                dict(checkpoint=str(path), sha256=digest, record=output.name, **total)
            )
            save_json_atomic(report, summary)
            print(f"{path} | {total}", flush=True)
    summary["finished"] = True
    save_json_atomic(report, summary)
    return summary


def aggregate_transfer(results):
    unseen = [row for row in results if not row["training_stage"]]
    attempts = sum(r["attempts"] for r in unseen)
    wins = sum(r["wins"] for r in unseen)
    return dict(
        stages=len(unseen),
        attempts=attempts,
        wins=wins,
        rate=wins / attempts if attempts else None,
        base_wins=sum(r["base_success"] for r in unseen),
        stages_cleared=sum(r["wins"] > 0 for r in unseen),
        stages_at_90=sum(r["rate"] >= 0.9 for r in unseen),
        failures=dict(sum((Counter(r["failures"]) for r in unseen), Counter())),
    )


def evaluate_transfer(checkpoint, device, workers, directory, *, no_stall=False, sample_seed=None):
    """Evaluate a frozen model across all stages, separating seen and unseen levels."""
    model, config, digest = load_policy(checkpoint, device)
    backend = get_backend(config["name"])
    config = {**getattr(backend, "DEFAULT_LIMITS", {}), **config}
    if no_stall:
        config["stall_steps"] = config["max_steps"] + 1
    source = config.get("stage", backend.STAGES[0])
    trained = getattr(model, "training_stages", None)
    trained = set(backend.STAGES if trained == "all" else trained or [source])
    cases = backend.eval_openings("test")
    base = backend.eval_openings("base")
    workers = min(workers, len(cases))
    directory.mkdir(parents=True, exist_ok=True)
    report_file = directory / "summary.json"
    if report_file.exists():
        raise FileExistsError("Use a separate output directory for each evaluation.")
    results = []
    report = dict(
        checkpoint=str(checkpoint),
        sha256=digest,
        device=device,
        workers=workers,
        selection="greedy" if sample_seed is None else "sample",
        sample_seed=sample_seed,
        max_steps=config["max_steps"],
        stall_steps=None if no_stall else config["stall_steps"],
        training_stage=next(iter(trained)) if len(trained) == 1 else None,
        training_stages=[stage for stage in backend.STAGES if stage in trained],
        stages=list(backend.STAGES),
        cases_per_stage=len(cases),
        results=results,
        finished=False,
    )
    print(f"Frozen model {digest} | {directory}", flush=True)
    save_json_atomic(report_file, report)
    for index, stage in enumerate(backend.STAGES):
        print(f"Stage {stage}", flush=True)
        seed = None if sample_seed is None else sample_seed + index
        rows = run_episodes(
            model, {**config, "stage": stage}, cases + base, workers, device, sample_seed=seed
        )
        original = rows.pop()
        original["index"] = "base"
        if len(rows) != len(cases) or original["start"] != base[0]:
            raise RuntimeError("Incomplete evaluation")
        stats = dict(
            stage=stage,
            training_stage=stage in trained,
            **summarize_episodes(rows),
            base_success=original["success"],
            base_steps=original["steps"],
            median_steps=median(r["steps"] for r in rows),
            median_gain=median(r["progress"] - r["initial_progress"] for r in rows),
            failures=dict(Counter(r["reason"] for r in rows if not r["success"])),
            profiles={
                profile: sum(r["success"] for r in rows if r["start"]["profile"] == profile)
                for profile in backend.PROFILES
            },
        )
        save_json_atomic(
            directory / f"{stage}.json",
            dict(stage=stage, sha256=digest, summary=stats, base=original, episodes=rows),
        )
        results.append(stats)
        report["unseen"] = aggregate_transfer(results)
        save_json_atomic(report_file, report)
        print(
            f"{stage} | {stats['wins']}/{len(cases)} | base {original['reason']} | {stats['failures']}",
            flush=True,
        )
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Checkpoint changed during evaluation")
    report["finished"] = True
    save_json_atomic(report_file, report)
    print("Transfer:", report["unseen"], flush=True)
