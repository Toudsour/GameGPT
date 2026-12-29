"""One physical console session per attempt. No level selection, rewinds or retries."""

import json
from hashlib import sha256

import numpy as np

from .envs import adapter, make
from .inference import GreedyPolicy, load_policy
from .transfer import _save


def play_campaign(model, config, device, opening, reset_history=False, *, on_success=None):
    stages = adapter(config["name"]).STAGES
    if config.get("stage", stages[0]) != stages[0]:
        raise ValueError("A campaign must start at the beginning")
    rows = []
    with make(dict(config, continuous=True, monitor_only=True)) as env:
        obs, _ = env.reset(options=opening)
        for stage in stages:
            if reset_history or not rows:
                policy = GreedyPolicy(model, 1, device)
            controls = bytearray()
            start = sha256(obs).hexdigest()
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
                    first_image=start,
                    initial_lives=lives,
                    controls_sha256=sha256(controls).hexdigest(),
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
    cases = adapter(cfg["name"]).start_cases(split)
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
        _save(output, report)
    if sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise ValueError("Campaign checkpoint changed")
    rows = report["episodes"]
    report.update(
        finished=True,
        wins=sum(r["success"] for r in rows),
        attempts=len(rows),
        max_cleared=max(r["cleared"] for r in rows),
    )
    _save(output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}), flush=True)
    return report
