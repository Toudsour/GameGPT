"""Rank policies on visual coverage alone. No access to evaluation outcomes."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from ..envs import screen_adapter
from ..envs.pool import Pool
from ..inference import GreedyPolicy
from ..model import Agent, reduce_gray
from .intrinsic import coverage, features


def visual_rank(scores):
    if not scores or len(scores) % 4:
        raise ValueError("Use an equal number of starts in four quartiles.")
    tail = sum(sorted(scores)[: len(scores) // 4]) * 4 / len(scores)
    mean = sum(scores) / len(scores)
    return dict(
        rank=(mean + tail) / 2,
        mean=mean,
        lower_quartile_mean=tail,
        minimum=min(scores),
        maximum=max(scores),
    )


def read_candidate(path):
    payload = Path(path).read_bytes()
    data = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if data.get("source") != "pixels" or "intrinsic" not in data["config"] or "optimizer" in data:
        raise ValueError("Only standalone policies trained with isolated pixels are eligible.")
    return payload, data


@torch.inference_mode()
def measure(pool, model, cases, device, horizon=320, reference_size=None):
    scores = []
    shape = tuple(reference_size or pool.shape)
    for i in range(0, len(cases), pool.count):
        group = cases[i : i + pool.count]
        starts = pool.call("reset", [dict(options=c) for c in group])
        obs = torch.as_tensor(np.stack([s[0] for s in starts]), device=device)
        video = [reduce_gray(obs, shape)]
        policy = GreedyPolicy(model, pool.count, device)
        for _ in range(horizon):
            obs = torch.as_tensor(pool.frames(policy.act(obs)), device=device)
            video.append(reduce_gray(obs, shape))
        encoded = features(torch.stack(video))
        scores.extend(coverage(encoded).sum(0).tolist())
    return scores


def rank(checkpoints, directory, device, workers, count):
    if workers < 1 or count % workers or count % 4 or count <= 0:
        raise ValueError("The number of starts must be divisible by workers and four.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _, data = read_candidate(checkpoints[0])
    config = data["config"]["env"]
    starts = screen_adapter(config["name"]).start_cases("dev")
    if count > len(starts):
        raise ValueError("Too many development starts")
    records = []
    best = -float("inf")
    with Pool(config, workers, pixels_only=True) as pool:
        for path in checkpoints:
            payload, data = read_candidate(path)
            if (
                data["config"]["env"] != config
                or data["shape"] != pool.shape
                or data["actions"] != pool.actions
            ):
                raise ValueError("Candidates must use the same display and controls")
            model = Agent(pool.shape, pool.actions, **data["config"]["model"]).to(device)
            model.load_state_dict(data["model"])
            model.eval()
            scores = measure(
                pool,
                model,
                starts[:count],
                device,
                reference_size=data["config"]["intrinsic"].get("reference_size"),
            )
            item = dict(
                path=str(path),
                sha256=hashlib.sha256(payload).hexdigest(),
                method=data["config"]["intrinsic"]["method"],
                updates=data.get("averaged_steps", [data["iteration"]]),
                **visual_rank(scores),
                scores=scores,
            )
            records.append(item)
            print(
                f"{path} | {count} starts | visual rank {item['rank']:.2f} | mean {item['mean']:.2f} | bottom {item['lower_quartile_mean']:.2f}",
                flush=True,
            )
            if item["rank"] > best:
                best = item["rank"]
                tmp = directory / "best.tmp"
                tmp.write_bytes(payload)
                tmp.replace(directory / "best.pt")
            output = dict(
                device=device,
                starts=count,
                workers=workers,
                horizon=320,
                criterion="visual coverage: equal mixture of mean and lower-quartile mean",
                candidates=records,
                winner=max(records, key=lambda r: r["rank"])["sha256"],
            )
            tmp = directory / "ranking.tmp"
            tmp.write_text(json.dumps(output, indent=2))
            tmp.replace(directory / "ranking.json")
    return output
