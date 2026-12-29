"""Supervised warm start from trajectories discovered with the training reward."""

import io
import json
import multiprocessing as mp
from collections import defaultdict
from hashlib import sha256
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..checkpoint import save_atomic
from ..envs import adapter, make
from ..envs.controls import layout_for, validate_interface
from ..model import Agent
from .experience import replay
from .trainer import initialize_policy


def select(records, env, limit):
    """Choose short successful trajectories. Only training rewards enter the buffer."""
    groups = defaultdict(list)
    seen = set()
    if limit < 1:
        raise ValueError("Select at least one trajectory per available stage")
    for folder in records:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.glob("*.json")):
            data = path.read_bytes()
            r = json.loads(data)
            spec = r["spec"]
            if spec["config"] != env:
                raise ValueError("Incompatible training interface")
            if not r["success"]:
                continue
            key = (spec["stage"], json.dumps(spec["start"], sort_keys=True), bytes(r["actions"]))
            if key in seen:
                continue
            seen.add(key)
            groups[spec["stage"]].append(
                (
                    r,
                    dict(
                        path=str(path),
                        sha256=sha256(data).hexdigest(),
                        stage=spec["stage"],
                        steps=len(r["actions"]),
                        reward=r["reward"],
                    ),
                )
            )
    if not groups:
        raise ValueError("No successful training traces")
    result = []
    for stage in sorted(groups):
        result.extend(
            sorted(groups[stage], key=lambda pair: (pair[1]["steps"], -pair[1]["reward"]))[:limit]
        )
    return result


def pack(episodes, context, gamma, device):
    """Index one contiguous tensor, with independent left padding before every episode."""
    images, previous, labels, returns, indices = [], [], [], [], []
    cursor = 0
    for frames, actions, rewards in episodes:
        n = len(frames)
        if not n or n != len(actions) or n != len(rewards):
            raise ValueError("Empty or inconsistent trajectory")
        images.append(np.pad(frames, ((context - 1, 0), (0, 0), (0, 0))))
        previous.append(np.concatenate((np.full(context - 1, -2, np.int64), [-1], actions[:-1])))
        labels.append(actions)
        target = np.empty(n, np.float32)
        carry = 0.0
        for i in reversed(range(n)):
            carry = float(rewards[i]) + gamma * carry
            target[i] = carry
        returns.append(target)
        indices.append(np.arange(cursor, cursor + n))
        cursor += n + context - 1
    return tuple(
        torch.as_tensor(np.concatenate(v), device=device)
        for v in (images, previous, labels, returns, indices)
    )


def campaign_records(folder, env):
    records = []
    start_path = folder / "opening.json"
    start = json.loads(start_path.read_text()) if start_path.is_file() else None
    if start is not None and start["frames"] % 4 not in (0, 1):
        raise ValueError("Campaign supervision only accepts training openings")
    for stage in adapter(env["name"]).STAGES:
        path = folder / (stage + ".json")
        data = path.read_bytes()
        row = json.loads(data)
        if row["stage"] != stage or not row["success"]:
            raise ValueError(f"Incomplete campaign data at {stage}")
        if start is not None and not records:
            row["training_opening"] = start
        records.append(
            (
                row,
                dict(
                    stage=stage,
                    path=str(path),
                    steps=len(row["actions"]),
                    reward=row["reward"],
                    sha256=sha256(data).hexdigest(),
                    opening=row.get("training_opening"),
                ),
            )
        )
    return records


def replay_campaign(records, env):
    """Reconstruct every target from power-on. Never concatenate independent level starts."""
    backend = adapter(env["name"])
    frames, actions, rewards = [], [], []
    with make(dict(env, continuous=True)) as game:
        start = records[0].get("training_opening", backend.start_cases("base")[0])
        if start["frames"] % 4 not in (0, 1):
            raise ValueError("Campaign supervision only accepts training openings")
        obs, _ = game.reset(options=start)
        for i, (stage, row) in enumerate(zip(backend.STAGES, records, strict=True)):
            if i:
                obs = game.continue_stage()
            if row["stage"] != stage or sha256(obs).hexdigest() != row["first_image"]:
                raise ValueError(f"Opening mismatch in the campaign at {stage}")
            finished = False
            total = 0.0
            for action in row["actions"]:
                if finished:
                    raise ValueError(f"Extra action after {stage}")
                frames.append(obs)
                actions.append(action)
                obs, reward, done, timeout, info = game.step(action)
                rewards.append(reward)
                total += reward
                finished = done or timeout
            if not finished or not info["success"] or abs(total - row["reward"]) > 1e-5:
                raise ValueError(f"Campaign replay failed at {stage}")
    return np.stack(frames), np.asarray(actions, np.int64), np.asarray(rewards, np.float32)


def dataset(config, records, device, workers, continuous):
    args = config["model"]["context"], config["train"]["gamma"], device
    route = [r for r in records if "spec" not in r]
    examples = [r for r in records if "spec" in r]
    parts = []
    if route:
        length = len(adapter(config["env"]["name"]).STAGES)
        parts = [
            replay_campaign(route[i : i + length], config["env"])
            for i in range(0, len(route), length)
        ]
    if continuous:
        if examples or not route:
            raise ValueError("A continuous-only buffer must consist of full routes")
        return pack(parts, *args)
    with mp.get_context("spawn").Pool(workers) as pool:
        return pack(chain(parts, pool.imap(replay, examples)), *args)


def fit(
    config,
    directory,
    device,
    records,
    limit,
    epochs,
    rate,
    workers,
    *,
    continuous=False,
    campaign=None,
):
    if min(epochs, workers, rate) <= 0:
        raise ValueError("Invalid imitation parameters")
    if continuous and (not records or limit != 1 or campaign is not None):
        raise ValueError("Supply one directory per complete sequential route")
    selected = (
        [sample for path in records for sample in campaign_records(path, config["env"])]
        if continuous
        else select(records, config["env"], limit)
    )
    if campaign is not None:
        selected = campaign_records(campaign, config["env"]) + selected
    traces, provenance = zip(*selected, strict=True)
    directory.mkdir(parents=True, exist_ok=False)
    train = config["train"]
    torch.manual_seed(train["seed"])
    torch.set_float32_matmul_precision("high")
    device = torch.device(device)
    print(f"Replaying {len(traces)} training traces", flush=True)
    frames, prev, actions, returns, indices = dataset(config, traces, device, workers, continuous)
    shape = tuple(frames.shape[1:])
    choices = len(layout_for(config["env"]))
    validate_interface(config["env"], choices, config["model"])
    model = Agent(shape, choices, **config["model"]).to(device)
    if train.get("initialize"):
        initialize_policy(model, SimpleNamespace(actions=choices, shape=shape), config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, eps=1e-6, fused=device.type == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=rate * 0.04)
    settings = dict(
        continuous=continuous,
        epochs=epochs,
        per_stage=limit,
        learning_rate=rate,
        minibatch=256,
        samples=len(actions),
        stages=sorted({p["stage"] for p in provenance}),
        sources=provenance,
    )
    config["imitation"] = settings
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(
        f"{len(actions)} decisions | {len(settings['stages'])} stages | {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    offsets = torch.arange(model.context, device=device)
    with (directory / "metrics.jsonl").open("x") as log:
        for epoch in range(1, epochs + 1):
            stats = torch.zeros(3, device=device)
            for ids in torch.randperm(len(indices), device=device).split(settings["minibatch"]):
                window = indices[ids, None] + offsets
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    logits, values = model(frames[window], prev[window])
                ce = F.cross_entropy(logits, actions[ids])
                vf = F.smooth_l1_loss(values, returns[ids])
                loss = ce + 0.05 * vf
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                stats += torch.stack(
                    (
                        ce.detach() * len(ids),
                        vf.detach() * len(ids),
                        (logits.detach().argmax(-1) == actions[ids]).sum(),
                    )
                )
            ce, vf, acc = (stats / len(actions)).tolist()
            schedule.step()
            print(
                json.dumps(
                    dict(epoch=epoch, action_loss=ce, value_loss=vf, training_accuracy=acc),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
            if epoch % 10 == 0 or epoch == epochs:
                policy = dict(
                    model=model.state_dict(),
                    config=config,
                    iteration=epoch,
                    shape=shape,
                    actions=choices,
                    source="imitation",
                )
                save_atomic(policy, directory / f"policy-{epoch:06}.pt")
                print(
                    f"Epoch {epoch}: loss {ce:.5f}, value {vf:.4f}, training actions {acc:.2%}",
                    flush=True,
                )


def source_records(settings, env):
    if not settings.get("sources"):
        raise ValueError(
            "PPO replay requires a local imitation run with its training trajectories."
        )
    records = []
    for row in settings["sources"]:
        data = Path(row["path"]).read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Training trace has changed")
        record = json.loads(data)
        if row.get("opening") is not None:
            record["training_opening"] = row["opening"]
        spec = record.get("spec", record)
        if spec.get("config", env) != env or not record["success"] or spec["stage"] != row["stage"]:
            raise ValueError("Invalid replay buffer metadata")
        records.append(record)
    return records


def replay_loss(config, device):
    """Retain successful training examples while PPO explores all stages."""
    train = config["train"]
    count = train.get("replay_batch", 96)
    if count < 1 or train["replay_weight"] <= 0:
        raise ValueError("Expected positive replay weight and batch size")
    payload = Path(train["initialize"]).read_bytes()
    if sha256(payload).hexdigest() != train["initialize_sha256"]:
        raise ValueError("Invalid source of training demonstrations")
    cfg = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)["config"]
    examples = source_records(cfg["imitation"], config["env"])
    context = config["model"]["context"]
    frames, prev, actions, _, idx = dataset(
        config, examples, device, 5, cfg["imitation"].get("continuous")
    )
    offsets = torch.arange(context, device=device)
    print(f"Preserving {len(actions)} actions from {len(examples)} training episodes", flush=True)

    def sample(policy):
        ids = torch.randint(len(actions), (count,), device=device)
        window = idx[ids, None] + offsets
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = policy(frames[window], prev[window])
        return F.cross_entropy(logits, actions[ids])

    return sample
