"""Replay verified demonstrations into contiguous causal context windows."""

import multiprocessing as mp
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ..envs import make_env
from ..envs.controls import layout_for, remap_controls
from ..envs.mario import STAGES
from .demos import load_demos

if TYPE_CHECKING:
    from torch import Tensor


def pack_trajectories(episodes, context, gamma, device):
    """Pack trajectories into contiguous tensors with independent left padding."""
    import torch

    images, previous, labels, returns, indices = [], [], [], [], []
    cursor = 0
    for frames, actions, rewards in episodes:
        length = len(frames)
        if not length or length != len(actions) or length != len(rewards):
            raise ValueError("Empty or inconsistent trajectory")
        images.append(np.pad(frames, ((context - 1, 0), (0, 0), (0, 0))))
        previous.append(np.concatenate((np.full(context - 1, -2, np.int64), [-1], actions[:-1])))
        labels.append(actions)
        target = np.empty(length, np.float32)
        carry = 0.0
        for i in reversed(range(length)):
            carry = float(rewards[i]) + gamma * carry
            target[i] = carry
        returns.append(target)
        indices.append(np.arange(cursor, cursor + length))
        cursor += length + context - 1
    return tuple(
        torch.as_tensor(np.concatenate(values), device=device)
        for values in (images, previous, labels, returns, indices)
    )


def render_demo(task, *, capture_frames=False):
    cfg, row = task
    row.validate()
    campaign = row.stage == "campaign"
    settings = dict(cfg, continuous=True) if campaign else dict(cfg, stage=row.stage)
    if settings.get("monitor_only"):
        raise ValueError("Training data require rewards and complete transitions")
    with make_env(settings) as game:
        obs, _ = game.reset(options=row.start)
        frames = np.empty((len(row.moves), *obs.shape), np.uint8)
        if capture_frames:
            future = np.zeros((len(row.moves), 2, *obs.shape), np.uint8)
            valid = np.zeros(len(row.moves), bool)
        rewards = np.empty(len(row.moves), np.float32)
        passed = 0
        expected = len(STAGES) if campaign else 1
        for i, action in enumerate(row.moves):
            frames[i] = obs
            if capture_frames:
                first, transition = game.step_with_first_frame(action)
            else:
                transition = game.step(action)
            obs, rewards[i], done, timeout, info = transition
            if timeout or (done and not info["success"]):
                raise ValueError(f"Failed replay of {row.stage}: {info['reason']}")
            if capture_frames and not done:
                future[i, 0], future[i, 1] = first, obs
                valid[i] = True
            if done:
                passed += 1
                if passed < expected:
                    obs = game.continue_stage()
                elif i + 1 != len(row.moves):
                    raise ValueError("Trailing actions after completion")
    if passed != expected:
        raise ValueError("Incomplete demonstration")
    episode = frames, np.asarray(row.moves, dtype=np.int64), rewards
    return (episode, future, valid) if capture_frames else episode


@dataclass
class FrameTargets:
    """Future grayscale targets indexed by decision ID."""

    images: "Tensor"
    valid: "Tensor"
    offsets: tuple[int, int]


def _unpack_targets(episodes, images, masks):
    for episode, future, valid in episodes:
        images.append(future)
        masks.append(valid)
        yield episode


@dataclass
class TrajectoryCorpus:
    """Shared pixels, action labels and discounted returns for verified trajectories."""

    frames: "Tensor"
    previous: "Tensor"
    actions: "Tensor"
    returns: "Tensor"
    starts: "Tensor"
    source_controls: tuple
    lengths: list[int]
    base: list[bool]
    max_context: int
    targets: FrameTargets | None = None

    @classmethod
    def from_archive(
        cls,
        path,
        device,
        *,
        size=(56, 60),
        workers=12,
        context=32,
        gamma=0.99,
        capture_frames=False,
    ):
        rows, spec = load_demos(path)
        return cls.render(
            rows,
            spec["env"],
            device,
            size=size,
            workers=workers,
            context=context,
            gamma=gamma,
            capture_frames=capture_frames,
        )

    @classmethod
    def render(
        cls,
        rows,
        env_config,
        device,
        *,
        size=(56, 60),
        workers=12,
        context=32,
        gamma=0.99,
        capture_frames=False,
    ):
        import torch

        env_config = dict(env_config, image_size=list(size))
        tasks = [(env_config, row) for row in rows]
        lengths = [len(row.moves) for row in rows]
        with mp.get_context("spawn").Pool(workers) as pool:
            episodes = pool.imap(partial(render_demo, capture_frames=capture_frames), tasks)
            if capture_frames:
                images, masks = [], []
                episodes = _unpack_targets(episodes, images, masks)
            arrays = pack_trajectories(episodes, context, gamma, device)
        targets = None
        if capture_frames:
            targets = FrameTargets(
                torch.as_tensor(np.concatenate(images), device=device),
                torch.as_tensor(np.concatenate(masks), device=device),
                (1, env_config["repeat"]),
            )
        return cls(
            *arrays,
            layout_for(env_config),
            lengths,
            [not row.start["frames"] for row in rows],
            context,
            targets,
        )

    def build_windows(self, target_controls, context):
        import torch

        if not 1 <= context <= self.max_context:
            raise ValueError("Context exceeds stored left padding")
        device = self.actions.device
        # Negative indices preserve start (-1) and left padding (-2).
        table = torch.tensor(
            [*remap_controls(self.source_controls, target_controls), -2, -1], device=device
        )
        return ContextWindows(self, context, table[self.previous], table[self.actions])


class ContextWindows:
    """View into a TrajectoryCorpus with a specific context length and action layout."""

    def __init__(self, corpus, context, previous, labels):
        import torch

        self.corpus = corpus
        self.ends = corpus.starts + (corpus.max_context - 1)
        self.previous = previous
        self.labels = labels
        self.context = context
        self.offsets = torch.arange(1 - context, 1, device=labels.device)
        self.valid = torch.nonzero(labels != -100).flatten()

    def sample(self, count, generator):
        import torch

        idx = torch.randint(
            len(self.valid), (count,), generator=generator, device=self.labels.device
        )
        return self.at(self.valid[idx])

    def at(self, indices):
        positions = self.ends[indices, None] + self.offsets
        return self.corpus.frames[positions], self.previous[positions], self.labels[indices]

    def chunks(self, chunk_size, *, base_only=False, with_ids=False):
        """Partition each trajectory into fixed-length chunks without crossing boundaries."""
        import torch

        heads = []
        sizes = []
        offset = 0
        for size, is_base in zip(self.corpus.lengths, self.corpus.base, strict=True):
            if is_base or not base_only:
                heads.extend(range(offset, offset + size, chunk_size))
                sizes.extend(range(size, 0, -chunk_size))
            offset += size
        device = self.labels.device
        start = torch.tensor(heads, device=device)
        lengths = torch.tensor(sizes, device=device)
        offsets = torch.arange(chunk_size, device=device)
        ids = start[:, None] + offsets
        mask = offsets < lengths[:, None]
        ids = ids.masked_fill(~mask, 0)
        positions = self.ends[start, None] + torch.arange(
            1 - self.context, chunk_size, device=device
        )
        positions.masked_fill_(positions >= len(self.previous), 0)
        result = positions, self.labels[ids].masked_fill(~mask, -100), self.corpus.returns[ids]
        return (*result, ids) if with_ids else result


def make_demo_replay(windows, batch_size, seed):
    """Sample demonstration action labels with an independent RNG stream."""
    import torch
    import torch.nn.functional as F

    rng = torch.Generator(device=windows.labels.device).manual_seed(seed)

    def replay_loss(model):
        frames, prev, labels = windows.sample(batch_size, rng)
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
            logits, _ = model(frames, prev)
        return F.cross_entropy(logits, labels)

    return replay_loss
