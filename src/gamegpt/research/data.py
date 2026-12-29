"""Render only verified training trajectories, keeping images in process memory."""

import multiprocessing as mp
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..envs import make
from ..envs.controls import layout_for, remap
from ..envs.mario import STAGES
from .demos import read_demos

if TYPE_CHECKING:
    from torch import Tensor


def render_demo(task):
    cfg, row = task
    row.validate()
    campaign = row.stage == "campaign"
    settings = dict(cfg, continuous=True) if campaign else dict(cfg, stage=row.stage)
    if settings.get("fast_finish") or settings.get("monitor_only"):
        raise ValueError("Training data require rewards and complete transitions")
    with make(settings) as game:
        obs, _ = game.reset(options=row.start)
        frames = np.empty((len(row.moves), *obs.shape), np.uint8)
        rewards = np.empty(len(row.moves), np.float32)
        passed = 0
        expected = len(STAGES) if campaign else 1
        for i, action in enumerate(row.moves):
            frames[i] = obs
            obs, rewards[i], done, timeout, info = game.step(action)
            if timeout or (done and not info["success"]):
                raise ValueError(f"Failed replay of {row.stage}: {info['reason']}")
            if done:
                passed += 1
                if passed < expected:
                    obs = game.continue_stage()
                elif i + 1 != len(row.moves):
                    raise ValueError("Trailing actions after completion")
    if passed != expected:
        raise ValueError("Incomplete demonstration")
    return frames, np.asarray(row.moves, dtype=np.int64), rewards


def unique_suffixes(episodes, context, lengths):
    """Thin identical tails only for action cloning, which ignores return targets.

    All trajectories have already played to their real terminal event. Keep
    every window that still overlaps a changed pixel, previous action or start
    marker. Two routes may differ by a leading hold, so align from the end.
    """
    reference = None
    for frames, moves, rewards in episodes:
        n = len(moves)
        overlap = 0 if reference is None else min(len(reference[1]), n)
        if overlap and np.array_equal(reference[1][-overlap:], moves[-overlap:]):
            changed = np.flatnonzero(
                np.any(frames[-overlap:] != reference[0][-overlap:], axis=(1, 2))
            )
            # For unequal lengths the first aligned tokens have different history.
            edge = context if len(reference[1]) != n else 1
            last = max(edge, int(changed[-1]) + context) if len(changed) else edge
            n = min(n, n - overlap + last)
            if n == len(moves):
                reference = (frames, moves)
        else:
            reference = (frames, moves)
        lengths.append(n)
        yield frames[:n], moves[:n], rewards[:n]


@dataclass
class Corpus:
    """Shared pixels, labels and offsets. Labels always follow the current observation."""

    frames: "Tensor"
    previous: "Tensor"
    actions: "Tensor"
    returns: "Tensor"
    starts: "Tensor"
    source: tuple
    lengths: list[int]
    skips: list[int]
    base: list[bool]
    max_context: int

    @classmethod
    def read(cls, path, device, *, size=(56, 60), workers=12, context=32, gamma=0.99):
        rows, spec = read_demos(path)
        return cls.render(
            rows, spec["env"], device, size=size, workers=workers, context=context, gamma=gamma
        )

    @classmethod
    def render(
        cls,
        rows,
        env,
        device,
        *,
        size=(56, 60),
        workers=12,
        context=32,
        gamma=0.99,
        thin_for_bc=False,
    ):
        from ..training.imitate import pack

        env = dict(env, image_size=list(size))
        tasks = [(env, r) for r in rows]
        lengths = [] if thin_for_bc else [len(r.moves) for r in rows]
        if thin_for_bc and any(r.skip >= 0 for r in rows):
            raise ValueError("Perturbed examples need the complete trajectory")
        with mp.get_context("spawn").Pool(workers) as pool:
            episodes = pool.imap(render_demo, tasks)
            if thin_for_bc:
                episodes = unique_suffixes(episodes, context, lengths)
            arrays = pack(episodes, context, gamma, device)
        return cls(
            *arrays,
            layout_for(env),
            lengths,
            [r.skip for r in rows],
            [not r.start["frames"] for r in rows],
            context,
        )

    def windows(self, target, context):
        import torch

        if not 1 <= context <= self.max_context:
            raise ValueError("Context exceeds stored left padding")
        device = self.actions.device
        # Negative indices of the table preserve start (-1) and padding (-2).
        table = torch.tensor([*remap(self.source, target), -2, -1], device=device)
        labels = table[self.actions]
        cursor = 0
        for n, skip in zip(self.lengths, self.skips, strict=True):
            if skip >= 0:
                labels[cursor + skip] = -100
            cursor += n
        return Windows(self, context, table[self.previous], labels)


class Windows:
    def __init__(self, corpus, context, previous, labels):
        import torch

        self.corpus = corpus
        # imitate.pack returns the LEFT edge for its maximum context. Every
        # shorter window must share the same right edge, the image before label t.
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

    def after_deviation(self, length):
        """Restrict sampling to responses after an intervention, never the forced label."""
        import torch

        chosen = []
        offset = 0
        for size, skip in zip(self.corpus.lengths, self.corpus.skips, strict=True):
            if skip < 0 or skip + 1 >= size or length < 1:
                raise ValueError("A forced move must be followed by a response")
            chosen.extend(range(offset + skip + 1, offset + min(size, skip + 1 + length)))
            offset += size
        self.valid = torch.as_tensor(chosen, device=self.labels.device)

    def at(self, labels):
        indices = self.ends[labels, None] + self.offsets
        return self.corpus.frames[indices], self.previous[indices], self.labels[labels]

    def chunks(self, chunk, *, base_only=False):
        """Pad the last short chunk instead of crossing a trajectory boundary."""
        import torch

        heads = []
        sizes = []
        offset = 0
        for size, base in zip(self.corpus.lengths, self.corpus.base, strict=True):
            if base or not base_only:
                heads.extend(range(offset, offset + size, chunk))
                sizes.extend(range(size, 0, -chunk))
            offset += size
        device = self.labels.device
        start = torch.tensor(heads, device=device)
        lengths = torch.tensor(sizes, device=device)
        offsets = torch.arange(chunk, device=device)
        ids = start[:, None] + offsets
        mask = offsets < lengths[:, None]
        # Invalid final tokens are never attended by a valid prediction.
        ids = ids.masked_fill(~mask, 0)
        frames = self.ends[start, None] + torch.arange(1 - self.context, chunk, device=device)
        frames.masked_fill_(frames >= len(self.previous), 0)
        return frames, self.labels[ids].masked_fill(~mask, -100), self.corpus.returns[ids]


def replay_sampler(clean, recovery, count, seed):
    """The same number of labels per gradient with or without perturbations."""
    import torch
    import torch.nn.functional as F

    rng = torch.Generator(device=clean.labels.device).manual_seed(seed)

    def replay(model):
        if recovery is None:
            frames, prev, labels = clean.sample(count, rng)
        else:
            left = clean.sample(count - count // 2, rng)
            right = recovery.sample(count // 2, rng)
            frames, prev, labels = (torch.cat(pair) for pair in zip(left, right, strict=True))
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
            logits, _ = model(frames, prev)
        return F.cross_entropy(logits, labels)

    return replay
