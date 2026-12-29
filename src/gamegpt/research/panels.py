"""Greedy evaluation on independent consoles. Retain aggregate results only."""

from collections import Counter
from time import monotonic

import numpy as np

from ..envs.mario import STAGES
from ..envs.pool import Pool


class BatchActor:
    """Recompute only ready histories. A CUDA graph avoids a launch per layer."""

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


def _run(pool, actor, cases, campaign):
    """Each independent lane owns one stage. Campaign lanes start at the title."""
    n = pool.count
    limit = len(STAGES) if campaign else 1
    stride = n if campaign else 1
    index = list(range(n)) if campaign else [0] * n
    scores = np.full((len(cases), 1 if campaign else n), -1, dtype=np.int16)
    depths = [0] * n
    obs = np.zeros((n, *pool.shape), dtype=np.uint8)
    pending = {}
    steps = 0

    def request(i, command, arg):
        pool.send(i, command, arg)
        pending[i] = command

    def begin(i):
        depths[i] = 0
        if index[i] < len(cases):
            request(i, "campaign" if campaign else "begin", cases[index[i]])

    for i in range(n):
        begin(i)
    while pending:
        ready = np.zeros(n, dtype=bool)
        reset = np.zeros(n, dtype=bool)
        # Give the batch a short time to fill, but let other lanes play through cutscenes.
        deadline = monotonic() + 0.002
        while pending:
            replies = pool.ready(
                pending, None if not ready.any() else max(0, deadline - monotonic())
            )
            if not replies:
                break
            for i, result in replies:
                command = pending.pop(i)
                if command in ("begin", "campaign"):
                    obs[i], _ = result
                    reset[i] = True
                elif command == "next":
                    obs[i] = result
                else:
                    obs[i], _, terminal, timeout, info = result
                    if terminal or timeout:
                        depths[i] += int(info["success"])
                        if info["success"] and depths[i] < limit:
                            request(i, "next", None)
                        else:
                            scores[index[i], 0 if campaign else i] = depths[i]
                            index[i] += stride
                            begin(i)
                        continue
                ready[i] = True
            if ready.sum() >= max(1, n * 3 // 4) or (ready.any() and monotonic() >= deadline):
                break
        if ready.any():
            moves = actor.act(obs, ready, reset)
            for i in np.flatnonzero(ready):
                request(int(i), "trial", moves[i])
                steps += 1
    if np.any(scores < 0):
        raise RuntimeError("Incomplete evaluation")
    return scores, steps


def panel(model, pool, cases, device, *, campaign=False, graph=True):
    import torch

    if not cases or model.actions != pool.actions:
        raise ValueError("Need matched controls and non-empty panel")
    with torch.inference_mode():
        model.eval()
        actor = BatchActor(model, pool.shape, pool.count, device, graph)
        return _run(pool, actor, cases, campaign)


def summarize(scores, campaign):
    """Last row holds the original start, excluded from development and test rates."""
    if len(scores) < 2:
        raise ValueError("Expected separate original and held-out starts")
    held = scores[:-1]
    result = dict(base=int(scores[-1].sum()), cases=len(held))
    if campaign:
        result.update(
            wins=int((held == len(STAGES)).sum()),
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


def new_pool(env, campaign=False, workers=8):
    cfg = dict(env, monitor_only=True)
    if campaign:
        return Pool(dict(cfg, continuous=True), workers)
    return Pool(cfg, len(STAGES), stages=STAGES)
