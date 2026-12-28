"""Image-only bonuses. Inputs have shape (time, batch, height, width)."""

import torch
import torch.nn.functional as F
from torch import nn


def features(frames):
    """Same low-pass filter on the entire image, independent of screen layout."""
    t, b, h, w = frames.shape
    pooled = F.avg_pool2d(frames.reshape(t * b, 1, h, w).float() / 255, 2)
    return pooled.reshape(t, b, -1)


def coverage(images, softness=0.003):
    """Causal visual novelty. No observation from another session is used."""
    x = images.transpose(0, 1).contiguous()
    # Direct differences keep identical frames at zero even under reduced-precision matmul.
    dist = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").square() / x.size(-1)
    future = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu()
    nearest = dist.masked_fill_(future, torch.inf).amin(-1)[:, 1:]
    nearest = nearest.clamp_min(0.0)
    return (nearest / (nearest + softness)).transpose(0, 1).contiguous()


class Distillation(nn.Module):
    """Fixed random targets with an independent predictor updated after scoring."""

    def __init__(self, shape):
        super().__init__()
        size = (shape[0] // 2) * (shape[1] // 2)
        self.target = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 128))
        self.predictor = nn.Sequential(
            nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128)
        )
        self.target.requires_grad_(False)

    def error(self, x):
        x = (x - x.mean(-1, keepdim=True)) * 5
        return (self.predictor(x) - self.target(x)).square().mean(-1)

    def score_then_fit(self, images, optimizer):
        x = images[1:].flatten(0, 1)
        with torch.no_grad():
            errors = self.error(x)
            scaled = (errors / errors.mean().clamp_min(1e-8)).clamp_max(5.0)
        for ids in torch.randperm(len(x), device=x.device).split(512):
            loss = self.error(x[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return scaled.reshape(images.size(0) - 1, images.size(1)), float(errors.mean())


class Dynamics(nn.Module):
    """Predict the visual change with and without the chosen action, from two frames."""

    def __init__(self, shape, actions):
        super().__init__()
        size = (shape[0] // 2) * (shape[1] // 2)
        self.encode = nn.Sequential(
            nn.Linear(size * 2, 384), nn.SiLU(), nn.Linear(384, 256), nn.SiLU()
        )
        self.control = nn.Embedding(actions, 32)
        self.active = nn.Sequential(nn.Linear(288, 384), nn.SiLU(), nn.Linear(384, size))
        self.passive = nn.Sequential(nn.Linear(256, 384), nn.SiLU(), nn.Linear(384, size))

    def errors(self, x, actions, change):
        hidden = self.encode(x)
        prediction = self.active(torch.cat((hidden, self.control(actions)), dim=-1))
        baseline = self.passive(hidden)
        return (prediction - change).square().mean(-1), (baseline - change).square().mean(-1)

    def score_then_fit(self, images, actions, novelty, optimizer, control):
        delta = images[1:] - images[:-1]
        previous = F.pad(delta[:-1], (0, 0, 0, 0, 1, 0))
        x = torch.cat((images[:-1] - 0.5, previous), -1).flatten(0, 1) * 4
        target = delta.flatten(0, 1) * 4
        with torch.no_grad():
            active, passive = self.errors(x, actions, target)
            surprise = active / (active + active.mean().clamp_min(1e-8))
            gain = (passive - active) / (passive + active + 1e-8)
            # Only trust prediction-error differences that are large relative to both errors.
            weight = 0.5 + surprise
            if control:
                weight = weight * (1 + gain).clamp(0.5, 1.5)
            bonus = novelty * weight.view_as(novelty)
        for idx in torch.randperm(len(x), device=x.device).split(512):
            a, b = self.errors(x[idx], actions[idx], target[idx])
            optimizer.zero_grad(set_to_none=True)
            (a + b).mean().backward()
            optimizer.step()
        return bonus, dict(
            forecast_mse=float(active.mean()),
            passive_mse=float(passive.mean()),
            control_gain=float(gain.mean()),
        )


class VisualGoals(nn.Module):
    """Self-generated image goals. Only past batches may influence the current bonus."""

    def __init__(self, shape, capacity=512, per_session=16):
        super().__init__()
        self.per_session = per_session
        self.register_buffer("bank", torch.zeros(capacity, (shape[0] // 2) * (shape[1] // 2)))
        self.register_buffer("filled", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def score_then_store(self, images, novelty):
        t, b, d = images.shape
        size = int(self.filled)
        bonus = novelty
        progress = torch.zeros_like(novelty)
        if size:
            dist = torch.cdist(
                images.reshape(-1, d), self.bank[:size], compute_mode="donot_use_mm_for_euclid_dist"
            )
            similarity = 1 / (1 + dist.square().reshape(t, b, size) / (d * 0.003))
            # Each goal only pays credit for a new best match in this session.
            progress = similarity.cummax(dim=0).values.diff(dim=0).mean(-1)
            bonus = novelty * (0.75 + 0.5 * progress / (progress + progress.mean().clamp_min(1e-8)))
        # Retrospectively nominate reached observations, spaced by cumulative novelty.
        # Both the ranking and the milestones use pixels only. No actions are replayed.
        mass = novelty.T.cumsum(-1)
        chosen = mass[:, -1].topk(max(1, b // 8)).indices
        chosen = chosen[mass[chosen, -1] > 0]
        if len(chosen):
            quantiles = torch.linspace(
                1 / self.per_session, 1, self.per_session, device=images.device
            )
            indices = torch.searchsorted(
                mass[chosen], mass[chosen, -1, None] * quantiles
            ).clamp_max(t - 2)
            goals = images[1 + indices, chosen[:, None]].reshape(-1, d)[: len(self.bank)]
            self.bank.copy_(torch.cat((goals, self.bank))[: len(self.bank)])
            self.filled.fill_(min(len(self.bank), size + len(goals)))
        return bonus, dict(goal_count=size, goal_gain=float(progress.sum(0).mean()))
