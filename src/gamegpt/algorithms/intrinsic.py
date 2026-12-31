"""Pixel-only intrinsic motivation bonuses. Inputs have shape (time, batch, H, W)."""

import torch
import torch.nn.functional as F
from torch import nn


def downsample_features(frames):
    """Apply a uniform 2x2 average pool over grayscale frames."""
    time_steps, batch, height, width = frames.shape
    pooled = F.avg_pool2d(frames.reshape(time_steps * batch, 1, height, width).float() / 255, 2)
    return pooled.reshape(time_steps, batch, -1)


def episodic_novelty(features, softness=0.003):
    """Causal episodic visual novelty measured against earlier frames in the same rollout."""
    x = features.transpose(0, 1).contiguous()
    dist = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").square() / x.size(-1)
    future_mask = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu()
    nearest = dist.masked_fill_(future_mask, torch.inf).amin(-1)[:, 1:].clamp_min(0.0)
    return (nearest / (nearest + softness)).transpose(0, 1).contiguous()


class RND(nn.Module):
    """Random Network Distillation: fixed random target with an online predictor."""

    def __init__(self, shape):
        super().__init__()
        size = (shape[0] // 2) * (shape[1] // 2)
        self.target = nn.Sequential(nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 128))
        self.predictor = nn.Sequential(
            nn.Linear(size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128)
        )
        self.target.requires_grad_(False)

    def prediction_error(self, x):
        x = (x - x.mean(-1, keepdim=True)) * 5
        return (self.predictor(x) - self.target(x)).square().mean(-1)

    def score_and_update(self, features, optimizer):
        x = features[1:].flatten(0, 1)
        with torch.no_grad():
            errors = self.prediction_error(x)
            scaled = (errors / errors.mean().clamp_min(1e-8)).clamp_max(5.0)
        for ids in torch.randperm(len(x), device=x.device).split(512):
            loss = self.prediction_error(x[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return scaled.reshape(features.size(0) - 1, features.size(1)), float(errors.mean())


class ForwardDynamics(nn.Module):
    """Predict next-frame feature delta with and without action conditioning."""

    def __init__(self, shape, actions):
        super().__init__()
        size = (shape[0] // 2) * (shape[1] // 2)
        self.encode = nn.Sequential(
            nn.Linear(size * 2, 384), nn.SiLU(), nn.Linear(384, 256), nn.SiLU()
        )
        self.control = nn.Embedding(actions, 32)
        self.active = nn.Sequential(nn.Linear(288, 384), nn.SiLU(), nn.Linear(384, size))
        self.passive = nn.Sequential(nn.Linear(256, 384), nn.SiLU(), nn.Linear(384, size))

    def prediction_errors(self, x, actions, delta_target):
        hidden = self.encode(x)
        active_pred = self.active(torch.cat((hidden, self.control(actions)), dim=-1))
        passive_pred = self.passive(hidden)
        return (
            (active_pred - delta_target).square().mean(-1),
            (passive_pred - delta_target).square().mean(-1),
        )

    def score_and_update(self, features, actions, novelty, optimizer, *, use_controllability):
        delta = features[1:] - features[:-1]
        previous = F.pad(delta[:-1], (0, 0, 0, 0, 1, 0))
        x = torch.cat((features[:-1] - 0.5, previous), -1).flatten(0, 1) * 4
        target = delta.flatten(0, 1) * 4
        with torch.no_grad():
            active_err, passive_err = self.prediction_errors(x, actions, target)
            surprise = active_err / (active_err + active_err.mean().clamp_min(1e-8))
            gain = (passive_err - active_err) / (passive_err + active_err + 1e-8)
            weight = 0.5 + surprise
            if use_controllability:
                weight = weight * (1 + gain).clamp(0.5, 1.5)
            bonus = novelty * weight.view_as(novelty)
        for idx in torch.randperm(len(x), device=x.device).split(512):
            a_err, p_err = self.prediction_errors(x[idx], actions[idx], target[idx])
            optimizer.zero_grad(set_to_none=True)
            (a_err + p_err).mean().backward()
            optimizer.step()
        return bonus, dict(
            forecast_mse=float(active_err.mean()),
            passive_mse=float(passive_err.mean()),
            control_gain=float(gain.mean()),
        )


class VisualGoalBank(nn.Module):
    """Self-generated visual milestone bank updated retrospectively after scoring."""

    def __init__(self, shape, capacity=512, per_session=16):
        super().__init__()
        self.per_session = per_session
        self.register_buffer("bank", torch.zeros(capacity, (shape[0] // 2) * (shape[1] // 2)))
        self.register_buffer("filled", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def score_and_store(self, features, novelty):
        time_steps, batch, dim = features.shape
        size = int(self.filled)
        bonus = novelty
        progress = torch.zeros_like(novelty)
        if size:
            dist = torch.cdist(
                features.reshape(-1, dim),
                self.bank[:size],
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            similarity = 1 / (1 + dist.square().reshape(time_steps, batch, size) / (dim * 0.003))
            progress = similarity.cummax(dim=0).values.diff(dim=0).mean(-1)
            bonus = novelty * (0.75 + 0.5 * progress / (progress + progress.mean().clamp_min(1e-8)))
        mass = novelty.T.cumsum(-1)
        chosen = mass[:, -1].topk(max(1, batch // 8)).indices
        chosen = chosen[mass[chosen, -1] > 0]
        if len(chosen):
            quantiles = torch.linspace(
                1 / self.per_session, 1, self.per_session, device=features.device
            )
            indices = torch.searchsorted(
                mass[chosen], mass[chosen, -1, None] * quantiles
            ).clamp_max(time_steps - 2)
            goals = features[1 + indices, chosen[:, None]].reshape(-1, dim)[: len(self.bank)]
            self.bank.copy_(torch.cat((goals, self.bank))[: len(self.bank)])
            self.filled.fill_(min(len(self.bank), size + len(goals)))
        return bonus, dict(goal_count=size, goal_gain=float(progress.sum(0).mean()))
