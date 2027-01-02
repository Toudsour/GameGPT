"""Action-conditioned grayscale frame delta prediction head and loss."""

import torch
import torch.nn.functional as F
from torch import nn


def weighted_frame_loss(prediction, change, alpha=5.0, *, mask=None):
    """Smooth-L1 frame delta loss emphasizing pixels that actually changed."""
    error = F.smooth_l1_loss(prediction.float(), change, reduction="none", beta=0.05)
    weighted = (1 + alpha * change.abs()) * error
    if mask is None:
        return weighted.mean()
    per_step = weighted.flatten(1).mean(1)
    return (per_step * mask).sum() / mask.sum().clamp_min(1)


class FrameHead(nn.Module):
    """Predict signed grayscale changes at each offset from the same observation."""

    def __init__(self, width, actions, offsets=(1,)):
        super().__init__()
        self.offsets = tuple(offsets)
        if not self.offsets or any(type(t) is not int or t < 1 for t in self.offsets):
            raise ValueError("Expected positive frame offsets")
        if tuple(sorted(set(self.offsets))) != self.offsets:
            raise ValueError("Frame offsets must be strictly increasing")
        self.action = nn.Embedding(actions, 32)
        self.condition = nn.Linear(width + 32, 32)
        self.spatial = nn.Sequential(nn.Conv2d(128, 32, 1), nn.GroupNorm(4, 32))
        self.decode = nn.Sequential(
            nn.Conv2d(32 + 4, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 4 * len(self.offsets), 3, padding=1),
            nn.PixelShuffle(2),
            nn.Tanh(),
        )

    def forward(self, hidden, spatial, current, actions):
        condition = self.condition(torch.cat((hidden, self.action(actions)), dim=-1))
        local = self.spatial(spatial) + condition[:, :, None, None]
        # A skip from the current image preserves edges lost in the strided CNN.
        height, width = current.shape[-2:]
        pixels = current[:, None].float() / 127.5 - 1
        patches = F.pixel_unshuffle(F.pad(pixels, (0, width % 2, 0, height % 2)), 2)
        features = F.interpolate(local, size=patches.shape[-2:], mode="nearest")
        return self.decode(torch.cat((features, patches), dim=1))[:, :, :height, :width]
