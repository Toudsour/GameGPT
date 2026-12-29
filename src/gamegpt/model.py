"""Visual autoregressive policy. One token per decision (frame + previous control)."""

import torch
import torch.nn.functional as F
from torch import nn


def reduce_gray(frames, shape):
    """Integer-area grayscale resampling with the same two rounding passes as PIL BOX."""
    h, w = frames.shape[-2:]
    if (h, w) == tuple(shape):
        return frames
    if h % shape[0] or w % shape[1]:
        raise ValueError(f"Expected an integer reduction from {(h, w)} to {shape}")
    kh, kw = h // shape[0], w // shape[1]
    x = frames.reshape(-1, 1, h, w).float()
    x = F.avg_pool2d(x, (1, kw)).add_(0.5).floor_()
    x = F.avg_pool2d(x, (kh, 1)).add_(0.5).floor_()
    return x.to(torch.uint8).reshape(*frames.shape[:-2], *shape)


class Block(nn.Module):
    def __init__(self, width, heads, *, causal=True):
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.proj(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x)


def joint_logits(logits):
    """Exact independent MultiDiscrete distribution in the full36 action order.

    Summing raw scores before a joint softmax gives the product of the four
    categorical distributions. PPO thus clips the likelihood ratio only once.
    """
    h, v, a, b = logits.split((3, 3, 2, 2), dim=-1)
    scores = (
        h[..., :, None, None, None]
        + v[..., None, :, None, None]
        + a[..., None, None, :, None]
        + b[..., None, None, None, :]
    )
    return scores.flatten(-4)


class PatchEncoder(nn.Module):
    """Spatial attention within each image. Temporal attention remains causal."""

    def __init__(self, size, width, grid):
        super().__init__()
        ph, pw = ((n + g - 1) // g for n, g in zip(size, grid, strict=True))
        self.pad = (0, pw * grid[1] - size[1], 0, ph * grid[0] - size[0])
        tokens = grid[0] * grid[1]
        dim = 112
        self.patch = nn.Conv2d(1, dim, (ph, pw), stride=(ph, pw))
        self.position = nn.Parameter(torch.empty(1, tokens, dim))
        nn.init.normal_(self.position, std=0.1)
        self.layers = nn.Sequential(*(Block(dim, 4, causal=False) for _ in range(2)))
        self.readout = nn.Sequential(
            nn.LayerNorm(dim), nn.Flatten(), nn.Linear(tokens * dim, width), nn.LayerNorm(width)
        )

    def forward(self, x):
        patches = self.patch(F.pad(x, self.pad)).flatten(2).transpose(1, 2)
        return self.readout(self.layers(patches + self.position))


def _cnn(input_size, width, visual_grid):
    height, image_width = input_size
    grid = ((height + 7) // 8, (image_width + 7) // 8)
    output_grid = tuple(visual_grid or grid)
    features = output_grid[0] * output_grid[1] * 128
    # Hold the visual projection size constant when changing the input resolution.
    flatten = (
        nn.Flatten()
        if grid == output_grid
        else nn.Sequential(nn.AdaptiveAvgPool2d(output_grid), nn.Flatten())
    )
    return nn.Sequential(
        nn.Conv2d(1, 24, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(24, 48, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(48, 64, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(64, 128, 3, 1, 1),
        nn.SiLU(),
        flatten,
        nn.Linear(features, width),
        nn.LayerNorm(width),
    )


class Agent(nn.Module):
    def __init__(
        self,
        shape,
        actions,
        context,
        width,
        layers,
        heads,
        input_size=None,
        visual_grid=None,
        encoder="cnn",
        factorized=False,
    ):
        super().__init__()
        self.context = context
        self.actions = actions
        self.input_size = tuple(input_size or shape)
        if encoder == "cnn":
            self.vision = _cnn(self.input_size, width, visual_grid)
        elif encoder == "vit":
            self.vision = PatchEncoder(self.input_size, width, visual_grid or (7, 8))
        else:
            raise ValueError(f"Unknown visual encoder {encoder!r}")
        if factorized and actions != 36:
            raise ValueError("Factorized actions require 36 joint controls")
        self.factorized = factorized
        self.control = nn.Embedding(actions + 1, width)
        self.position = nn.Parameter(torch.empty(1, context, width))
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.policy = nn.Linear(width, 10 if factorized else actions)
        self.value = nn.Linear(width, 1)
        for layer in self.vision.children():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.position, std=0.1)
        nn.init.normal_(self.control.weight, std=0.15)
        nn.init.orthogonal_(self.policy.weight, gain=0.01)
        nn.init.zeros_(self.policy.bias)
        nn.init.orthogonal_(self.value.weight, gain=0.1)
        nn.init.zeros_(self.value.bias)

    def encode(self, frames, previous):
        # -1 marks a start, -2 marks left padding. Never feed the current action.
        frames = reduce_gray(frames, self.input_size)
        batch, length, height, width = frames.shape
        x = frames.reshape(batch * length, 1, height, width).float() / 127.5 - 1
        z = self.vision(x).reshape(batch, length, -1)
        z = z + self.control((previous + 1).clamp_min(0))
        return z.masked_fill((previous == -2).unsqueeze(-1), 0.0)

    def policy_features(self, tokens):
        x = self.blocks(tokens + self.position[:, : tokens.size(1)])
        return self.norm(x[:, -1])

    def decide(self, tokens):
        x = self.policy_features(tokens)
        logits = self.policy(x).float()
        if self.factorized:
            logits = joint_logits(logits)
        return logits, self.value(x).squeeze(-1).float()

    def forward(self, frames, previous):
        return self.decide(self.encode(frames, previous))


class History:
    """Fixed window shared by training, evaluation and playback."""

    def __init__(self, initial, context, device):
        self.frames = torch.zeros(
            len(initial), context, *initial.shape[1:], device=device, dtype=torch.uint8
        )
        self.previous = torch.full((len(initial), context), -2, device=device, dtype=torch.long)
        self.frames[:, -1] = torch.as_tensor(initial, device=device)
        self.previous[:, -1] = -1

    def advance(self, obs, action, done):
        self.frames = self.frames.roll(-1, 1)
        self.previous = self.previous.roll(-1, 1)
        self.frames.masked_fill_(done[:, None, None, None], 0)
        self.previous.masked_fill_(done[:, None], -2)
        self.frames[:, -1] = torch.as_tensor(obs, device=self.frames.device)
        self.previous[:, -1] = torch.where(done, -1, action)
