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
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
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
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x)


class Agent(nn.Module):
    def __init__(
        self, shape, actions, context, width, layers, heads, input_size=None, visual_grid=None
    ):
        super().__init__()
        self.context = context
        self.actions = actions
        self.input_size = tuple(input_size or shape)
        height, image_width = self.input_size
        grid = ((height + 7) // 8, (image_width + 7) // 8)
        output_grid = tuple(visual_grid or grid)
        features = output_grid[0] * output_grid[1] * 128
        # Hold the visual projection size constant when changing the input resolution.
        flatten = (
            nn.Flatten()
            if grid == output_grid
            else nn.Sequential(nn.AdaptiveAvgPool2d(output_grid), nn.Flatten())
        )
        self.vision = nn.Sequential(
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
        self.control = nn.Embedding(actions + 1, width)
        self.position = nn.Parameter(torch.empty(1, context, width))
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.policy = nn.Linear(width, actions)
        self.value = nn.Linear(width, 1)
        for layer in self.vision:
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

    def decide(self, tokens):
        x = self.blocks(tokens + self.position[:, : tokens.size(1)])
        x = self.norm(x[:, -1])
        return self.policy(x).float(), self.value(x).squeeze(-1).float()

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
