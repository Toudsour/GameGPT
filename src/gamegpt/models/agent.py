"""Visual causal Transformer agent. One token per decision (frame + previous control)."""

import torch
import torch.nn.functional as F
from torch import nn

from .world_model import FrameHead


def reduce_gray(frames, shape):
    """Integer-area grayscale resampling matching PIL BOX two-pass rounding."""
    height, width = frames.shape[-2:]
    if (height, width) == tuple(shape):
        return frames
    if height % shape[0] or width % shape[1]:
        raise ValueError(f"Expected an integer reduction from {(height, width)} to {shape}")
    kh, kw = height // shape[0], width // shape[1]
    x = frames.reshape(-1, 1, height, width).float()
    x = F.avg_pool2d(x, (1, kw)).add_(0.5).floor_()
    x = F.avg_pool2d(x, (kh, 1)).add_(0.5).floor_()
    return x.to(torch.uint8).reshape(*frames.shape[:-2], *shape)


class CausalBlock(nn.Module):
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
    categorical distributions so PPO clips the likelihood ratio only once.
    """
    horizontal, vertical, button_a, button_b = logits.split((3, 3, 2, 2), dim=-1)
    scores = (
        horizontal[..., :, None, None, None]
        + vertical[..., None, :, None, None]
        + button_a[..., None, None, :, None]
        + button_b[..., None, None, None, :]
    )
    return scores.flatten(-4)


class PatchEncoder(nn.Module):
    """Spatial ViT encoder within each frame. Temporal attention remains causal."""

    def __init__(self, size, width, grid):
        super().__init__()
        patch_h, patch_w = ((n + g - 1) // g for n, g in zip(size, grid, strict=True))
        self.pad = (0, patch_w * grid[1] - size[1], 0, patch_h * grid[0] - size[0])
        tokens = grid[0] * grid[1]
        dim = 112
        self.patch = nn.Conv2d(1, dim, (patch_h, patch_w), stride=(patch_h, patch_w))
        self.position = nn.Parameter(torch.empty(1, tokens, dim))
        nn.init.normal_(self.position, std=0.1)
        self.layers = nn.Sequential(*(CausalBlock(dim, 4, causal=False) for _ in range(2)))
        self.readout = nn.Sequential(
            nn.LayerNorm(dim), nn.Flatten(), nn.Linear(tokens * dim, width), nn.LayerNorm(width)
        )

    def forward(self, x):
        patches = self.patch(F.pad(x, self.pad)).flatten(2).transpose(1, 2)
        return self.readout(self.layers(patches + self.position))


def _build_cnn(input_size, width, visual_grid):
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
        world_model=None,
        frame_offsets=None,
    ):
        super().__init__()
        self.context = context
        self.actions = actions
        self.input_size = tuple(input_size or shape)
        if encoder == "cnn":
            self.vision = _build_cnn(self.input_size, width, visual_grid)
        elif encoder == "vit":
            self.vision = PatchEncoder(self.input_size, width, visual_grid or (7, 8))
        else:
            raise ValueError(f"Unknown visual encoder {encoder!r}")
        if factorized and actions != 36:
            raise ValueError("Factorized actions require 36 joint controls")
        self.factorized = factorized
        self.control = nn.Embedding(actions + 1, width)
        self.position = nn.Parameter(torch.empty(1, context, width))
        self.blocks = nn.Sequential(*(CausalBlock(width, heads) for _ in range(layers)))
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
        self.frame_head = None
        offsets = self._resolve_world_model_offsets(world_model, frame_offsets)
        if offsets is not None:
            self.add_frame_head(offsets)

    @staticmethod
    def _resolve_world_model_offsets(world_model, frame_offsets):
        if world_model is not None and frame_offsets is not None:
            raise ValueError("Specify either world_model or frame_offsets, not both")
        if frame_offsets is not None:
            return tuple(frame_offsets)
        if not world_model:
            return None
        if world_model is True:
            return (1,)
        if isinstance(world_model, dict):
            if not world_model.get("enabled", True):
                return None
            return tuple(world_model.get("offsets", (1,)))
        raise ValueError("world_model must be a bool or mapping with optional offsets")

    def add_frame_head(self, offsets):
        if not isinstance(self.vision, nn.Sequential):
            raise ValueError("Frame prediction requires the CNN encoder")
        if self.frame_head is not None:
            raise ValueError("A frame prediction head is already attached")
        self.frame_head = FrameHead(self.position.size(-1), self.actions, offsets).to(self.position)

    def encode(self, frames, previous, *, return_map=False):
        # -1 marks a start, -2 marks left padding. Never feed the current action.
        frames = reduce_gray(frames, self.input_size)
        batch, length, height, width = frames.shape
        x = frames.reshape(batch * length, 1, height, width).float() / 127.5 - 1
        if return_map:
            # The last three layers pool/flatten, project and normalize. Keep the
            # existing Sequential indices so saved checkpoints load strictly.
            if not isinstance(self.vision, nn.Sequential):
                raise ValueError("Spatial features require the CNN encoder")
            maps = self.vision[:-3](x)
            z = self.vision[-3:](maps)
        else:
            z = self.vision(x)
        z = z.reshape(batch, length, -1)
        z = z + self.control((previous + 1).clamp_min(0))
        tokens = z.masked_fill((previous == -2).unsqueeze(-1), 0.0)
        if return_map:
            return tokens, maps[length - 1 :: length]
        return tokens

    def policy_features(self, tokens):
        x = self.blocks(tokens + self.position[:, : tokens.size(1)])
        return self.norm(x[:, -1])

    def heads(self, hidden):
        logits = self.policy(hidden).float()
        if self.factorized:
            logits = joint_logits(logits)
        return logits, self.value(hidden).squeeze(-1).float()

    def decide(self, tokens):
        return self.heads(self.policy_features(tokens))

    def predict_change(self, frames, previous, actions):
        """Return normalized deltas [batch, (choices), offset, height, width]."""
        if self.frame_head is None:
            raise ValueError("This agent has no frame prediction head")
        if actions.ndim not in (1, 2) or actions.size(0) != frames.size(0):
            raise ValueError("Expected one action or a list of choices per history")
        tokens, spatial = self.encode(frames, previous, return_map=True)
        current = reduce_gray(frames[:, -1], self.input_size)
        hidden = self.policy_features(tokens)
        if actions.ndim == 1:
            return self.frame_head(hidden, spatial, current, actions)
        # All alternatives share exactly the same pre-action CNN and attention pass.
        shared = (x.repeat_interleave(actions.size(1), dim=0) for x in (hidden, spatial, current))
        return self.frame_head(*shared, actions.flatten()).unflatten(0, actions.shape)

    def act(self, frames, previous, *, deterministic=False, generator=None):
        """Standard policy sampling interface returning (action, logp, value)."""
        logits, value = self.forward(frames, previous)
        if deterministic:
            action = logits.argmax(-1)
        else:
            noise = torch.empty_like(logits).exponential_(generator=generator)
            action = (logits - noise.log()).argmax(-1)
        logp = logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
        return action, logp, value

    def forward(self, frames, previous, *, actions=None):
        """Return (logits, value), or (logits, value, pred_delta) when training with world_model."""
        if actions is None:
            return self.decide(self.encode(frames, previous))
        if self.frame_head is None:
            raise ValueError("This agent has no frame prediction head")
        tokens, spatial = self.encode(frames, previous, return_map=True)
        hidden = self.policy_features(tokens)
        logits, value = self.heads(hidden)
        current = reduce_gray(frames[:, -1], self.input_size)
        prediction = self.frame_head(hidden, spatial, current, actions)
        return logits, value, prediction


class History:
    """Fixed sliding window shared by training, evaluation and playback."""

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
