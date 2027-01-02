"""Frozen-policy inference and atomic checkpoint I/O."""

import hashlib
import io
from pathlib import Path

import torch

from ..envs.controls import validate_interface
from ..models import build_model


def save_checkpoint(data, path):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


class WindowPolicy:
    """Cache per-frame embeddings and recompute causal attention on the sliding window."""

    def __init__(self, model, count, device):
        self.model = model
        self.previous = torch.full((count, 1), -1, device=device, dtype=torch.long)
        self.tokens = torch.zeros(count, model.context, model.position.size(-1), device=device)

    @torch.inference_mode()
    def act(self, frames):
        images = torch.as_tensor(frames, device=self.previous.device)
        latest = self.model.encode(images[:, None], self.previous)
        self.tokens = torch.cat((self.tokens[:, 1:], latest), dim=1)
        logits, _ = self.model.decide(self.tokens)
        self.previous = self.choose(logits)
        return self.previous[:, 0].tolist()


class GreedyPolicy(WindowPolicy):
    def choose(self, logits):
        return logits.argmax(-1, keepdim=True)


class SampledPolicy(WindowPolicy):
    """Draw one action per decision from policy logits using a fixed generator."""

    def __init__(self, model, count, device, generator):
        super().__init__(model, count, device)
        self.generator = generator

    def choose(self, logits):
        noise = torch.empty_like(logits).exponential_(generator=self.generator)
        return (logits - noise.log()).argmax(-1, keepdim=True)


def load_policy(checkpoint, device):
    payload = Path(checkpoint).read_bytes()
    data = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    validate_interface(data["config"]["env"], data["actions"], data["config"]["model"])
    model = build_model(data["shape"], data["actions"], data["config"]["model"])
    model.load_state_dict(data["model"])
    cfg = data["config"]
    model.training_stages = cfg.get("imitation", cfg.get("train", {})).get("stages")
    model.to(device).eval()
    env_config = cfg["env"].copy()
    if data.get("source") == "pixels":
        env_config["monitor_only"] = True
    return model, env_config, hashlib.sha256(payload).hexdigest()
