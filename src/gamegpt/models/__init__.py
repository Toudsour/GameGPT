"""Model architectures and registry for visual causal policies and world models."""

from .agent import Agent, CausalBlock, History, PatchEncoder, joint_logits, reduce_gray
from .world_model import FrameHead, weighted_frame_loss

MODEL_REGISTRY = {
    "agent": Agent,
}


def build_model(shape, actions, model_cfg):
    """Instantiate a registered policy architecture from a declarative model config."""
    kwargs = dict(model_cfg)
    model_type = kwargs.pop("type", "agent")
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type {model_type!r}")
    return MODEL_REGISTRY[model_type](shape, actions, **kwargs)


__all__ = [
    "Agent",
    "CausalBlock",
    "FrameHead",
    "History",
    "MODEL_REGISTRY",
    "PatchEncoder",
    "build_model",
    "joint_logits",
    "reduce_gray",
    "weighted_frame_loss",
]
