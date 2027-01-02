"""Reinforcement learning, imitation and world-model training algorithms."""

from .aux import build_aux_loss, combine_aux_losses
from .ppg import PPGAlgorithm, build_optimizer
from .ppo import PPOAlgorithm

ALGORITHM_REGISTRY = {
    "ppo": PPOAlgorithm,
    "ppg": PPGAlgorithm,
}


def build_algorithm(model, algo_cfg, *, envs, horizon):
    """Instantiate a registered RL algorithm with rollout shape metadata."""
    name = algo_cfg.get("name", "ppo")
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm {name!r}")
    merged = {**algo_cfg, "envs": envs, "horizon": horizon}
    return ALGORITHM_REGISTRY[name](model, merged)


__all__ = [
    "ALGORITHM_REGISTRY",
    "PPGAlgorithm",
    "PPOAlgorithm",
    "build_algorithm",
    "build_aux_loss",
    "build_optimizer",
    "combine_aux_losses",
]
