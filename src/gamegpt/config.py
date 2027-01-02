"""Unified configuration loading, normalization, validation and architecture presets."""

import copy
from pathlib import Path

import yaml

MODEL_PRESETS = {
    "cnn": {},
    "forecast": {},
    "joint": {},
    "factor": {"factorized": True},
    **{f"h{n}": {"context": n} for n in (1, 4, 16, 32)},
    "medium": {"width": 384, "layers": 7, "heads": 6},
    "large": {"width": 640, "layers": 9, "heads": 10},
    "high": {"visual_grid": [7, 8]},
    "vit": {"encoder": "vit"},
    "vit-high": {"encoder": "vit"},
}

ALGO_KEYS = (
    "optimizer",
    "weight_decay",
    "learning_rate",
    "gamma",
    "gae_lambda",
    "clip",
    "target_kl",
    "entropy",
    "value_weight",
    "grad_clip",
    "epochs",
    "minibatch",
    "chunk_size",
    "phase_interval",
    "aux_epochs",
    "clone_weight",
    "replay_weight",
    "replay_batch",
    "world_model_weight",
)


def normalize_config(raw: dict) -> dict:
    """Normalize configs into the canonical {env, reward, model, algorithm, train, eval} layout.

    Also accepts legacy checkpoints whose hyperparameters live under `train` or `intrinsic`.
    """
    cfg = copy.deepcopy(raw)
    if "reward" not in cfg:
        if "intrinsic" in cfg:
            intrinsic = cfg.pop("intrinsic")
            cfg["reward"] = {
                "type": intrinsic["method"],
                "pixels_only": True,
                **{k: v for k, v in intrinsic.items() if k != "method"},
            }
        else:
            cfg["reward"] = {"type": "extrinsic"}
    train = cfg.get("train", {})
    if "algorithm" not in cfg:
        algo = {"name": train.pop("algorithm", "ppo")}
        for key in ALGO_KEYS:
            if key in train:
                algo[key] = train.pop(key)
        cfg["algorithm"] = algo
    else:
        cfg["algorithm"].setdefault("name", "ppo")
    cfg.setdefault("eval", {"every": 0, "cases": 8})
    cfg.setdefault("aux_losses", [])
    return cfg


def load_config(path: Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Configuration file must be a YAML mapping")
    config = normalize_config(raw)
    for section in ("env", "reward", "model", "algorithm", "train"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing {section} mapping")
    algo = config["algorithm"]
    train = config["train"]
    for group, keys in (
        ("train", ("envs", "horizon", "updates", "save_every")),
        ("algorithm", ("minibatch", "epochs")),
        ("model", ("context", "width", "layers", "heads")),
    ):
        for key in keys:
            value = config[group].get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{group}.{key} must be a positive integer")
    for key in ("gamma", "gae_lambda"):
        if not 0 <= algo[key] <= 1:
            raise ValueError(f"algorithm.{key} must be in [0, 1]")
    if config["model"]["width"] % config["model"]["heads"]:
        raise ValueError("model.width must be divisible by heads")
    if train.get("eval_every", 0) < 0 or config["eval"].get("every", 0) < 0:
        raise ValueError("eval.every must be nonnegative")
    return config


def apply_preset(config: dict, name: str) -> dict:
    cfg = copy.deepcopy(config)
    cfg["model"].update(MODEL_PRESETS[name])
    if name == "forecast":
        cfg["model"]["frame_offsets"] = [1, cfg["env"]["repeat"]]
    if name in ("factor", "joint"):
        cfg["env"]["controls"] = "full36"
    if name in ("high", "vit-high"):
        cfg["env"]["image_size"] = [112, 120]
    for key in ("initialize", "initialize_sha256"):
        cfg["train"].pop(key, None)
    return cfg
