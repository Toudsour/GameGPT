"""Configuration loading, validation and model architecture presets."""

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


def load_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    for section in ("env", "model", "train"):
        if not isinstance(config, dict) or not isinstance(config.get(section), dict):
            raise ValueError(f"Missing {section} mapping")
    train = config["train"]
    for group, keys in (
        ("train", ("envs", "horizon", "updates", "minibatch", "epochs", "save_every")),
        ("model", ("context", "width", "layers", "heads")),
    ):
        for key in keys:
            value = config[group].get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{group}.{key} must be a positive integer")
    for key in ("gamma", "gae_lambda"):
        if not 0 <= train[key] <= 1:
            raise ValueError(f"train.{key} must be in [0, 1]")
    if config["model"]["width"] % config["model"]["heads"]:
        raise ValueError("model.width must be divisible by heads")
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
