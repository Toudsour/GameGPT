"""ROM resolution, grayscale preprocessing and train/dev/test opening splits."""

import os
from pathlib import Path

import numpy as np
import stable_retro as retro
from PIL import Image

ROM_SHA256 = "f61548fdf1670cffefcc4f0b7bdcdd9eaba0c226e3b74f8666071496988248de"
PROFILES = ("idle", "forward", "backward", "jump")
NATIVE_SIZE = (224, 240)
DEFAULT_SIZE = (56, 60)

# Screen-only runs use 20 extra idle frames (divisible by 4, preserving phase splits).
TRAIN_IDLE_FRAMES = 20


def resolve_rom_path(default):
    """Resolve the local NES ROM path, honoring GAMEGPT_ROM if set."""
    configured = os.environ.get("GAMEGPT_ROM")
    path = Path(configured or default).expanduser().resolve()
    if not configured and not path.is_file() and str(default).startswith("Games/"):
        fallback = Path("games/" + str(default)[len("Games/") :]).expanduser().resolve()
        if fallback.is_file():
            return fallback
    if not path.is_file():
        raise FileNotFoundError(f"Missing game at {path}. Set GAMEGPT_ROM to the local .nes file.")
    return path


def to_grayscale(rgb, native=False, size=DEFAULT_SIZE):
    image = Image.fromarray(rgb).convert("L")
    if native:
        if image.size != NATIVE_SIZE[::-1]:
            raise RuntimeError("Unexpected native video size")
        return np.asarray(image)
    return np.asarray(image.resize(size[::-1], Image.Resampling.BOX))


def resolve_image_shape(native, image_size):
    if native and image_size is not None:
        raise ValueError("Choose either native or image_size")
    if image_size is None:
        return NATIVE_SIZE if native else DEFAULT_SIZE
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(type(n) is not int or n < 1 for n in image_size)
    ):
        raise ValueError("image_size must contain positive height and width")
    return tuple(image_size)


def build_button_masks(actions):
    names = retro.get_system_info("Nes")["buttons"]
    return {a: np.array([b in a for b in names], np.uint8) for a in (*actions, ("START",))}


def _build_prefix(rng, profile, frames):
    release = 0
    if profile == "idle":
        buttons, hold = (), 0
    elif profile == "jump":
        buttons = (("A",), ("RIGHT", "A"), ("LEFT", "A"), ("RIGHT", "A", "B"))[rng.integers(4)]
        hold = int(rng.integers(4, 23))
        release = int(rng.integers(0, 12))
    else:
        buttons = ("RIGHT",) if profile == "forward" else ("LEFT",)
        if rng.integers(2):
            buttons += ("B",)
        hold = int(rng.integers(10, 48 if profile == "forward" else 33))
    return dict(profile=profile, frames=frames, hold=hold, release=release, buttons=buttons)


def eval_openings(split: str) -> list[dict]:
    """Return fixed opening prefixes for base, dev (phase 2) or test (phase 3)."""
    if split == "base":
        return [dict(profile="idle", frames=0, hold=0, release=0, buttons=())]
    phase = {"dev": 2, "test": 3}[split]
    rng = np.random.default_rng(12000 + phase)
    return [
        _build_prefix(rng, profile, 64 + 4 * i + phase) for i in range(32) for profile in PROFILES
    ]


def sample_training_opening(rng):
    if rng.random() < 0.1:
        return eval_openings("base")[0]
    frames = 64 + 4 * int(rng.integers(32)) + int(rng.integers(2))
    return _build_prefix(rng, PROFILES[rng.integers(4)], frames)


def sample_paired_openings(seed, count, base=False):
    """Sample paired training openings from phases 0 and 1, disjoint from dev/test."""
    if not 4 <= count <= 256 or count % 4:
        raise ValueError("Use 4 to 256 paired training starts in multiples of 4")
    rng = np.random.default_rng(seed)
    slots = [64 + 4 * i + j for i in range(32) for j in (0, 1)]
    chosen = rng.choice(slots, size=count // 4, replace=False)
    cases = [_build_prefix(rng, profile, int(t)) for t in chosen for profile in PROFILES]
    return (eval_openings("base") if base else []) + cases
