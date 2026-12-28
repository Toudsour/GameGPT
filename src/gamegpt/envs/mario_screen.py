"""A controller and display only. This interface has no scoring or memory reader."""

import os
from hashlib import sha256
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_retro as retro
from PIL import Image

ROM_SHA256 = "f61548fdf1670cffefcc4f0b7bdcdd9eaba0c226e3b74f8666071496988248de"
# Symmetric directions, each with every combination of the two face buttons.
ACTIONS = tuple(
    tuple(b for b in (direction, *buttons) if b)
    for direction in ("", "RIGHT", "LEFT")
    for buttons in ((), ("A",), ("B",), ("A", "B"))
)
PROFILES = ("idle", "forward", "backward", "jump")
NATIVE = (224, 240)
REFERENCE = (56, 60)


def rom_path(default):
    """Keep the game outside the checkout when GAMEGPT_ROM is set."""
    path = Path(os.environ.get("GAMEGPT_ROM") or default).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing game at {path}. Set GAMEGPT_ROM to the local .nes file.")
    return path


def grayscale(rgb, native=False):
    image = Image.fromarray(rgb).convert("L")
    if native:
        if image.size != NATIVE[::-1]:
            raise RuntimeError("Unexpected native video size")
        return np.asarray(image)
    return np.asarray(image.resize(REFERENCE[::-1], Image.Resampling.BOX))


def start_cases(split: str) -> list[dict]:
    if split == "base":
        return [dict(profile="idle", frames=0, hold=0, release=0, buttons=())]
    phase = {"dev": 2, "test": 3}[split]
    rng = np.random.default_rng(12000 + phase)
    return [_prefix(rng, p, 64 + 4 * i + phase) for i in range(32) for p in PROFILES]


def _prefix(rng, profile, frames):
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


def training_start(rng):
    if rng.random() < 0.1:
        return start_cases("base")[0]
    frames = 64 + 4 * int(rng.integers(32)) + int(rng.integers(2))
    return _prefix(rng, PROFILES[rng.integers(4)], frames)


# The original screen-only runs used 20 extra idle frames. Preserve the same
# training distribution on resume. The offset is divisible by four, so the
# training phases (0, 1) remain disjoint from development (2) and test (3).
TRAIN_IDLE_FRAMES = 20


class Screen:
    """Start a fresh console, apply a predetermined prefix and return only pixels."""

    action_space = gym.spaces.Discrete(len(ACTIONS))
    observation_space = gym.spaces.Box(0, 255, (56, 60), dtype=np.uint8)

    def __init__(self, rom, repeat=6, native=False):
        path = rom_path(rom)
        if sha256(path.read_bytes()).hexdigest() != ROM_SHA256:
            raise ValueError("Unsupported ROM revision")
        if repeat < 1:
            raise ValueError("Action repeat must be positive")
        self.rom = str(path)
        self.repeat = repeat
        self.native = native
        if native:
            self.observation_space = gym.spaces.Box(0, 255, NATIVE, dtype=np.uint8)
        names = retro.get_system_info("Nes")["buttons"]
        self.masks = {
            a: np.array([b in a for b in names], np.uint8) for a in (*ACTIONS, ("START",))
        }
        self.core = None

    def _press(self, buttons, count):
        self.core.set_button_mask(self.masks[buttons], 0)
        for _ in range(count):
            self.core.step()

    def _pixels(self):
        return grayscale(self.core.get_screen(), self.native)

    def _enter(self):
        self._press(("START",), 4)
        return 152

    def reset(self, *, seed=None, options=None):
        extra = TRAIN_IDLE_FRAMES if options is None else 0
        if options is None:
            options = training_start(np.random.default_rng(seed))
        self.close()
        self.core = retro.RetroEmulator(self.rom)
        # Fixed controller sequence. No polling the game for a start or terminal event.
        self._press((), 40)
        wait = self._enter()
        self._press((), wait + extra + options["frames"] - options["hold"] - options["release"])
        self._press(tuple(options["buttons"]), options["hold"])
        self._press((), options["release"])
        return self._pixels(), {}

    def frame(self, action):
        self._press(ACTIONS[action], self.repeat)
        return self._pixels()

    def close(self):
        self.core = None
