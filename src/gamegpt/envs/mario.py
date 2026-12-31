"""NES Super Mario Bros. adapters: full scored environment and pixel-only screen."""

from collections.abc import Callable
from hashlib import sha256

import gymnasium as gym
import numpy as np
import stable_retro as retro

from .controls import ACTIONS, action_layout
from .openings import (
    DEFAULT_SIZE,
    PROFILES,
    ROM_SHA256,
    TRAIN_IDLE_FRAMES,
    build_button_masks,
    eval_openings,
    resolve_image_shape,
    resolve_rom_path,
    sample_training_opening,
    to_grayscale,
)

__all__ = [
    "ACTIONS",
    "DEFAULT_LIMITS",
    "MarioEnv",
    "PROFILES",
    "PixelMarioEnv",
    "STAGES",
    "eval_openings",
    "is_stage_completed",
    "stage_indices",
    "stage_number",
]

STAGES = tuple(f"{world}-{level}" for world in range(1, 9) for level in range(1, 5))
DEFAULT_LIMITS = {"max_steps": 600, "stall_steps": 64}


def stage_indices(stage):
    """Translate the displayed stage to zero-based engine indices before START."""
    if stage not in STAGES:
        raise ValueError(f"Invalid NES stage {stage!r}, expected 1-1 through 8-4")
    world, level = (int(part) - 1 for part in stage.split("-"))
    # In these worlds the second stage has a separate entrance area.
    area = level + int(world in (0, 1, 3, 6) and level >= 2)
    return world, level, area


def stage_number(ram):
    return ram[0x75F], ram[0x75C]


def _select_stage(data, stage):
    for address, value in zip((0x75F, 0x75C, 0x760), stage_indices(stage), strict=True):
        data.memory.assign(address, "|u1", value)


def is_stage_completed(stage, ram):
    """Only a transition to the next stage or the final victory sequence counts."""
    if stage == (7, 3):
        return stage_number(ram) == stage and ram[0x770] == 2 and ram[0x772] >= 4
    world, level = stage
    expected = (world, level + 1) if level < 3 else (world + 1, 0)
    return stage_number(ram) == expected


class PixelMarioEnv:
    """Isolated pixel-only interface with no RAM reader, rewards or terminal flags."""

    observation_space = gym.spaces.Box(0, 255, DEFAULT_SIZE, dtype=np.uint8)

    def __init__(
        self, rom, repeat=6, native=False, controls=None, down_button=False, image_size=None
    ):
        self.actions = action_layout(down_button, controls)
        self.action_space = gym.spaces.Discrete(len(self.actions))
        path = resolve_rom_path(rom)
        if sha256(path.read_bytes()).hexdigest() != ROM_SHA256:
            raise ValueError("Unsupported ROM revision")
        if repeat < 1:
            raise ValueError("Action repeat must be positive")
        self.rom = str(path)
        self.repeat = repeat
        self.native = native
        self.image_size = resolve_image_shape(native, image_size)
        self.observation_space = gym.spaces.Box(0, 255, self.image_size, dtype=np.uint8)
        self.masks = build_button_masks(self.actions)
        self.core = None

    def _press(self, buttons, count):
        self.core.set_button_mask(self.masks[buttons], 0)
        for _ in range(count):
            self.core.step()

    def _pixels(self):
        return to_grayscale(self.core.get_screen(), self.native, self.image_size)

    def reset(self, *, seed=None, options=None):
        extra = TRAIN_IDLE_FRAMES if options is None else 0
        if options is None:
            options = sample_training_opening(np.random.default_rng(seed))
        self.close()
        self.core = retro.RetroEmulator(self.rom)
        # Fixed controller sequence without polling RAM.
        self._press((), 40)
        self._press(("START",), 4)
        self._press((), 152 + extra + options["frames"] - options["hold"] - options["release"])
        self._press(tuple(options["buttons"]), options["hold"])
        self._press((), options["release"])
        return self._pixels(), {}

    def step_frame(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action {action}")
        self._press(self.actions[action], self.repeat)
        return self._pixels()

    def close(self):
        self.core = None


class MarioEnv(gym.Env):
    """One life starting at the first controllable frame of a selected stage."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}
    render_mode = "rgb_array"
    action_space = gym.spaces.Discrete(len(ACTIONS))
    observation_space = gym.spaces.Box(0, 255, DEFAULT_SIZE, dtype=np.uint8)

    def __init__(
        self,
        rom,
        repeat=6,
        max_steps=DEFAULT_LIMITS["max_steps"],
        stall_steps=DEFAULT_LIMITS["stall_steps"],
        progress_reward=0.006,
        time_cost=0.001,
        death_cost=0.5,
        success_reward=2.0,
        stage="1-1",
        monitor_only=False,
        native=False,
        down_button=False,
        continuous=False,
        controls=None,
        image_size=None,
    ):
        if continuous and stage != "1-1":
            raise ValueError("A continuous run always starts from the title at 1-1")
        self.continuous = continuous
        self.started = False
        world, level, _ = stage_indices(stage)
        self.stage = world, level
        path = resolve_rom_path(rom)
        if sha256(path.read_bytes()).hexdigest() != ROM_SHA256:
            raise ValueError("Unrecognized ROM. This adapter expects the World revision in README.")
        self.repeat, self.max_steps, self.stall_steps = repeat, max_steps, stall_steps
        self.progress_reward, self.time_cost = progress_reward, time_cost
        self.monitor_only = monitor_only
        self.native = native
        self.image_size = resolve_image_shape(native, image_size)
        self.observation_space = gym.spaces.Box(0, 255, self.image_size, dtype=np.uint8)
        self.death_cost, self.success_reward = death_cost, success_reward
        if min(repeat, max_steps, stall_steps) <= 0:
            raise ValueError("Action repeat and episode limits must be positive")
        self.on_frame: Callable | None = None
        self.actions = action_layout(down_button, controls)
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.masks = build_button_masks(self.actions)
        self.core = retro.RetroEmulator(str(path))
        self.data = retro.data.GameData()
        self.core.configure_data(self.data)
        self._press((), 40)
        if stage != "1-1":
            _select_stage(self.data, stage)
        self._press(("START",), 4)
        for _ in range(1200):
            self._press((), 1)
            ram = self._ram()
            if ram[0x770] == 1 and ram[0x772] == 3 and ram[14] == 8:
                break
        else:
            raise RuntimeError("The game did not reach a controllable start.")
        if stage_number(ram) != self.stage or ram[0x75A] != 2 or ram[0x756] != 0:
            raise RuntimeError(f"Unexpected stage or player state at the start of {stage}")
        if not continuous:
            self.idle = [self.core.get_state()]
            for _ in range(191):
                self._press((), 1)
                self.idle.append(self.core.get_state())
        self.lives = ram[0x75A]

    def _press(self, buttons, count):
        self.core.set_button_mask(self.masks[buttons], 0)
        for _ in range(count):
            self.core.step()
            if self.on_frame is not None:
                self.on_frame(self.render())

    def _ram(self):
        blocks = self.data.memory.blocks
        return blocks[0] + blocks[1024]

    def render(self):
        return self.core.get_screen()

    def _pixels(self):
        return to_grayscale(self.render(), self.native, self.image_size)

    @staticmethod
    def _progress(ram):
        page = ram[0x6D]
        return ((page if page < 128 else page - 256) << 8) + ram[0x86]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            options = sample_training_opening(self.np_random)
        lead = options["frames"] - options["hold"] - options["release"]
        if self.continuous:
            if self.started:
                raise RuntimeError("Create a fresh emulator for each continuous attempt")
            self.started = True
            self._press((), lead)
        else:
            self.core.set_state(self.idle[lead])
        # Refresh the video buffer after a native save-state load.
        self._press((), 1)
        self._press(tuple(options["buttons"]), options["hold"])
        self._press((), options["release"])
        ram = self._ram()
        if stage_number(ram) != self.stage or ram[0x75A] != self.lives or ram[14] in (6, 11):
            raise RuntimeError(f"Invalid start for {self.stage} after {options}")
        self.best = self._progress(ram)
        self.steps = self.stall = 0
        info = {
            "progress": self.best,
            "stage": f"{ram[0x75F] + 1}-{ram[0x75C] + 1}",
            "world": ram[0x75F] + 1,
            "level": ram[0x75C] + 1,
        }
        if self.native or self.image_size != DEFAULT_SIZE:
            info["reference_hash"] = sha256(to_grayscale(self.render())).hexdigest()
        return self._pixels(), info

    def continue_stage(self):
        """Wait for control after an actual clear without reloading or writing RAM."""
        if not self.continuous or not self.started or self.stage == (7, 3):
            raise RuntimeError("No next stage in this session")
        for _ in range(1200):
            ram = self._ram()
            if (
                not is_stage_completed(self.stage, ram)
                or ram[0x75A] < self.lives
                or ram[0x75A] == 255
            ):
                raise RuntimeError("Expected an uninterrupted stage transition")
            if ram[0x770] == 1 and ram[0x772] == 3 and ram[14] == 8:
                break
            self._press((), 1)
        else:
            raise RuntimeError("Next stage did not return control")
        self._press((), 1)
        ram = self._ram()
        self.stage = stage_number(ram)
        self.lives = ram[0x75A]
        self.steps = self.stall = 0
        self.best = self._progress(ram)
        return self._pixels()

    def step(self, action):
        result = self.advance(action)
        return self._pixels(), *result

    def step_with_first_frame(self, action):
        """Capture the first native frame while preserving the regular step result."""
        if self.on_frame is not None:
            raise RuntimeError("Frame capture is already in use")
        first = None

        def capture(rgb):
            nonlocal first
            first = to_grayscale(rgb, self.native, self.image_size)
            self.on_frame = None

        self.on_frame = capture
        try:
            result = self.step(action)
        finally:
            self.on_frame = None
        return first, result

    def frame_pair(self, action):
        """Collect the first and last frames of one uninterrupted action repeat."""
        first, (last, _, done, timeout, _) = self.step_with_first_frame(action)
        if done or timeout:
            return None
        return first, last

    def frame_branches(self, action, alternative):
        """Probe another control locally, then advance only the main trajectory."""
        if action == alternative:
            raise ValueError("A branch needs two distinct actions")
        state = self.snapshot()
        try:
            other = self.frame_pair(alternative)
        finally:
            self.restore(state)
        main = self.frame_pair(action)
        return None if main is None else (main, other)

    def advance(self, action):
        """Compute reward and termination without rendering an unused observation."""
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action {action}")
        self._press(self.actions[action], self.repeat)
        self.steps += 1
        ram = self._ram()
        progress = self._progress(ram)
        finishing = ram[14] in (4, 5) or ram[0x770] == 2
        if finishing:
            for _ in range(500):
                self._press((), 6)
                ram = self._ram()
                if is_stage_completed(self.stage, ram) or ram[0x75A] < self.lives:
                    break
            if is_stage_completed(self.stage, ram) and self.stage != (7, 3):
                self._press((), 100)
                ram = self._ram()
        dead = ram[14] in (6, 11) or ram[0x75A] < self.lives or ram[0x75A] == 255
        won = not dead and is_stage_completed(self.stage, ram)
        gain = max(0, progress - self.best) if not dead else 0
        self.stall = 0 if gain else self.stall + 1
        self.best += gain
        reason = None
        if won:
            reason = "success"
        elif dead:
            reason = "death"
        elif self.stall >= self.stall_steps:
            reason = "stalled"
        elif self.steps >= self.max_steps:
            reason = "timeout"
        reward = 0.0 if self.monitor_only else self._compute_reward(gain, reason)
        info = dict(
            progress=self.best,
            success=won,
            reason=reason,
            steps=self.steps,
            world=ram[0x75F] + 1,
            level=ram[0x75C] + 1,
            lives=ram[0x75A] + 1,
        )
        return float(reward), won or dead or reason == "stalled", reason == "timeout", info

    def _compute_reward(self, gain, reason):
        reward = min(gain, 4 * self.repeat) * self.progress_reward - self.time_cost
        if reason == "success":
            reward += self.success_reward
        elif reason in ("death", "stalled"):
            reward -= self.death_cost
        return reward

    def snapshot(self):
        return (
            self.core.get_state(),
            self.steps,
            self.stall,
            self.best,
            self.np_random.bit_generator.state,
        )

    def restore(self, state):
        core, self.steps, self.stall, self.best, rng = state
        self.core.set_state(core)
        self.np_random.bit_generator.state = rng

    def close(self):
        self.core = self.data = None
