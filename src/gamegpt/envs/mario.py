"""Local NES adapter. Only this module knows the controller and RAM layout."""

from collections.abc import Callable
from hashlib import sha256

import gymnasium as gym
import numpy as np
import stable_retro as retro

from .mario_screen import ACTIONS, NATIVE, ROM_SHA256, Screen, grayscale, rom_path, training_start
from .mario_screen import PROFILES as PROFILES
from .mario_screen import start_cases as start_cases

STAGES = tuple(f"{world}-{level}" for world in range(1, 9) for level in range(1, 5))
LIMITS = {"max_steps": 600, "stall_steps": 64}


def action_layout(down_button=False):
    """Optional control ablation with the same action head on every level."""
    if not down_button:
        return ACTIONS
    return tuple(("DOWN",) if keys == ("B",) else keys for keys in ACTIONS)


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


class ValidationScreen(Screen):
    """Set the destination at the title, then run on a fixed clock with no RAM reads."""

    def __init__(self, validation_stage, **kwargs):
        if validation_stage not in ("1-2", "1-3", "1-4"):
            raise ValueError("Only the declared development levels can be used to tune models")
        self.validation_stage = validation_stage
        super().__init__(**kwargs)

    def _enter(self):
        self.selector = retro.data.GameData()
        self.core.configure_data(self.selector)
        _select_stage(self.selector, self.validation_stage)
        self._press(("START",), 4)
        return 528 if self.validation_stage == "1-2" else 152

    def close(self):
        super().close()
        self.selector = None


def completed(stage, ram):
    """Only a transition to the next stage or the final victory sequence counts."""
    if stage == (7, 3):
        return stage_number(ram) == stage and ram[0x770] == 2 and ram[0x772] >= 4
    world, level = stage
    expected = (world, level + 1) if level < 3 else (world + 1, 0)
    return stage_number(ram) == expected


def below_playfield(ram):
    """A fall during normal control, excluding pipes, level changes and victory scenes."""
    return (
        ram[0x770] == 1
        and ram[0x772] == 3
        and ram[14] == 8
        and 2 <= ram[0xB5] < 128
        and 0 < ram[0x9F] < 128
    )


class Env(gym.Env):
    """One life, starting at the first controllable frame of a selected stage."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}
    render_mode = "rgb_array"
    action_space = gym.spaces.Discrete(len(ACTIONS))
    observation_space = gym.spaces.Box(0, 255, (56, 60), dtype=np.uint8)

    def __init__(
        self,
        rom,
        repeat=6,
        max_steps=LIMITS["max_steps"],
        stall_steps=LIMITS["stall_steps"],
        progress_reward=0.006,
        time_cost=0.001,
        death_cost=0.5,
        success_reward=2.0,
        stage="1-1",
        monitor_only=False,
        native=False,
        fast_finish=False,
        stop_on_fall=False,
        down_button=False,
        continuous=False,
    ):
        if continuous and stage != "1-1":
            raise ValueError("A continuous run always starts from the title at 1-1")
        self.continuous = continuous
        self.started = False
        world, level, _ = stage_indices(stage)
        self.stage = world, level
        path = rom_path(rom)
        if sha256(path.read_bytes()).hexdigest() != ROM_SHA256:
            raise ValueError("Unrecognized ROM. This adapter expects the World revision in README.")
        self.repeat, self.max_steps, self.stall_steps = repeat, max_steps, stall_steps
        self.progress_reward, self.time_cost = progress_reward, time_cost
        self.monitor_only = monitor_only
        self.fast_finish = fast_finish
        self.stop_on_fall = stop_on_fall
        if monitor_only and (fast_finish or stop_on_fall):
            raise ValueError("Evaluation must verify the complete transition")
        self.native = native
        if native:
            self.observation_space = gym.spaces.Box(0, 255, NATIVE, dtype=np.uint8)
        self.death_cost, self.success_reward = death_cost, success_reward
        if min(repeat, max_steps, stall_steps) <= 0:
            raise ValueError("Action repeat and episode limits must be positive")
        self.on_frame: Callable | None = None
        self.actions = action_layout(down_button)
        names = retro.get_system_info("Nes")["buttons"]
        self.masks = {
            action: np.array([b in action for b in names], np.uint8)
            for action in (*self.actions, ("START",))
        }
        self.core = retro.RetroEmulator(str(path))
        self.data = retro.data.GameData()
        self.core.configure_data(self.data)
        self._press((), 40)
        if stage != "1-1":
            # Only select the destination before starting. Let the game initialize
            # the area, player, enemies and any introductory pipe sequence.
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
        # Cache only the no-input lead-in. Every policy starts at the beginning.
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
        return grayscale(self.render(), self.native)

    @staticmethod
    def _progress(ram):
        # A page just before the origin is -1, not 255 pages of progress.
        page = ram[0x6D]
        return ((page if page < 128 else page - 256) << 8) + ram[0x86]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is None:
            options = training_start(self.np_random)
        lead = options["frames"] - options["hold"] - options["release"]
        if self.continuous:
            if self.started:
                raise RuntimeError("Create a fresh emulator for each continuous attempt")
            self.started = True
            self._press((), lead)
        else:
            self.core.set_state(self.idle[lead])
        # One common frame refreshes the video buffer after a native save-state load.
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
        if self.native:
            info["reference_hash"] = sha256(grayscale(self.render())).hexdigest()
        return self._pixels(), info

    def continue_stage(self):
        """Wait for control after an actual clear. No reload and no writes to game memory."""
        if not self.continuous or not self.started or self.stage == (7, 3):
            raise RuntimeError("No next stage in this session")
        for _ in range(1200):
            ram = self._ram()
            if not completed(self.stage, ram) or ram[0x75A] < self.lives or ram[0x75A] == 255:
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

    def advance(self, action):
        """Reward and terminal check, without rendering an unused observation."""
        if not self.action_space.contains(action):
            raise ValueError(f"Unknown action {action}")
        self._press(self.actions[action], self.repeat)
        self.steps += 1
        ram = self._ram()
        progress = self._progress(ram)
        # Advancing through automatic end sequences never counts as a policy action.
        finishing = ram[14] in (4, 5) or ram[0x770] == 2
        if finishing and not self.fast_finish:
            for _ in range(500):
                self._press((), 6)
                ram = self._ram()
                if completed(self.stage, ram) or ram[0x75A] < self.lives:
                    break
            if completed(self.stage, ram) and self.stage != (7, 3):
                # Let the next stage title become visible and confirm the life count.
                self._press((), 100)
                ram = self._ram()
        dead = ram[14] in (6, 11) or ram[0x75A] < self.lives or ram[0x75A] == 255
        if self.stop_on_fall and below_playfield(ram):
            dead = True
        # Training can reward the start of the automatic flagpole/castle animation.
        # This option is never saved in an inference environment.
        won = not dead and (completed(self.stage, ram) or (self.fast_finish and finishing))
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
        reward = 0.0 if self.monitor_only else self._legacy_reward(gain, reason)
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

    def _legacy_reward(self, gain, reason):
        """Reproduction of the previous supervised-by-state baseline only."""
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
