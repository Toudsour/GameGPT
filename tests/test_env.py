"""Mario environment protocol, snapshots, frame-branch probes and transitions."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from gamegpt.config import load_config
from gamegpt.envs import make_env, mario
from gamegpt.envs.controls import ACTIONS, action_layout
from gamegpt.envs.openings import PROFILES, eval_openings, sample_paired_openings, to_grayscale


def test_disjoint_protocol():
    dev, test = eval_openings("dev"), eval_openings("test")
    assert test == eval_openings("test")
    assert {c["frames"] for c in dev}.isdisjoint(c["frames"] for c in test)
    for phase, split in [(2, dev), (3, test)]:
        assert len(split) == 128
        for profile in PROFILES:
            assert len([c for c in split if c["profile"] == profile]) == 32
        for case in split:
            assert case["frames"] % 4 == phase
            assert case["frames"] >= case["hold"] + case["release"]
            assert case["buttons"] in ACTIONS


def test_training_openings_respect_split_and_retain_all_profiles():
    train = sample_paired_openings(401, 256, base=True)
    assert train[0] == eval_openings("base")[0]
    assert len(train) == 257
    assert train == sample_paired_openings(401, 256, base=True)
    assert len({c["frames"] for c in train}) == 65
    assert all(c["frames"] % 4 in (0, 1) for c in train)
    assert all(c["hold"] + c["release"] <= c["frames"] for c in train)
    for i in range(1, 257, 4):
        assert [c["profile"] for c in train[i : i + 4]] == list(PROFILES)
    with pytest.raises(ValueError):
        sample_paired_openings(501, 13)


def test_down_control_layout_and_stage_coordinates():
    standard = action_layout()
    down = action_layout(True)
    assert standard is ACTIONS
    assert len(set(down)) == len(standard) == 12
    assert ("DOWN",) not in standard
    assert [(a, b) for a, b in zip(standard, down, strict=True) if a != b] == [(("B",), ("DOWN",))]
    assert all(c["buttons"] in down for split in ("dev", "test") for c in eval_openings(split))
    ram = bytearray(2048)
    ram[0x6D], ram[0x86] = 255, 253
    assert mario.MarioEnv._progress(ram) == -3
    ram[0x6D], ram[0x86] = 12, 89
    assert mario.MarioEnv._progress(ram) == 3161
    assert not mario.is_stage_completed((0, 0), ram)


def test_rewards_and_transition_checks_are_separate():
    fake = object.__new__(mario.MarioEnv)
    fake.actions = ACTIONS
    fake.repeat = 6
    fake.stage = (0, 0)
    fake.max_steps = 600
    fake.stall_steps = 64
    fake.monitor_only = False
    fake.lives = 2
    fake.progress_reward, fake.death_cost, fake.success_reward, fake.time_cost = (
        0.006,
        0.5,
        2.0,
        0.001,
    )
    fake.best = 40
    fake.steps = fake.stall = 0
    ram = bytearray(2048)
    ram[0x75A] = 2
    ram[0x6D], ram[0x86] = 255, 253
    fake._press = lambda *args: None
    fake._ram = lambda: ram
    reward, done, _, info = fake.advance(0)
    assert info["progress"] == 40 and reward == -0.001 and not done
    ram[14] = 4
    fake.monitor_only = True
    reward, done, _, info = fake.advance(0)
    assert not info["success"] and not done and reward == 0
    ram[0x75C] = 1
    reward, done, _, info = fake.advance(0)
    assert done and info["success"] and reward == 0
    ram[0x75A] = 1
    assert fake.advance(0)[-1]["reason"] == "death"


def test_campaign_requires_real_transition_and_preserves_console_state():
    ram = bytearray(2048)
    ram[0x75A] = 3
    ram[0x770] = 1
    ram[0x772] = 3
    ram[14] = 8
    ram[0x86] = 40
    game = object.__new__(mario.MarioEnv)
    game._press = lambda *args: None
    game._ram = lambda: ram
    game._pixels = lambda: "frame"
    game.continuous = game.started = True
    game.lives = 2
    game.stage = (0, 0)
    with pytest.raises(RuntimeError, match="uninterrupted"):
        game.continue_stage()
    ram[0x75C] = 1
    original = bytes(ram)
    assert game.continue_stage() == "frame"
    assert bytes(ram) == original
    assert game.stage == (0, 1) and game.lives == 3 and game.best == 40 and game.steps == 0
    game.stage = (7, 3)
    with pytest.raises(RuntimeError, match="No next"):
        game.continue_stage()


@pytest.fixture
def env():
    cfg = load_config(Path("configs/ppo.yaml"))["env"]
    cfg.update(max_steps=600, stall_steps=64)
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    with make_env(cfg) as game:
        yield game


@pytest.mark.rom
def test_start_states_and_snapshots(env):
    seen = set()
    for split in ("base", "dev", "test"):
        for options in eval_openings(split):
            initial, info = env.reset(seed=101, options=options)
            assert env.observation_space.contains(initial)
            assert 0 <= info["progress"] < 150
            state = env.snapshot()
            key = sha256(state[0]).digest()
            assert key not in seen
            seen.add(key)
            a = env.step(1)
            env.restore(state)
            b = env.step(1)
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:] == b[1:]


@pytest.mark.rom
def test_frame_pair_uses_first_native_frame_and_next_decision(env):
    env.reset(options=eval_openings("base")[0])
    action = ACTIONS.index(("RIGHT", "A"))
    env.step(action)
    state = env.snapshot()
    seen = []
    env.on_frame = lambda rgb: seen.append(to_grayscale(rgb))
    expected, *_ = env.step(action)
    env.on_frame = None
    env.restore(state)
    first, last = env.frame_pair(action)
    assert len(seen) == env.repeat and env.on_frame is None
    np.testing.assert_array_equal(first, seen[0])
    np.testing.assert_array_equal(last, expected)
    env.max_steps = env.steps + 1
    assert env.frame_pair(action) is None
    with pytest.raises(ValueError):
        env.frame_pair(-1)
    assert env.on_frame is None


@pytest.mark.rom
def test_frame_branches_use_identical_start_and_keep_main_state(env):
    env.reset(options=eval_openings("base")[0])
    go = ACTIONS.index(("RIGHT", "B"))
    jump = ACTIONS.index(("RIGHT", "A", "B"))
    env.step(go)
    start = env.snapshot()
    other = env.frame_pair(jump)
    env.restore(start)
    expected = env.frame_pair(go)
    after = env.snapshot()
    following = env.step(go)
    env.restore(start)
    main, alt = env.frame_branches(go, jump)
    np.testing.assert_array_equal(main, expected)
    np.testing.assert_array_equal(alt, other)
    assert not np.array_equal(main[-1], alt[-1])
    assert env.snapshot()[1:] == after[1:]
    actual = env.step(go)
    np.testing.assert_array_equal(actual[0], following[0])
    assert actual[1:] == following[1:]
    with pytest.raises(ValueError, match="distinct"):
        env.frame_branches(go, go)


@pytest.mark.rom
def test_death_stall_and_timeout_are_failures(env):
    for action, expected in [(("RIGHT", "B"), "death"), ((), "stalled"), ((), "timeout")]:
        env.reset(options=eval_openings("base")[0])
        if expected == "timeout":
            env.max_steps = 1
        for _ in range(env.max_steps):
            _, _, terminated, truncated, info = env.step(ACTIONS.index(action))
            if terminated or truncated:
                break
        assert info["reason"] == expected
        assert not info["success"]
        assert truncated == (expected == "timeout")
        assert terminated != truncated


@pytest.mark.rom
def test_reward_can_be_disabled(env):
    env.progress_reward = 0
    env.reset(options=eval_openings("base")[0])
    env.step(ACTIONS.index(("RIGHT",)))
    _, reward, _, _, info = env.step(ACTIONS.index(("RIGHT",)))
    assert info["progress"] > 40
    assert reward == -env.time_cost


@pytest.mark.rom
def test_power_on_matches_base_but_disallows_stage_selection_and_reset():
    cfg = load_config(Path("configs/ppo.yaml"))["env"]
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Requires local ROM")
    start = eval_openings("base")[0]
    with make_env(cfg) as game:
        first, info = game.reset(options=start)
        second = game.step(6)
    with pytest.raises(ValueError, match="1-1"):
        make_env(dict(cfg, continuous=True, stage="1-2"))
    with make_env(dict(cfg, continuous=True)) as game:
        assert not hasattr(game, "idle")
        a, b = game.reset(options=start)
        np.testing.assert_array_equal(a, first)
        assert b == info
        result = game.step(6)
        np.testing.assert_array_equal(result[0], second[0])
        assert result[1:] == second[1:]
        with pytest.raises(RuntimeError, match="fresh emulator"):
            game.reset(options=start)


def test_rejects_unsupported_revision(tmp_path):
    path = tmp_path / "other.nes"
    path.write_bytes(b"not a rom")
    with pytest.raises(ValueError, match="Unrecognized"):
        make_env(dict(name="mario", rom=path))
