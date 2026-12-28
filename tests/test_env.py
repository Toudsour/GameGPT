from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from gamegpt.cli import get_config
from gamegpt.envs import make
from gamegpt.envs.mario import ACTIONS, PROFILES, start_cases


def test_disjoint_protocol():
    dev, test = start_cases("dev"), start_cases("test")
    assert test == start_cases("test")
    assert {c["frames"] for c in dev}.isdisjoint(c["frames"] for c in test)
    for phase, split in [(2, dev), (3, test)]:
        assert len(split) == 128
        for p in PROFILES:
            assert len([c for c in split if c["profile"] == p]) == 32
        for case in split:
            assert case["frames"] % 4 == phase
            assert case["frames"] >= case["hold"] + case["release"]
            assert case["buttons"] in ACTIONS


@pytest.fixture
def env():
    cfg = get_config(Path("configs/legacy.yaml"))["env"]
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    with make(cfg) as game:
        yield game


@pytest.mark.rom
def test_start_states_and_snapshots(env):
    seen = set()
    for split in ("base", "dev", "test"):
        for options in start_cases(split):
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
def test_death_stall_and_timeout_are_failures(env):
    for action, expected in [(("RIGHT", "B"), "death"), ((), "stalled"), ((), "timeout")]:
        env.reset(options=start_cases("base")[0])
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
    env.reset(options=start_cases("base")[0])
    env.step(ACTIONS.index(("RIGHT",)))
    _, reward, _, _, info = env.step(ACTIONS.index(("RIGHT",)))
    assert info["progress"] > 40
    assert reward == -env.time_cost


def test_rejects_unsupported_revision(tmp_path):
    path = tmp_path / "other.nes"
    path.write_bytes(b"not a rom")
    with pytest.raises(ValueError, match="Unrecognized"):
        make(dict(name="mario", rom=path))
