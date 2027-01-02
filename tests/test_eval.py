"""Unified evaluation engine tests: single-stage, batched panels, group breakdown and bootstrap."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

from gamegpt.config import load_config
from gamegpt.envs import make_env, mario
from gamegpt.envs.mario import STAGES, is_stage_completed, stage_indices
from gamegpt.envs.openings import eval_openings
from gamegpt.eval import evaluator
from gamegpt.eval.evaluator import (
    CUDAGraphActor,
    group_breakdown,
    paired_bootstrap,
    run_standard_eval,
    select_eval_cases,
    summarize_panel,
)
from gamegpt.models import Agent, build_model


def test_select_eval_cases_enforces_protocol():
    dev = select_eval_cases(mario, "dev", 8)
    assert [o["profile"] for o in dev] == list(mario.PROFILES) * 2
    assert [o["frames"] for o in dev] == [66] * 4 + [130] * 4
    assert select_eval_cases(mario, "dev", 128) == eval_openings("dev")
    assert select_eval_cases(mario, "test", None) == eval_openings("test")
    assert select_eval_cases(mario, "base", None) == []
    for split, count in [("dev", 0), ("dev", 7), ("dev", 132), ("test", 4), ("base", 1)]:
        with pytest.raises(ValueError):
            select_eval_cases(mario, split, count)


def test_stage_indices_and_completion_rules():
    assert len(set(STAGES)) == 32
    assert stage_indices("1-2") == (0, 1, 1)
    assert stage_indices("1-3") == (0, 2, 3)
    assert stage_indices("7-4") == (6, 3, 4)
    with pytest.raises(ValueError):
        stage_indices("9-1")
    for i, name in enumerate(STAGES):
        ram = bytearray(2048)
        start = stage_indices(name)[:2]
        ram[0x75F], ram[0x75C] = start
        assert not is_stage_completed(start, ram)
        if i < 31:
            ram[0x75F], ram[0x75C] = stage_indices(STAGES[i + 1])[:2]
        else:
            ram[0x770] = 2
            assert not is_stage_completed(start, ram)
            ram[0x772] = 4
        assert is_stage_completed(start, ram)


def test_batch_actor_only_changes_ready_lanes():
    net = Agent((8, 8), 14, 3, 32, 1, 2)
    with torch.inference_mode():
        actor = CUDAGraphActor(net, (8, 8), 2, "cpu")
        frames = np.full((2, 8, 8), 80, np.uint8)
        actor.act(frames, np.array([True, True]), np.array([True, True]))
        single = actor.tokens.clone()
        actor.act(frames, np.array([True, False]), np.array([False, False]))
        torch.testing.assert_close(actor.tokens[1], single[1])
        assert not torch.equal(actor.tokens[0], single[0])
        actor.act(frames, np.array([True, False]), np.array([True, False]))
        torch.testing.assert_close(actor.tokens, single)
    result = summarize_panel(np.array([[1], [2], [32]]), True)
    assert result["base"] == 32 and result["depth"] == 1.5 and result["wins"] == 0


def test_panel_waits_for_actual_transitions_and_stops_at_first_failure(monkeypatch):
    class Console:
        count = 2
        shape = (1, 1)

        def __init__(self):
            self.pending, self.cleared, self.limit, self.calls = {}, {}, {}, []

        def send(self, lane, command, arg):
            assert lane not in self.pending
            self.pending[lane] = (command, arg)

        def poll_ready(self, lanes, timeout):
            if timeout is not None:
                return []
            lane = min(lanes)
            cmd, arg = self.pending.pop(lane)
            self.calls.append(cmd)
            obs = np.zeros((1, 1), np.uint8)
            if cmd == "campaign":
                self.limit[lane], self.cleared[lane] = arg, 0
                result = obs, {}
            elif cmd == "next":
                result = obs
            else:
                success = self.limit[lane] > self.cleared[lane]
                self.cleared[lane] += int(success)
                result = obs, 0, True, False, dict(success=success)
            return [(lane, result)]

    class Actor:
        resets = 0

        def act(self, obs, ready, reset):
            self.resets += int(reset.sum())
            return [0, 0]

    monkeypatch.setattr(evaluator.mario, "STAGES", ("first", "second", "last"))
    pool, actor = Console(), Actor()
    scores, steps = evaluator._run_async_panel(pool, actor, [0, 1, 2, 3], True)
    assert scores[:, 0].tolist() == [0, 1, 2, 3]
    assert steps == 9 and actor.resets == 4 and pool.calls.count("next") == 5


def test_group_breakdown_and_paired_bootstrap():
    starts = eval_openings("dev")[:8] + eval_openings("base")
    scores = np.zeros((9, 32), dtype=np.int16)
    scores[0, 4] = scores[-1, :] = 1
    groups = group_breakdown(scores, starts, False)
    assert groups["idle"] == dict(wins=1, attempts=64)
    assert groups["stage_wins"]["2-1"] == 1 and len(groups["unpassed"]) == 31
    left = dict(suite=np.ones((9, 32), int), campaign=np.full((9, 1), 32))
    right = dict(suite=np.zeros((9, 32), int), campaign=np.zeros((9, 1), int))
    left["campaign"][-1, 0] = 0
    right["suite"][-1] = 1
    stats = paired_bootstrap(left, right, starts)
    assert stats["stage_rate"]["interval95"] == [1, 1]
    assert stats["stage_rate"]["improved"] == 256
    assert stats["campaign_rate"]["delta"] == 1 and stats["depth"]["delta"] == 32


def test_standard_eval_paired_comparison_and_test_guard(monkeypatch, tmp_path):
    checkpoint, control, summary = (tmp_path / name for name in ("new.pt", "old.pt", "dev.json"))
    cfg = dict(context=2, width=16, layers=1, heads=2)
    config = dict(model=cfg, env=dict(name="mario", controls="standard14", repeat=6))
    for path in (checkpoint, control):
        model = Agent((8, 8), 14, **cfg)
        torch.save(dict(config=config, actions=14, shape=(8, 8), model=model.state_dict()), path)
    calls = []

    def fake_panel(model, env, cases, device, graph, *, groups, raw):
        wins = len(calls)
        calls.append(cases)
        raw.update(suite=np.full((5, 32), wins), campaign=np.full((5, 1), 32 * wins))
        return dict(suite=dict(wins=128 * wins), campaign=dict(wins=4 * wins))

    monkeypatch.setattr(evaluator, "evaluate_panel", fake_panel)
    run_standard_eval(
        checkpoint, device="cpu", split="dev", cases=4, compare_to=control, output=summary
    )
    result = json.loads(summary.read_text())
    assert len(calls) == 2 and calls[0] == calls[1] == eval_openings("dev")[:4] + eval_openings(
        "base"
    )
    assert result["reference"]["sha256"] == sha256(control.read_bytes()).hexdigest()
    assert result["paired"]["stage_rate"]["improved"] == 128
    with pytest.raises(ValueError, match="development"):
        run_standard_eval(checkpoint, device="cpu", split="test", compare_to=control)


@pytest.mark.rom
def test_single_stage_eval_keeps_all_attempts_in_partial_batch(tmp_path):
    config = load_config(Path("configs/intrinsic_episodic.yaml"))
    if not Path(config["env"]["rom"]).is_file():
        pytest.skip("Local ROM is optional for unit tests")
    config["env"]["max_steps"] = 3
    config["model"].update(width=32, heads=2, layers=1, context=3)
    with make_env(config["env"]) as game:
        shape, actions = game.observation_space.shape, int(game.action_space.n)
    agent = build_model(shape, actions, config["model"])
    path = tmp_path / "tiny.pt"
    torch.save(dict(shape=shape, actions=actions, model=agent.state_dict(), config=config), path)
    out = tmp_path / "stage.json"
    result = run_standard_eval(
        path, device="cpu", split="dev", cases=4, stage="1-1", workers=3, output=out
    )
    assert result["summary"]["attempts"] == 4 and result["summary"]["wins"] == 0
    assert [r["index"] for r in result["episodes"]] == [0, 1, 2, 3]
    assert json.loads(out.read_text())["summary"] == result["summary"]


@pytest.mark.rom
def test_every_stage_starts_in_control_before_the_first_obstacle():
    config = load_config(Path("configs/intrinsic_episodic.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires the local NES ROM")
    for stage in STAGES:
        with make_env({**config, "stage": stage}) as game:
            for case in [*eval_openings("base"), *eval_openings("test")[-4:]]:
                obs, start = game.reset(options=case)
                assert game.observation_space.contains(obs)
                assert f"{start['world']}-{start['level']}" == stage and start["progress"] < 150
                ram = game._ram()
                assert ram[14] == 8 and ram[0x75A] == 2
                _, _, ended, timeout, info = game.step(0)
                assert not (ended or timeout or info["success"])
