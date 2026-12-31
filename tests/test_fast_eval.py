"""Fast CUDA-graph batched evaluation, group breakdowns and paired bootstrap tests."""

import json
import sys
from hashlib import sha256

import numpy as np
import pytest
import torch

from gamegpt.envs.openings import eval_openings
from gamegpt.eval import fast_eval, runner
from gamegpt.eval.fast_eval import (
    CUDAGraphActor,
    audit_single_console,
    group_breakdown,
    paired_bootstrap,
    summarize_panel,
)
from gamegpt.models import Agent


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
            self.pending = {}
            self.cleared = {}
            self.limit = {}
            self.calls = []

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
                self.limit[lane] = arg
                self.cleared[lane] = 0
                result = obs, {}
            elif cmd == "next":
                result = obs
            else:
                assert cmd == "trial"
                success = self.limit[lane] > self.cleared[lane]
                self.cleared[lane] += int(success)
                result = obs, 0, True, False, dict(success=success)
            return [(lane, result)]

    class Actor:
        resets = 0

        def act(self, obs, ready, reset):
            self.resets += int(reset.sum())
            return [0, 0]

    monkeypatch.setattr(fast_eval.mario, "STAGES", ("first", "second", "last"))
    pool, actor = Console(), Actor()
    scores, steps = fast_eval._run_async_panel(pool, actor, [0, 1, 2, 3], True)
    assert scores[:, 0].tolist() == [0, 1, 2, 3]
    assert steps == 9 and actor.resets == 4 and pool.calls.count("next") == 5


def test_group_breakdown_excludes_original_and_records_only_totals():
    starts = eval_openings("dev")[:4] + eval_openings("base")
    scores = np.zeros((5, 32), dtype=np.int16)
    scores[0, 4] = scores[-1, :] = 1
    groups = group_breakdown(scores, starts, False)
    assert groups["idle"] == dict(wins=1, attempts=32)
    assert groups["minimum_rate"] == 0
    assert groups["stage_wins"]["2-1"] == 1
    assert sum(groups["stage_wins"].values()) == 1
    assert len(groups["unpassed"]) == 31
    assert groups["by_world"] == [0, 1, 0, 0, 0, 0, 0, 0]
    assert (
        sum(
            v["wins"]
            for v in group_breakdown(np.array([[32], [0], [5], [0], [32]]), starts, True).values()
        )
        == 1
    )


def test_paired_panel_preserves_openings_and_excludes_base():
    cases = eval_openings("dev")[:8] + eval_openings("base")
    left = dict(suite=np.ones((9, 32), int), campaign=np.full((9, 1), 32))
    right = dict(suite=np.zeros((9, 32), int), campaign=np.zeros((9, 1), int))
    left["campaign"][-1, 0] = 0
    right["suite"][-1] = 1
    stats = paired_bootstrap(left, right, cases)
    assert stats["stage_rate"]["interval95"] == [1, 1]
    assert stats["stage_rate"]["improved"] == 256
    assert stats["campaign_rate"]["delta"] == 1
    assert stats["depth"]["delta"] == 32
    assert paired_bootstrap(right, left, cases)["depth"]["regressed"] == 8


def test_custom_control_uses_the_same_development_openings(monkeypatch, tmp_path):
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

    monkeypatch.setattr(fast_eval, "evaluate_panel", fake_panel)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fast_eval",
            str(checkpoint),
            "--compare-to",
            str(control),
            "--cases",
            "4",
            "--device",
            "cpu",
            "--output",
            str(summary),
        ],
    )
    fast_eval.main()
    result = json.loads(summary.read_text())
    assert len(calls) == 2 and calls[0] == calls[1] == eval_openings("dev")[:4] + eval_openings(
        "base"
    )
    assert result["reference"]["sha256"] == sha256(control.read_bytes()).hexdigest()
    assert result["paired"]["stage_rate"]["improved"] == 128
    sys.argv[-2:] = ["--test-sha256", result["sha256"]]
    with pytest.raises(SystemExit, match="2"):
        fast_eval.main()
    assert len(calls) == 2


def test_serial_audit_counts_distinct_profiles_without_extra_attempts(monkeypatch):
    seen = []

    def play(model, cfg, device, case, on_success):
        seen.append(case)
        on_success("first", bytes([0, 2, 12, 13]))
        return {"cleared": 32, "success": True}

    monkeypatch.setattr(runner, "play_campaign", play)
    starts = eval_openings("dev")[:8] + eval_openings("base")
    depths = np.array([[0], [32], [3], [32], [0], [32], [1], [0], [32]])
    summary = audit_single_console(None, dict(controls="standard14"), "cpu", starts, depths)
    assert seen == [starts[-1], starts[1], starts[3]]
    assert summary == dict(checked=3, matched=3, decisions=12, up=3, down=3, b_only=3)
