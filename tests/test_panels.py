"""Batched evaluation, aggregation and single-console auditing."""

import numpy as np
import torch

from gamegpt.envs.mario import start_cases
from gamegpt.model import Agent
from gamegpt.research.panels import BatchActor, summarize


def test_batch_actor_only_changes_ready_lanes():
    net = Agent((8, 8), 14, 3, 32, 1, 2)
    with torch.inference_mode():
        actor = BatchActor(net, (8, 8), 2, "cpu")
        frames = np.full((2, 8, 8), 80, np.uint8)
        actor.act(frames, np.array([True, True]), np.array([True, True]))
        single = actor.tokens.clone()
        actor.act(frames, np.array([True, False]), np.array([False, False]))
        torch.testing.assert_close(actor.tokens[1], single[1])
        assert not torch.equal(actor.tokens[0], single[0])
        actor.act(frames, np.array([True, False]), np.array([True, False]))
        torch.testing.assert_close(actor.tokens, single)
    result = summarize(np.array([[1], [2], [32]]), True)
    assert result["base"] == 32 and result["depth"] == 1.5 and result["wins"] == 0


def test_panel_waits_for_actual_transitions_and_stops_at_first_failure(monkeypatch):
    from gamegpt.research import panels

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

        def ready(self, lanes, timeout):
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

    monkeypatch.setattr(panels, "STAGES", ("first", "second", "last"))
    pool, actor = Console(), Actor()
    scores, steps = panels._run(pool, actor, [0, 1, 2, 3], True)
    assert scores[:, 0].tolist() == [0, 1, 2, 3]
    assert steps == 9 and actor.resets == 4 and pool.calls.count("next") == 5


def test_group_breakdown_excludes_original_and_records_only_totals():
    from gamegpt.research.measure import breakdown

    starts = start_cases("dev")[:4] + start_cases("base")
    scores = np.zeros((5, 32), dtype=np.int16)
    scores[0, 4] = scores[-1, :] = 1
    groups = breakdown(scores, starts, False)
    assert groups["idle"] == dict(wins=1, attempts=32)
    assert groups["minimum_rate"] == 0
    assert groups["stage_wins"]["2-1"] == 1
    assert sum(groups["stage_wins"].values()) == 1
    assert len(groups["unpassed"]) == 31
    assert groups["by_world"] == [0, 1, 0, 0, 0, 0, 0, 0]
    assert (
        sum(
            v["wins"]
            for v in breakdown(np.array([[32], [0], [5], [0], [32]]), starts, True).values()
        )
        == 1
    )


def test_paired_panel_preserves_openings_and_excludes_base():
    from gamegpt.research.measure import paired

    cases = start_cases("dev")[:8] + start_cases("base")
    left = dict(suite=np.ones((9, 32), int), campaign=np.full((9, 1), 32))
    right = dict(suite=np.zeros((9, 32), int), campaign=np.zeros((9, 1), int))
    left["campaign"][-1, 0] = 0
    right["suite"][-1] = 1
    stats = paired(left, right, cases)
    assert stats["stage_rate"]["interval95"] == [1, 1]
    assert stats["stage_rate"]["improved"] == 256
    assert stats["campaign_rate"]["delta"] == 1
    assert stats["depth"]["delta"] == 32
    assert paired(right, left, cases)["depth"]["regressed"] == 8


def test_serial_audit_counts_distinct_profiles_without_extra_attempts(monkeypatch):
    import gamegpt.campaign as campaign
    from gamegpt.research.measure import audit

    seen = []

    def play(model, cfg, device, case, on_success):
        seen.append(case)
        on_success("first", bytes([0, 2, 12, 13]))
        return {"cleared": 32, "success": True}

    monkeypatch.setattr(campaign, "play_campaign", play)
    starts = start_cases("dev")[:8] + start_cases("base")
    depths = np.array([[0], [32], [3], [32], [0], [32], [1], [0], [32]])
    summary = audit(None, dict(controls="standard14"), "cpu", starts, depths)
    assert seen == [starts[-1], starts[1], starts[3]]
    assert summary == dict(checked=3, matched=3, decisions=12, up=3, down=3, b_only=3)


def test_development_ranking_keeps_both_original_successes():
    from gamegpt.research.freeze import development_key

    def candidate(base=32, continuous=32, wins=3, depth=6.0, single=500):
        return dict(
            suite=dict(base=base, coverage=29, weak8=0.02, wins=single),
            campaign=dict(base=continuous, wins=wins, depth=depth),
        )

    assert development_key(candidate(base=31)) is None
    assert development_key(candidate(continuous=31)) is None
    assert development_key(candidate(wins=4, single=1)) > development_key(candidate())
    assert development_key(candidate(depth=7.0)) > development_key(candidate(single=1000))


def test_freeze_prefers_both_targets_and_never_uses_holdout(tmp_path):
    import json
    from hashlib import sha256

    import pytest

    from gamegpt.research.freeze import freeze

    def candidate(name, coverage, wins, split="dev"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        score = path.with_suffix(".json")
        score.write_text(
            json.dumps(
                dict(
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    split=split,
                    suite=dict(
                        cases=128, attempts=4096, base=32, coverage=coverage, wins=1200, weak8=0.04
                    ),
                    campaign=dict(cases=128, base=32, wins=wins, depth=9.5),
                )
            )
        )
        return path, score

    a, b = candidate("a.pt", 31, 31), candidate("b.pt", 32, 30)
    output = tmp_path / "winner.pt"
    with pytest.raises(ValueError, match="development"):
        freeze([candidate("test.pt", 32, 100, "test")], output)
    assert freeze([a, b], output)[0] == b[0]
    assert output.read_bytes() == b[0].read_bytes()
    with pytest.raises(FileExistsError):
        freeze([a], output)
    a[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="match"):
        freeze([a, b], tmp_path / "other.pt")
