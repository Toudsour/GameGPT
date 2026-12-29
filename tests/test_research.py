"""Training trajectories, timing search and causal supervision."""

import numpy as np
import pytest
import torch

from gamegpt.envs.controls import (
    LAYOUTS,
    action_layout,
)
from gamegpt.envs.mario import start_cases
from gamegpt.model import Agent
from gamegpt.research.data import Corpus, replay_sampler
from gamegpt.research.demos import Demo, read_demos, save_demos
from gamegpt.training.imitate import pack


def test_perturbation_label_exclusion_and_chunk_independence():
    rows = [
        (np.full((4, 8, 8), k, np.uint8), np.asarray([2, 4, 5, 6]), np.zeros(4)) for k in (8, 9)
    ]
    data = Corpus(
        *pack(rows, 4, 0.99, "cpu"), action_layout(True), [4, 4], [1, -1], [True, False], 4
    )
    windows = data.windows(LAYOUTS["standard14"], 3)
    indices, labels, returns = windows.chunks(3)
    assert labels.tolist() == [[12, -100, 5], [6, -100, -100], [12, 4, 5], [6, -100, -100]]
    assert windows.previous[indices][0].tolist() == [-2, -2, -1, 12, 4]
    assert windows.previous[indices][2].tolist() == [-2, -2, -1, 12, 4]
    assert len(windows.valid) == 7
    frames, prev, actions = windows.sample(256, torch.Generator().manual_seed(1))
    assert not ((frames[:, -1, 0, 0] == 8) & (actions == 4)).any()
    assert (prev[actions == 5, -1] == 4).all()
    m = Agent((8, 8), 14, 3, 32, 1, 2)
    replay_sampler(windows, windows, 9, 1)(m).backward()
    assert m.control.weight.grad is not None


def test_corpus_rejects_non_training_starts(tmp_path):
    file = tmp_path / "traces.gz"
    for split in ("dev", "test"):
        with pytest.raises(ValueError, match="training"):
            save_demos(file, [Demo("1-1", start_cases(split)[0], [1, 2])], {})
    row = Demo("1-1", start_cases("base")[0], [2, 1], 1)
    save_demos(file, [row], {})
    assert read_demos(file) == ([row], {})


@pytest.mark.parametrize("context", [1, 4, 8, 16, 32])
def test_shorter_windows_always_end_on_the_label_frame(context):
    """Regression for confusing the beginning of the stored window with its end."""
    episodes = []
    for length, base in [(11, 10), (1, 60), (17, 80)]:
        frames = np.arange(base, base + length, dtype=np.uint8)[:, None, None]
        episodes.append((frames, np.arange(length) % 12, np.zeros(length)))
    lengths = [len(e[0]) for e in episodes]
    packed = pack(episodes, 32, 0.99, "cpu")
    corpus = Corpus(*packed, action_layout(), lengths, [-1] * 3, [True] * 3, 32)
    w = corpus.windows(action_layout(), context)
    frames, prev, labels = w.at(torch.arange(sum(lengths)))
    positions, chunk_labels, _ = w.chunks(5)
    chunk_windows = positions.unfold(1, context, 1).flatten(0, 1)
    valid = chunk_labels.flatten() != -100
    assert torch.equal(w.corpus.frames[chunk_windows[valid]], frames)
    assert torch.equal(w.previous[chunk_windows[valid]], prev)
    assert torch.equal(chunk_labels.flatten()[valid], labels)
    offset = 0
    for images, actions, _ in episodes:
        for i, frame in enumerate(images):
            j = offset + i
            assert frames[j, -1].item() == frame.item()
            assert prev[j, -1].item() == (-1 if not i else actions[i - 1])
            assert labels[j] == actions[i]
            assert (prev[j, : max(0, context - 1 - i)] == -2).all()
        offset += len(images)


def test_input_conflicts_detect_same_history_but_allow_different_controls():
    from gamegpt.research.refine import conflicts

    episodes = [
        (np.ones((2, 8, 8), np.uint8), np.array(actions), np.zeros(2))
        for actions in ([2, 0], [1, 2], [2, 1])
    ]
    c = Corpus(*pack(episodes, 4, 0.99, "cpu"), action_layout(), [2] * 3, [-1] * 3, [True] * 3, 4)
    assert conflicts(c.windows(action_layout(), 3)) == [2, 5]


def test_cached_margin_diagnostics_match_individual_windows():
    from gamegpt.research.refine import margins

    episodes = [(np.ones((3, 8, 8), np.uint8), np.asarray([2, 3, 1]), np.zeros(3))]
    c = Corpus(*pack(episodes, 4, 0.99, "cpu"), action_layout(), [3], [1], [True], 4)
    w = c.windows(action_layout(), 3)
    m = Agent((8, 8), 12, 3, 16, 1, 2)
    margin = margins(m, w)
    assert torch.isposinf(margin[1])
    frames, prev, labels = w.at(w.valid)
    logits, _ = m(frames, prev)
    correct = logits[range(len(labels)), labels]
    competitors = logits.scatter(1, labels[:, None], -torch.inf).max(1).values
    torch.testing.assert_close(margin[w.valid], correct - competitors)


def test_identical_tail_filter_retains_causal_context():
    from gamegpt.research.data import unique_suffixes

    a = np.zeros((20, 4, 4), np.uint8)
    b = a.copy()
    b[4] = 1
    seq = np.arange(20, dtype=np.int64)
    rewards = np.zeros(20)
    lengths = []
    episodes = list(
        unique_suffixes([(a, seq, rewards), (b, seq, rewards), (b, seq + 1, rewards)], 3, lengths)
    )
    assert lengths == [20, 7, 20]
    assert np.array_equal(episodes[1][0], b[:7])


def test_repair_requires_a_failed_continuation_and_skips_the_intervention():
    from collections import Counter

    from gamegpt.research.probe import _branch

    class Toy:
        def snapshot(self):
            return 0

        def restore(self, snapshot):
            assert snapshot == 0

        def advance(self, action):
            return 0.0, True, False, {"success": action == 2}

    case = start_cases("base")[0]
    result = Counter()
    original = Demo("1-1", case, [0, 1])
    repair = _branch(Toy(), original, [0, 1], (0, 1, 2), 0, 1, result, True)
    assert repair.moves == [1, 2] and repair.skip == 0
    assert original.moves == [0, 1]
    assert result["requiring_correction"] == 1
    already = Demo("1-1", case, [0, 2])
    assert _branch(Toy(), already, [0, 2], (0, 1, 2), 0, 1, result, True) is None
    assert _branch(Toy(), already, [0, 2], (0, 1, 2), 0, 1, result, False).moves == [1, 2]
    seq = [(np.ones((4, 8, 8), np.uint8), np.arange(4), np.zeros(4))] * 2
    corpus = Corpus(*pack(seq, 2, 0.99, "cpu"), action_layout(), [4, 4], [0, 1], [True, True], 2)
    windows = corpus.windows(action_layout(), 2)
    windows.after_deviation(2)
    assert windows.valid.tolist() == [1, 2, 6, 7]


def test_supplement_uses_training_coverage_and_deduplicates(tmp_path):
    from gamegpt.research.refine import training_mix
    from gamegpt.training.augment import openings

    base = start_cases("base")[0]
    a, b = openings(5, 4)[:2]
    meta = {"env": {"name": "mario"}, "teacher": "example"}
    teacher = tmp_path / "teacher.gz"
    extra = tmp_path / "extra.gz"
    save_demos(teacher, [Demo("1-1", base, [1]), Demo("1-1", a, [0, 2])], meta)
    save_demos(extra, [Demo("1-1", a, [2]), Demo("1-1", b, [3]), Demo("1-1", b, [0, 2])], meta)
    rows, _, base_count, priority = training_mix(teacher, [extra], 1, True, True)
    assert base_count == 1 and priority == 2
    assert [r.moves for r in rows] == [[1], [3], [0, 2]]


def test_calibration_candidates_do_not_change_the_teacher_suffix():
    from gamegpt.research.robust import neighborhood
    from gamegpt.research.tempo import stretch
    from gamegpt.training.augment import openings

    a = {"frames": 72}
    b = {"frames": 84}
    original = [10] * 7 + [8] * 4 + [10] * 3 + [6, 7, 6, 1]
    short = stretch(original, 40, b, 6, 1)
    long = stretch(original, 40, a, 6, 1)
    assert long[2:] == short and short[-len(original) :] == original
    cases = openings(9, 64) + start_cases("test") + start_cases("dev")
    sample = neighborhood(cases[0], cases, 6)
    assert sample[0] == cases[0] and len(sample) == 6
    assert all(r["profile"] == cases[0]["profile"] and r["frames"] % 4 < 2 for r in sample)


def test_rejoin_never_rewrites_order_of_training_controls():
    from gamegpt.research.rejoin import _starts
    from gamegpt.training.augment import openings

    starts = openings(70, 64)
    nearby = _starts(starts, starts[3], starts[3]["frames"], False)
    assert nearby[0] == starts[3] and len(nearby) == 4
    assert all(r["profile"] == starts[3]["profile"] for r in nearby)
    aligned = _starts(starts, starts[0], 128, True)
    assert all(abs(r["frames"] - 128) <= 24 for r in aligned)


def test_identical_tail_filter_respects_changed_length_and_previous_action():
    from gamegpt.research.data import unique_suffixes

    sequences = [np.array([1] * n + [2] * 8) for n in (4, 6, 2)]
    stream = [(np.ones((len(s), 4, 4)), s, np.zeros(len(s))) for s in sequences]
    counts = []
    list(unique_suffixes(stream, 3, counts))
    assert counts == [12, 5, 3]


def test_retention_projection_updates_only_the_required_class_rows():
    from gamegpt.research.retention import project

    head = torch.nn.Linear(3, 3)
    with torch.no_grad():
        head.weight.copy_(torch.eye(3))
        head.bias.zero_()
    x = torch.tensor([[0.8, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y = torch.tensor([0, 2])
    unchanged = head.weight[2].clone()
    outcome = project(head, x, y)
    assert outcome["before"] == 1 and outcome["after"] == 0 and outcome["updates"] == 1
    assert torch.equal(head.weight[2], unchanged)
    assert head(x).argmax(-1).tolist() == [0, 2]
    assert project(head, x, y)["updates"] == 0
    conflict = project(head, x.repeat(2, 1), torch.tensor([0, 2, 1, 2]), limit=5)
    assert conflict["updates"] == 5 and conflict["after"] > 0


def test_candidate_variations_keep_alignment_prior_and_duration():
    from gamegpt.research.tempo import variants

    source = [10] * 8 + [6, 7] * 12
    candidates = variants([(source, 1)], 12, 42, 8)
    assert candidates == variants([(source, 1)], 12, 42, 8)
    assert len(candidates) == 12
    assert all(
        path[:8] == [10] * 8 and len(path) == len(source) and adj == 1 for path, adj in candidates
    )
    assert source == [10] * 8 + [6, 7] * 12
    assert variants([([0] * 10, 0)], 3, 42, 5) == [([0] * 10, 0)]


def test_independent_proposals_cover_each_timing_remainder():
    from gamegpt.research.intervals import best_interval, delay, sample
    from gamegpt.training.augment import openings

    starts = [s for s in openings(133, 256) if s["profile"] == "idle"]
    candidates = [Demo("1-1", s, [4, 6]) for s in starts]
    chosen = sample(candidates, 6, 2)
    assert len(chosen) == 12
    for target in (238, 350, 447):
        moments = [r.start["frames"] + 6 * delay(r.start, target, 6) for r in chosen]
        assert sorted(moments) == sorted(list(range(target, target + 6)) * 2)
    assert best_interval([False, True, True, True, False, True, True], 3) == (3, 1)
    assert best_interval([True, False, True], 2) == (1, 0)
    with pytest.raises(ValueError):
        best_interval([True], 2)


def test_archive_identity_is_independent_of_filename_and_gzip_timestamp(tmp_path):
    import gzip

    from gamegpt.research.demos import demo_digest

    source = tmp_path / "capture.gz"
    copy = tmp_path / "other.gz"
    save_demos(source, [Demo("1-1", start_cases("base")[0], [0, 3])], {})
    copy.write_bytes(gzip.compress(gzip.decompress(source.read_bytes()), mtime=173))
    assert source.read_bytes() != copy.read_bytes()
    assert demo_digest(source) == demo_digest(copy)
    with pytest.raises(FileExistsError):
        save_demos(source, [Demo("1-1", start_cases("base")[0], [0])], {})
    with pytest.raises(ValueError, match="No successful"):
        save_demos(tmp_path / "empty.gz", [], {})


def test_refinement_reuses_immutable_training_windows(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gamegpt.inference import load_policy
    from gamegpt.research.online import parent_replay
    from gamegpt.research.refine import run_paths, supervised_data, train_candidate

    config = dict(
        model=dict(context=2, width=16, layers=1, heads=2),
        env=dict(name="mario", controls="standard14"),
    )
    path = tmp_path / "init.pt"
    init = Agent((8, 8), 14, **config["model"])
    metadata = dict(config=config, shape=(8, 8), actions=14)
    torch.save(dict(**metadata, model=init.state_dict()), path)
    source = tmp_path / "training.gz"
    row = Demo("1-1", start_cases("base")[0], [1, 2])
    save_demos(source, [row], dict(teacher="demo", env={"name": "mario"}))
    inputs = [(np.ones((2, 8, 8), np.uint8), np.arange(1, 3), np.zeros(2))]
    corpus = Corpus(*pack(inputs, 2, 0.99, "cpu"), action_layout(), [2], [-1], [True], 2)
    monkeypatch.setattr(Corpus, "render", lambda *a, **kw: corpus)
    settings = dict(copies=1, priority_only=False, thin=False, fill_missing=False)
    windows, base, total = supervised_data([source], settings, config, "cpu", 1)
    args = SimpleNamespace(
        init=path,
        device="cpu",
        teacher=source,
        extra=[],
        epochs=1,
        passes=0,
        rate=0.0001,
        review_rate=0.00001,
        vision_only=False,
        **settings,
    )
    seeds = [11, 22]
    output = tmp_path / "candidate.pt"
    assert run_paths(output, [42]) == [output]
    with pytest.raises(ValueError):
        run_paths(output, [11, 11])
    for seed, dest in zip(seeds, run_paths(output, seeds), strict=True):
        train_candidate(args, metadata, windows, base, total, seed, dest)
        net, _, _ = load_policy(dest, "cpu")
        assert net.actions == 14
        assert torch.load(dest, weights_only=True)["config"]["refinement"]["seed"] == seed
        replay = parent_replay(dest, [source], config, "cpu")
        assert torch.equal(windows.labels, replay.labels)
    assert "refinement" not in metadata["config"]
    altered = tmp_path / "changed.gz"
    save_demos(altered, [row], dict(teacher="different", env={"name": "mario"}))
    with pytest.raises(ValueError, match="archives"):
        parent_replay(dest, [altered], config, "cpu")


def test_six_frame_training_neighbours_use_other_parity_without_relabeling():
    from gamegpt.research.balance import launch, missing_times
    from gamegpt.training.augment import openings

    starts = [s for s in openings(77, 256) if s["profile"] == "idle"]
    a = Demo("1-1", next(s for s in starts if s["frames"] == 108), [0] * 24 + [4, 6])
    b = Demo("1-1", next(s for s in starts if s["frames"] == 109), [0] * 24 + [4, 6])
    c = Demo("1-1", next(s for s in starts if s["frames"] == 112), [0] * 24 + [4, 6])
    assert launch(a, 6, 0) == (252, [4, 6])
    assert missing_times([a, b], 6, 0) == []
    assert missing_times([a], 6, 0) == [251, 253]
    assert all(t % 2 for t in missing_times([a, c], 6, 0))
    assert not missing_times([], 6, 0)


def test_both_phases_can_supplement_an_already_supported_profile(tmp_path):
    from gamegpt.research.refine import training_mix
    from gamegpt.training.augment import openings

    starts = [s for s in openings(92, 256) if s["profile"] == "idle"]
    even = next(s for s in starts if s["frames"] % 2 == 0)
    odd = next(s for s in starts if s["frames"] % 2 == 1)
    meta = {"env": {"name": "mario"}, "teacher": "example"}
    data = [Demo("1-2", even, [1]), Demo("1-1", even, [3]), Demo("1-1", odd, [3])]
    source, extra = tmp_path / "teacher.gz", tmp_path / "added.gz"
    save_demos(source, data, meta)
    save_demos(extra, [Demo("1-2", odd, [6]), Demo("1-1", even, [6])], meta)
    added, _, _, _ = training_mix(source, [extra], 1, False, True, True)
    assert [r.stage for r in added] == ["1-2"]
    assert training_mix(source, [extra], 1, False, True, False)[0] == []


def test_departure_mark_only_changes_waiting_in_extra_independent_demonstrations():
    from gamegpt.research.demos import mark_departures

    start = start_cases("base")[0]
    original = [
        Demo(stage, start, [0, 0, 0, 0, 2, 7]) for stage in ("1-2", "campaign", "3-1", "2-4")
    ]
    converted = mark_departures(
        original, {"down_button": True}, {"controls": "standard14"}, 1, 3, 2
    )
    assert converted[2].moves == [0, 0, 13, 13, 12, 7]
    assert all(converted[i].moves == [0, 0, 0, 0, 12, 7] for i in (0, 1, 3))
    assert all(r.moves == [0, 0, 0, 0, 2, 7] for r in original)
