"""Demonstration archives, trajectory window alignment and checkpoint loading."""

import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

from gamegpt.data import (
    Demo,
    TrajectoryCorpus,
    demo_digest,
    load_demos,
    make_demo_replay,
    pack_trajectories,
    save_demos,
)
from gamegpt.envs.controls import LAYOUTS, action_layout
from gamegpt.envs.openings import eval_openings
from gamegpt.eval import load_policy
from gamegpt.models import Agent


def test_history_packing_never_contains_the_label_or_other_trajectory():
    frames, previous, labels, returns, indices = pack_trajectories(
        [
            (
                np.array([[[1]], [[2]], [[3]]], np.uint8),
                np.array([1, 2, 4]),
                np.array([0.0, 0.0, 1.0]),
            ),
            (np.array([[[4]], [[5]]], np.uint8), np.array([5, 6]), np.array([0.0, 2.0])),
        ],
        3,
        0.5,
        "cpu",
    )
    windows = indices[:, None] + torch.arange(3)
    assert previous[windows].tolist() == [
        [-2, -2, -1],
        [-2, -1, 1],
        [-1, 1, 2],
        [-2, -2, -1],
        [-2, -1, 5],
    ]
    assert frames[windows][:, :, -1, -1].tolist() == [
        [0, 0, 1],
        [0, 1, 2],
        [1, 2, 3],
        [0, 0, 4],
        [0, 4, 5],
    ]
    assert labels.tolist() == [1, 2, 4, 5, 6]
    assert returns.tolist() == [0.25, 0.5, 1.0, 1.0, 2.0]


def test_corpus_windows_and_replay_sampler():
    rows = [
        (np.full((4, 8, 8), k, np.uint8), np.asarray([2, 4, 5, 6]), np.zeros(4)) for k in (8, 9)
    ]
    corpus = TrajectoryCorpus(
        *pack_trajectories(rows, 4, 0.99, "cpu"), action_layout(True), [4, 4], [True, False], 4
    )
    windows = corpus.build_windows(LAYOUTS["standard14"], 3)
    indices, labels, _ = windows.chunks(3)
    assert labels.tolist() == [[12, 4, 5], [6, -100, -100], [12, 4, 5], [6, -100, -100]]
    assert windows.previous[indices][0].tolist() == [-2, -2, -1, 12, 4]
    assert windows.previous[indices][2].tolist() == [-2, -2, -1, 12, 4]
    assert len(windows.valid) == 8
    model = Agent((8, 8), 14, 3, 32, 1, 2)
    make_demo_replay(windows, 9, 1)(model).backward()
    assert model.control.weight.grad is not None


def test_corpus_rejects_non_training_starts(tmp_path):
    file = tmp_path / "traces.gz"
    for split in ("dev", "test"):
        with pytest.raises(ValueError, match="training"):
            save_demos(file, [Demo("1-1", eval_openings(split)[0], [1, 2])], {})
    row = Demo("1-1", eval_openings("base")[0], [2, 1])
    save_demos(file, [row], {})
    assert load_demos(file) == ([row], {})


@pytest.mark.parametrize("context", [1, 4, 8, 16, 32])
def test_shorter_windows_always_end_on_the_label_frame(context):
    episodes = []
    for length, base in [(11, 10), (1, 60), (17, 80)]:
        frames = np.arange(base, base + length, dtype=np.uint8)[:, None, None]
        episodes.append((frames, np.arange(length) % 12, np.zeros(length)))
    lengths = [len(e[0]) for e in episodes]
    packed = pack_trajectories(episodes, 32, 0.99, "cpu")
    corpus = TrajectoryCorpus(*packed, action_layout(), lengths, [True] * 3, 32)
    windows = corpus.build_windows(action_layout(), context)
    frames, prev, labels = windows.at(torch.arange(sum(lengths)))
    positions, chunk_labels, _ = windows.chunks(5)
    chunk_windows = positions.unfold(1, context, 1).flatten(0, 1)
    valid = chunk_labels.flatten() != -100
    assert torch.equal(windows.corpus.frames[chunk_windows[valid]], frames)
    assert torch.equal(windows.previous[chunk_windows[valid]], prev)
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


def test_archive_identity_is_independent_of_filename_and_gzip_timestamp(tmp_path):
    source = tmp_path / "capture.gz"
    copy = tmp_path / "other.gz"
    save_demos(source, [Demo("1-1", eval_openings("base")[0], [0, 3])], {})
    copy.write_bytes(gzip.compress(gzip.decompress(source.read_bytes()), mtime=173))
    assert source.read_bytes() != copy.read_bytes()
    assert demo_digest(source) == demo_digest(copy)
    with pytest.raises(FileExistsError):
        save_demos(source, [Demo("1-1", eval_openings("base")[0], [0])], {})
    with pytest.raises(ValueError, match="No successful"):
        save_demos(tmp_path / "empty.gz", [], {})


def test_research_checkpoint_loads_and_runs_inference():
    path = Path("checkpoints/mario-research.pt")
    if not path.is_file():
        pytest.skip("Optional checkpoint not present")
    model, env, _ = load_policy(path, "cpu")
    assert env["controls"] == "standard14" and model.actions == 14
    frames = torch.zeros((2, model.context, *model.input_size), dtype=torch.uint8)
    previous = torch.full((2, model.context), -1, dtype=torch.long)
    logits, value = model(frames, previous)
    assert logits.shape == (2, 14) and value.shape == (2,)
