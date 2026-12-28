from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from gamegpt.envs import make, make_screen
from gamegpt.envs.mario_screen import start_cases
from gamegpt.model import Agent, reduce_gray
from gamegpt.study import designs
from gamegpt.training.explore import history_windows
from gamegpt.training.ppo import chunk_forward


def test_search_design_is_balanced_and_capped():
    plan = yaml.safe_load(Path("configs/search50.yaml").read_text())
    if not Path(yaml.safe_load(Path(plan["base"]).read_text())["env"]["rom"]).exists():
        pytest.skip("Requires local ROM")
    rows = list(designs(plan))
    assert len(rows) == 48
    assert max(t["parameters"] for t, c in rows) <= 50_000_000
    for size in plan["backbones"]:
        for c in plan["contexts"]:
            nr = [r["parameters"] for r, _ in rows if r["context"] == c and r["backbone"] == size]
            assert len(nr) == 3 and len(set(nr)) == 1
    plan["parameter_limit"] = 1
    with pytest.raises(ValueError, match="exceeds"):
        list(designs(plan))


@pytest.mark.parametrize("size", [(28, 30), (56, 60), (112, 120)])
def test_gray_matches_original_resize_exactly(size):
    rng = np.random.default_rng(901)
    x = rng.integers(0, 256, (4, 224, 240), dtype=np.uint8)
    expected = np.stack(
        [np.asarray(Image.fromarray(frame).resize(size[::-1], Image.Resampling.BOX)) for frame in x]
    )
    actual = reduce_gray(torch.from_numpy(x), size)
    np.testing.assert_array_equal(actual.numpy(), expected)
    with pytest.raises(ValueError):
        reduce_gray(torch.from_numpy(x), (13, 17))


@pytest.mark.parametrize("context", [1, 4, 16, 32])
def test_chunked_attention_logits_gradients_and_boundaries(context):
    torch.manual_seed(7)
    envs = 3
    t = 12
    h, w = 14, 15
    model = Agent((28, 30), 5, context, 32, 2, 2, input_size=(h, w), visual_grid=(4, 4))
    video = torch.randint(0, 256, (t, envs, h, w), dtype=torch.uint8)
    inputs = torch.randint(0, 5, (t, envs))
    inputs[0] = -1
    frames = history_windows(video, context, 0)
    prev = history_windows(inputs, context, -2)
    for time in (0, 3, 11):
        for i in range(envs):
            actual = frames[time * envs + i]
            real = video[max(0, time - context + 1) : time + 1, i]
            assert torch.equal(actual[-len(real) :], real)
            assert not actual[: -len(real)].count_nonzero()
            assert prev[time * envs + i, : -len(real)].eq(-2).all()
    ids = torch.arange(t * envs).reshape(t, envs).T.reshape(-1, 4)[[4, 0, 2, 7]]
    a, b = model(frames[ids.flatten()], prev[ids.flatten()])
    (a.sum() + b.sum()).backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad()
    c, d = chunk_forward(model, frames, prev, ids)
    (c.sum() + d.sum()).backward()
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=3e-5)


@pytest.mark.rom
def test_visual_validation_matches_scored_stage_without_scoring():
    config = yaml.safe_load(Path("configs/mario.yaml").read_text())["env"]
    if not Path(config["rom"]).exists():
        pytest.skip("Requires local ROM")
    for stage in ("1-1", "1-2", "1-3", "1-4"):
        expected = []
        with make(dict(config, stage=stage, monitor_only=True)) as game:
            for c in start_cases("dev")[:4]:
                obs, _ = game.reset(options=c)
                expected.append([obs] + [game.step(i)[0] for i in [1, 2, 3]])
        options = {} if stage == "1-1" else {"validation_stage": stage}
        screen = make_screen(dict(config, native=True, **options))
        try:
            for case, ref in zip(start_cases("dev")[:4], expected, strict=True):
                x, info = screen.reset(options=case)
                assert info == {}
                steps = np.stack([x] + [screen.frame(i) for i in (1, 2, 3)])
                np.testing.assert_array_equal(
                    reduce_gray(torch.from_numpy(steps), (56, 60)).numpy(), ref
                )
        finally:
            screen.close()
    with pytest.raises(ValueError):
        make_screen(dict(config, validation_stage="2-1"))


def test_score_is_symmetric_in_transfer_levels_and_weighs_source_twice():
    from gamegpt.study import objective

    assert objective([1.0, 1.0, 1.0, 1.0]) == 1.0
    assert objective([2.0, 3.0, 4.0, 5.0]) == pytest.approx(objective([2.0, 4.0, 5.0, 3.0]))
    assert objective([4.0, 1.0, 1.0, 1.0]) == pytest.approx(objective([1.0, 4.0, 4.0, 1.0]))
    with pytest.raises(ValueError):
        objective([1.0, 2.0])


def test_screening_includes_anchor_and_each_factor():
    from gamegpt.study import promote

    rows = [
        dict(
            id=str(i),
            backbone=i % 2,
            context=i % 3,
            input_size=[i % 2],
            score=10 - i,
            parameters=i,
            source=i,
        )
        for i in range(8)
    ]
    assert promote(rows, "6", 4, True) == ["6", "0", "1", "2"]
    assert promote(rows, "6", 4, False) == ["6", "7", "0", "1"]
    with pytest.raises(ValueError):
        promote(rows, "missing", 3, True)


def test_chunk_windows_do_not_mix_episodes_or_inflate_storage():
    x = torch.arange(64 * 4 * 16 * 16).reshape(64, 4, 16, 16)
    windows = history_windows(x, 32, 0)
    assert windows.shape == (256, 32, 16, 16)
    assert windows.untyped_storage().nbytes() == (64 + 31) * 4 * 16 * 16 * x.element_size()
    assert torch.equal(windows[128, :, 0, 0], x[1:33, 0, 0, 0])


def test_score_sensor_independent_of_input_size():
    from gamegpt.training.explore import compact_rollout

    class Camera:
        count = 2

        def reset(self, seed):
            self.rng = np.random.default_rng(seed)
            return self.frames([])

        def frames(self, actions):
            return self.rng.integers(256, size=(2, 32, 48), dtype=np.uint8)

    videos = []
    for size in ((8, 12), (16, 24), (32, 48)):
        m = Agent((32, 48), 5, 4, 32, 1, 2, input_size=size, visual_grid=(2, 3))
        batch, values, video = compact_rollout(Camera(), m, torch.device("cpu"), 0, 7, (16, 24))
        assert batch[0].shape == (14, 4, *size) and values.shape == (7, 2)
        videos.append(video)
    assert torch.equal(videos[0], videos[1]) and torch.equal(videos[0], videos[2])


def test_training_forbids_validation_stage(tmp_path):
    from gamegpt.training.explore import run

    with pytest.raises(ValueError, match="validation-only"):
        run({"env": {"validation_stage": "1-2"}}, tmp_path / "run", "cpu")
