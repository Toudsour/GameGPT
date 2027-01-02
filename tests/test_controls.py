"""Controller layouts, visual inputs and model architecture presets."""

from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gamegpt.config import MODEL_PRESETS, apply_preset, load_config
from gamegpt.envs import make_env, make_pixel_env
from gamegpt.envs.controls import (
    FULL_ACTIONS,
    LAYOUTS,
    action_layout,
    layout_for,
    remap_controls,
    validate_interface,
)
from gamegpt.envs.openings import eval_openings, resolve_image_shape
from gamegpt.models import Agent, build_model, joint_logits
from gamegpt.pipeline import initialize_policy


def test_layout_and_factorized_marginals():
    assert len(set(FULL_ACTIONS)) == 36
    assert set(LAYOUTS["standard14"]) < set(FULL_ACTIONS)
    assert set(action_layout(True)) < set(LAYOUTS["standard14"])
    for keys in FULL_ACTIONS:
        assert not {"UP", "DOWN"} <= set(keys)
        assert not {"LEFT", "RIGHT"} <= set(keys)
        assert not set(keys) & {"START", "SELECT"}
    with pytest.raises(ValueError):
        action_layout(True, "standard14")
    with pytest.raises(ValueError):
        remap_controls(action_layout(True), action_layout())
    with pytest.raises(ValueError):
        validate_interface({"name": "mario", "controls": "standard14"}, 12, {})
    x = torch.randn(5, 10, requires_grad=True)
    joint = joint_logits(x).softmax(-1)
    for i, values in enumerate(
        product(("", "RIGHT", "LEFT"), ("", "UP", "DOWN"), ("", "A"), ("", "B"))
    ):
        assert FULL_ACTIONS[i] == tuple(filter(None, values))
    for axis, head in enumerate(x.split((3, 3, 2, 2), -1)):
        reduced = joint.view(5, 3, 3, 2, 2).movedim(1 + axis, 1).flatten(2).sum(-1)
        torch.testing.assert_close(reduced, head.softmax(-1))
    (-joint[:, 0].log().mean()).backward()
    assert torch.all(x.grad.abs().sum(0) > 0)


@pytest.mark.rom
@pytest.mark.parametrize("controls", ["standard14", "full36"])
def test_same_controller_masks_in_both_interfaces(controls):
    cfg = load_config(Path("configs/ppo.yaml"))["env"]
    cfg["controls"] = controls
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Local ROM required")
    display = make_pixel_env({k: cfg[k] for k in ("name", "rom", "controls")})
    with make_env(cfg) as game:
        assert game.action_space.n == display.action_space.n == len(layout_for(cfg))
        assert game.actions == display.actions
        for keys in game.actions:
            np.testing.assert_equal(game.masks[keys], display.masks[keys])
        assert len({m.tobytes() for m in game.masks.values()}) == len(game.actions) + 1
    display.close()


def test_model_presets_and_vit_spatial_attention():
    cfg = load_config(Path("configs/ppo.yaml"))
    for name in MODEL_PRESETS:
        candidate = apply_preset(cfg, name)
        env = candidate["env"]
        with torch.device("meta"):
            net = build_model(
                env.get("image_size", (56, 60)), len(layout_for(env)), candidate["model"]
            )
        assert sum(p.numel() for p in net.parameters()) < 51_000_000
    model = Agent((56, 60), 36, 2, 32, 1, 2, encoder="vit", factorized=True)
    y, v = model(torch.randint(255, (3, 2, 56, 60)), torch.tensor([[-1, 0], [-2, -1], [4, 8]]))
    (y.sum() + v.sum()).backward()
    assert y.shape == (3, 36) and torch.isfinite(model.vision.patch.weight.grad).all()
    assert not model.vision.layers[0].causal and model.blocks[0].causal


def test_configs_use_standard14_controls():
    for stem in (
        "ppo",
        "ppg",
        "intrinsic_episodic",
        "intrinsic_rnd",
        "intrinsic_goals",
        "intrinsic_control",
        "intrinsic_dynamics",
    ):
        cfg = load_config(Path(f"configs/{stem}.yaml"))
        assert layout_for(cfg["env"]) == LAYOUTS["standard14"]


def test_initialize_rejects_incompatible_control_layouts(tmp_path):
    model = Agent((8, 8), 12, 3, 16, 1, 2)
    config = dict(env=dict(name="mario"), model=dict(context=3, width=16, layers=1, heads=2))
    path = tmp_path / "incompatible.pt"
    torch.save(dict(model=model.state_dict(), config=config, shape=(8, 8), actions=12), path)
    target = dict(
        config,
        env=dict(name="mario", down_button=True),
        train=dict(initialize=path, initialize_sha256=sha256(path.read_bytes()).hexdigest()),
    )
    with pytest.raises(ValueError, match="Incompatible"):
        initialize_policy(model, SimpleNamespace(actions=12, shape=(8, 8)), target)


def test_image_shape_is_consistent_and_explicit():
    assert resolve_image_shape(False, None) == (56, 60)
    assert resolve_image_shape(False, [112, 120]) == (112, 120)
    assert resolve_image_shape(True, None) == (224, 240)
    for native, shape in ((True, [1, 1]), (False, []), (False, [1, -2]), (False, [1.5, 2])):
        with pytest.raises(ValueError):
            resolve_image_shape(native, shape)


@pytest.mark.rom
def test_higher_resolution_matches_pixel_and_scored_interface():
    cfg = load_config(Path("configs/intrinsic_episodic.yaml"))["env"]
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg = dict(cfg, image_size=[112, 120])
    base = eval_openings("base")[0]
    with make_env(cfg) as env:
        first = env.reset(options=base)[0]
        frame = env.step(12)[0]
        assert frame.shape == (112, 120)
    display = make_pixel_env(cfg)
    try:
        np.testing.assert_array_equal(display.reset(options=base)[0], first)
        np.testing.assert_array_equal(display.step_frame(12), frame)
    finally:
        display.close()


def test_remap_matches_physical_chords_regardless_of_key_order():
    assert remap_controls((("A", "RIGHT"), ()), ((), ("RIGHT", "A"))) == (1, 0)
    with pytest.raises(ValueError, match="duplicate"):
        remap_controls((("A", "B"),), (("A", "B"), ("B", "A")))
    with pytest.raises(ValueError, match="DOWN"):
        remap_controls((("DOWN",),), ((), ("UP",)))
