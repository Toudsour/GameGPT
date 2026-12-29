"""Controller layouts, visual input and model compatibility."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from gamegpt.cli import get_config
from gamegpt.envs import make, make_screen
from gamegpt.envs.controls import (
    FULL,
    LAYOUTS,
    action_layout,
    layout_for,
    remap,
    validate_interface,
)
from gamegpt.envs.mario import start_cases
from gamegpt.model import Agent, joint_logits
from gamegpt.research.offline import DESIGNS, design
from gamegpt.training.trainer import expand_controller


def test_layout_and_factorized_marginals():
    assert len(set(FULL)) == 36
    assert set(LAYOUTS["standard14"]) < set(FULL)
    assert set(action_layout(True)) < set(LAYOUTS["standard14"])
    for keys in FULL:
        assert not {"UP", "DOWN"} <= set(keys)
        assert not {"LEFT", "RIGHT"} <= set(keys)
        assert not set(keys) & {"START", "SELECT"}
    with pytest.raises(ValueError):
        action_layout(True, "standard14")
    with pytest.raises(ValueError):
        remap(action_layout(True), action_layout())
    x = torch.randn(5, 10, requires_grad=True)
    joint = joint_logits(x).softmax(-1)
    for i, values in enumerate(
        product(("", "RIGHT", "LEFT"), ("", "UP", "DOWN"), ("", "A"), ("", "B"))
    ):
        assert FULL[i] == tuple(filter(None, values))
    for axis, head in enumerate(x.split((3, 3, 2, 2), -1)):
        reduced = joint.view(5, 3, 3, 2, 2).movedim(1 + axis, 1).flatten(2).sum(-1)
        torch.testing.assert_close(reduced, head.softmax(-1))
    (-joint[:, 0].log().mean()).backward()
    assert torch.all(x.grad.abs().sum(0) > 0)


def test_transfer_maps_physical_buttons_and_padding():
    torch.manual_seed(314)
    old = Agent((16, 16), 12, 3, 32, 1, 2)
    new = Agent((16, 16), 14, 3, 32, 1, 2)
    before = action_layout(True)
    after = LAYOUTS["standard14"]
    new.load_state_dict(expand_controller(old.state_dict(), before, after))
    index = torch.tensor(remap(before, after))
    assert index[2] == 12
    previous = torch.tensor([[-2, -1, 2], [3, 7, 2]])
    images = torch.randint(0, 255, (2, 3, 16, 16), dtype=torch.uint8)
    a, v = old(images, previous)
    b, w = new(images, torch.where(previous < 0, previous, index[previous]))
    torch.testing.assert_close(a, b[:, index])
    torch.testing.assert_close(v, w)
    assert torch.equal(index[a.argmax(1)], b.argmax(1))
    with pytest.raises(ValueError):
        validate_interface({"name": "mario", "controls": "standard14"}, 12, {})


@pytest.mark.rom
@pytest.mark.parametrize("controls", ["standard14", "full36"])
def test_same_controller_masks_in_both_interfaces(controls):
    cfg = get_config(Path("configs/research.yaml"))["env"]
    cfg["controls"] = controls
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Local ROM required")
    display = make_screen({k: cfg[k] for k in ("name", "rom", "controls")})
    with make(cfg) as game:
        assert game.action_space.n == display.action_space.n == len(layout_for(cfg))
        assert game.actions == display.actions
        for keys in game.actions:
            np.testing.assert_equal(game.masks[keys], display.masks[keys])
        assert len({m.tobytes() for m in game.masks.values()}) == len(game.actions) + 1
    display.close()


def test_model_designs_and_vit_spatial_attention():
    cfg = get_config(Path("configs/research.yaml"))
    for name in DESIGNS:
        candidate = design(cfg, name)
        env = candidate["env"]
        with torch.device("meta"):
            net = Agent(env.get("image_size", (56, 60)), len(layout_for(env)), **candidate["model"])
        assert sum(p.numel() for p in net.parameters()) < 51_000_000
    assert "initialize" in cfg["train"]
    m = Agent((56, 60), 36, 2, 32, 1, 2, encoder="vit", factorized=True)
    y, v = m(torch.randint(255, (3, 2, 56, 60)), torch.tensor([[-1, 0], [-2, -1], [4, 8]]))
    (y.sum() + v.sum()).backward()
    assert y.shape == (3, 36) and torch.isfinite(m.vision.patch.weight.grad).all()
    assert not m.vision.layers[0].causal and m.blocks[0].causal


def test_new_configs_keep_vertical_buttons_and_legacy_sources():
    for stem in ("mario", "rnd", "goals", "control", "dynamics", "research"):
        cfg = get_config(Path(f"configs/{stem}.yaml"))
        assert layout_for(cfg["env"]) == LAYOUTS["standard14"]
    assert layout_for(get_config(Path("configs/all-stages.yaml"))["env"]) == LAYOUTS["release12"]
    assert layout_for(get_config(Path("configs/legacy.yaml"))["env"]) == LAYOUTS["legacy12"]


def test_expansion_is_not_implicit_for_equal_sized_incompatible_tables(tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace

    from gamegpt.training.trainer import initialize_policy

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
    from gamegpt.envs.mario_screen import image_shape

    assert image_shape(False, None) == (56, 60)
    assert image_shape(False, [112, 120]) == (112, 120)
    assert image_shape(True, None) == (224, 240)
    for native, shape in ((True, [1, 1]), (False, []), (False, [1, -2]), (False, [1.5, 2])):
        with pytest.raises(ValueError):
            image_shape(native, shape)


@pytest.mark.rom
def test_higher_resolution_matches_screen_and_scored_interface():
    cfg = get_config(Path("configs/mario.yaml"))["env"]
    if not Path(cfg["rom"]).is_file():
        pytest.skip("Requires local ROM")
    cfg = dict(cfg, image_size=[112, 120])
    base = start_cases("base")[0]
    with make(cfg) as env:
        first = env.reset(options=base)[0]
        frame = env.step(12)[0]
        assert frame.shape == (112, 120)
    display = make_screen(cfg)
    try:
        np.testing.assert_array_equal(display.reset(options=base)[0], first)
        np.testing.assert_array_equal(display.frame(12), frame)
    finally:
        display.close()


def test_suppressing_a_direction_leaves_all_other_scores_and_weights_intact():
    from gamegpt.research.buttons import Masked

    model = Agent((8, 8), 36, 3, 32, 1, 2, factorized=True)
    tokens = torch.randn(4, 3, 32)
    down = [i for i, keys in enumerate(FULL) if "DOWN" in keys]
    keep = [i for i in range(36) if i not in down]
    scores, _ = model.decide(tokens)
    masked, _ = Masked(model, down).decide(tokens)
    assert torch.isneginf(masked[:, down]).all()
    torch.testing.assert_close(scores[:, keep], masked[:, keep])
    torch.testing.assert_close(scores, model.decide(tokens)[0])


def test_remap_matches_physical_chords_regardless_of_key_order():
    assert remap((("A", "RIGHT"), ()), ((), ("RIGHT", "A"))) == (1, 0)
    with pytest.raises(ValueError, match="duplicate"):
        remap((("A", "B"),), (("A", "B"), ("B", "A")))
    with pytest.raises(ValueError, match="DOWN"):
        remap((("DOWN",),), ((), ("UP",)))


def test_a_lost_input_updates_the_history_with_the_executed_control():
    from gamegpt.inference import GreedyPolicy
    from gamegpt.research.buttons import DropInput

    net = Agent((8, 8), 14, 2, 16, 1, 2)
    with torch.no_grad():
        net.policy.bias[6] = 20
    intervention = DropInput(net, 0, 2)
    policy = GreedyPolicy(intervention, 2, "cpu")
    observation = np.zeros((2, 8, 8), np.uint8)
    assert policy.act(observation) == [6, 6]
    assert policy.act(observation) == [0, 0]
    assert intervention.affected == [True, True]
    assert policy.previous.tolist() == [[0], [0]]
    assert policy.act(observation) == [6, 6]
