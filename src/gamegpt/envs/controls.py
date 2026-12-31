"""Stable NES controller action vocabularies and remapping."""

from itertools import product

HORIZONTAL = ("", "RIGHT", "LEFT")
VERTICAL = ("", "UP", "DOWN")
FACES = ((), ("A",), ("B",), ("A", "B"))
ACTIONS = tuple(tuple(filter(None, (d, *buttons))) for d, buttons in product(HORIZONTAL, FACES))
# Last axis changes fastest, matching joint_logits() of the factorized policy.
FULL_ACTIONS = tuple(
    tuple(filter(None, keys)) for keys in product(HORIZONTAL, VERTICAL, ("", "A"), ("", "B"))
)
LAYOUTS = {
    "legacy12": ACTIONS,
    "release12": tuple(("DOWN",) if keys == ("B",) else keys for keys in ACTIONS),
    "standard14": (*ACTIONS, ("DOWN",), ("UP",)),
    "full36": FULL_ACTIONS,
}


def action_layout(down_button=False, controls=None):
    if controls is not None and down_button:
        raise ValueError("Choose either controls or the legacy down_button flag")
    name = ("release12" if down_button else "legacy12") if controls is None else controls
    if name not in LAYOUTS:
        raise ValueError(f"Unknown controller layout {name!r}")
    return LAYOUTS[name]


def layout_for(env_config):
    return action_layout(env_config.get("down_button", False), env_config.get("controls"))


def remap_controls(source, target):
    """Map action indices by physical button sets."""
    lookup = {frozenset(keys): i for i, keys in enumerate(target)}
    if len(lookup) != len(target):
        raise ValueError("Target has duplicate control combinations")
    try:
        return tuple(lookup[frozenset(keys)] for keys in source)
    except KeyError as error:
        raise ValueError(f"Missing control combination: {sorted(error.args[0])}") from error


def validate_interface(env_config, actions, model_config):
    if env_config["name"] == "mario" and len(layout_for(env_config)) != actions:
        raise ValueError("Controller layout does not match action count")
    if model_config.get("factorized") and env_config.get("controls") != "full36":
        raise ValueError("Factorized actions require the full36 layout")
