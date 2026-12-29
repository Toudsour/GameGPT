"""Stable NES control vocabularies. Indices in old policies have two meanings."""

from itertools import product

HORIZONTAL = ("", "RIGHT", "LEFT")
VERTICAL = ("", "UP", "DOWN")
FACES = ((), ("A",), ("B",), ("A", "B"))
ACTIONS = tuple(tuple(filter(None, (d, *buttons))) for d, buttons in product(HORIZONTAL, FACES))
# Last axis changes fastest, matching the joint logits of the factorized policy.
FULL = tuple(
    tuple(filter(None, keys)) for keys in product(HORIZONTAL, VERTICAL, ("", "A"), ("", "B"))
)
LAYOUTS = {
    "legacy12": ACTIONS,
    "release12": tuple(("DOWN",) if keys == ("B",) else keys for keys in ACTIONS),
    "standard14": (*ACTIONS, ("DOWN",), ("UP",)),
    "full36": FULL,
}


def action_layout(down_button=False, controls=None):
    if controls is not None and down_button:
        raise ValueError("Choose either controls or the legacy down_button flag")
    name = ("release12" if down_button else "legacy12") if controls is None else controls
    if name not in LAYOUTS:
        raise ValueError(f"Unknown controller layout {name!r}")
    return LAYOUTS[name]


def layout_for(env):
    return action_layout(env.get("down_button", False), env.get("controls"))


def remap(source, target):
    """Map by physical buttons. No missing key may silently turn into a different one."""
    lookup = {frozenset(keys): i for i, keys in enumerate(target)}
    if len(lookup) != len(target):
        raise ValueError("Target has duplicate control combinations")
    try:
        return tuple(lookup[frozenset(keys)] for keys in source)
    except KeyError as error:
        raise ValueError(f"Missing control combination: {sorted(error.args[0])}") from error


def validate_interface(env, actions, model):
    if env["name"] == "mario" and len(layout_for(env)) != actions:
        raise ValueError("Controller layout does not match action count")
    if model.get("factorized") and env.get("controls") != "full36":
        raise ValueError("Factorized actions require the full36 layout")
