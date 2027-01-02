"""Composable auxiliary loss objectives (e.g. demonstration replay, world-model loss)."""

from ..data.dataset import TrajectoryCorpus, make_demo_replay
from ..envs.controls import layout_for


def combine_aux_losses(terms):
    """Combine a list of (weight, loss_fn(model)) pairs into a single scalar callable."""
    active = [(float(weight), fn) for weight, fn in terms if weight and fn is not None]
    if not active:
        return None

    def total_aux_loss(model):
        total = None
        for weight, fn in active:
            value = weight * fn(model)
            total = value if total is None else total + value
        return total

    return total_aux_loss


def build_aux_loss(config, device):
    """Instantiate declarative auxiliary objectives from config['aux_losses']."""
    specs = config.get("aux_losses") or []
    if not specs:
        return None
    terms = []
    actions = layout_for(config["env"])
    context = config["model"]["context"]
    base_seed = config["train"]["seed"]
    for i, spec in enumerate(specs):
        kind = spec["type"]
        weight = float(spec.get("weight", 1.0))
        if weight <= 0:
            continue
        if kind == "demo_replay":
            corpus = TrajectoryCorpus.from_archive(spec["path"], device, context=max(32, context))
            windows = corpus.build_windows(actions, context)
            fn = make_demo_replay(windows, int(spec.get("batch_size", 128)), base_seed + 1001 + i)
            terms.append((weight, fn))
        else:
            raise ValueError(f"Unknown auxiliary loss type {kind!r}")
    return combine_aux_losses(terms)
