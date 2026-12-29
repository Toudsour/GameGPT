"""Repair forgetting on original training examples with a bounded readout update."""

import argparse
import os
from pathlib import Path

from ..envs.controls import layout_for
from .data import Corpus
from .demos import read_demos
from .refine import encoded_windows


def project(head, x, y, margin=0.15, limit=128):
    """Project onto the most violated multiclass margin constraint, one at a time."""
    import torch

    with torch.no_grad():
        for i in range(limit + 1):
            logits = head(x)
            correct = logits.gather(1, y[:, None]).flatten()
            other, rival = logits.scatter(1, y[:, None], -torch.inf).max(1)
            gaps = correct - other
            minimum, j = gaps.min(0)
            if i == 0:
                initial = int((gaps <= 0).sum())
            if minimum >= margin * 0.99 or i == limit:
                break
            # Two opposite row shifts, including the bias as a constant feature.
            scale = (margin - minimum) / (2 * (x[j].square().sum() + 1))
            for row, sign in ((y[j], 1), (rival[j], -1)):
                head.weight[row].add_(sign * scale * x[j])
                head.bias[row].add_(sign * scale)
        return dict(before=initial, after=int((gaps <= 0).sum()), updates=i, margin=float(minimum))


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, default=Path("outputs/mario-lab/teacher.json.gz"))
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output path")
    import torch

    from ..checkpoint import save_atomic
    from ..inference import load_policy

    torch.set_num_threads(4)
    model, cfg, digest = load_policy(args.init, "cpu")
    if model.factorized:
        p.error("Readout projection requires a categorical policy")
    rows, spec = read_demos(args.teacher)
    original = [r for r in rows if not r.start["frames"]]
    corpus = Corpus.render(
        original, spec["env"], "cpu", size=model.input_size, context=model.context, workers=4
    )
    windows = corpus.windows(layout_for(cfg), model.context)
    with torch.no_grad():
        x = torch.cat([model.policy_features(z) for z in encoded_windows(model, windows)])
    result = project(model.policy, x, windows.labels)
    print("Training decisions", len(x), result, flush=True)
    if result["after"]:
        raise RuntimeError("Could not recover the anchor predictions within budget")
    policy = torch.load(args.init, map_location="cpu", weights_only=True)
    policy["model"] = model.state_dict()
    policy["config"]["retention"] = dict(parent=digest, examples=len(x), **result)
    save_atomic(policy, args.output)


if __name__ == "__main__":
    main()
