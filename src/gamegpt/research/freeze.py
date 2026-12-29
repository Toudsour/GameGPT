"""Select exactly one eligible development candidate before accessing holdout cases."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from ..envs.mario import STAGES


def development_key(results):
    independent = results["suite"]
    run = results["campaign"]
    if independent["base"] != len(STAGES) or run["base"] != len(STAGES):
        return None
    both = independent["coverage"] == len(STAGES) and run["wins"] > 0
    return (
        both,
        run["wins"],
        run["depth"],
        independent["coverage"],
        independent["weak8"],
        independent["wins"],
    )


def freeze(candidates, output):
    winner = None
    best = None
    for checkpoint, report in candidates:
        data = json.loads(report.read_text())
        if (
            data["split"] != "dev"
            or data["suite"]["cases"] != 128
            or data["campaign"]["cases"] != 128
            or data["suite"]["attempts"] != 128 * len(STAGES)
        ):
            raise ValueError("Full development panels only")
        if sha256(checkpoint.read_bytes()).hexdigest() != data["sha256"]:
            raise ValueError(f"Policy does not match panel: {checkpoint}")
        score = development_key(data)
        if score is not None and (best is None or score > best):
            winner = (checkpoint, data["sha256"])
            best = score
    if winner is None:
        raise ValueError("No policy preserved both original runs")
    source, digest = winner
    payload = source.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Selected weights changed during selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(payload)
    return source, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--candidate",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("WEIGHTS", "DEV_JSON"),
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    source, digest = freeze(args.candidate, args.output)
    print(f"Selected {source} -> {args.output} (SHA256 {digest})")


if __name__ == "__main__":
    main()
