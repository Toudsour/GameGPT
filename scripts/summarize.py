"""Reduce the three release evaluation logs to aggregate JSON and a 32-row CSV."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "outputs/release-check"
STAGES = [f"{w}-{n}" for w in range(1, 9) for n in range(1, 5)]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, digest):
    report = json.loads((SOURCE / path).read_text())
    check(report["sha256"] == digest, f"Wrong checkpoint in {path}")
    return report


def campaigns(path, digest, split):
    report = read(path, digest)
    check(report["device"] == "cuda" and report["finished"] and not report["reset_history"], path)
    rows = report["episodes"]
    check(report["split"] == split and len(rows) == (1 if split == "base" else 128), path)
    for i, row in enumerate(rows):
        stages = row["stages"]
        names = [item["stage"] for item in stages]
        check(
            row["index"] == i and names and names == STAGES[: len(names)], "Unexpected stage order"
        )
        check(all(t["success"] for t in stages[:-1]), "Unexpected retry")
        check(row["decisions"] == sum(t["steps"] for t in stages), "Bad step count")
        check(row["cleared"] == sum(t["success"] for t in stages), "Bad stage count")
        check(row["success"] == (row["cleared"] == 32), "Unexpected campaign result")
    return rows


def main():
    model = ROOT / "checkpoints/best.pt"
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    metadata = torch.load(model, map_location="meta", weights_only=True)
    config = metadata["config"]
    base = campaigns("campaign.json", sha, "base")[0]
    held = campaigns("openings.json", sha, "test")
    check(base["success"] and base["start"]["frames"] == 0, "The base campaign did not finish")
    suite = read(f"suite/{sha}.json", sha)
    spec = suite["spec"]
    check(
        spec["device"] == "cuda" and spec["split"] == "test" and spec["cases_per_stage"] == 128,
        "Expected all 128 held-out cases per stage on GPU",
    )
    check(
        spec["sample_seed"] is None and not spec["freeze_frame"] and spec["stages"] == STAGES,
        "Expected greedy decisions on live frames",
    )
    for field in ("down_button", "max_steps", "stall_steps", "repeat"):
        check(spec[field] == config["env"][field], f"Inconsistent {field}")
    case_list = [episode["start"] for episode in held]
    check(
        Counter(c["profile"] for c in case_list) == dict(idle=32, forward=32, backward=32, jump=32),
        "Incorrect opening profile counts",
    )
    check(all(c["frames"] % 4 == 3 for c in case_list), "Unexpected test phase")
    results = []
    for stage, segment in zip(STAGES, base["stages"], strict=True):
        level = suite["results"][stage]
        trials = level["episodes"]
        check([r["start"] for r in trials] == case_list, f"Unmatched starts in {stage}")
        check(level["base"]["start"] == base["start"], f"Wrong original start in {stage}")
        counts = Counter(r["reason"] for r in trials)
        check(
            counts == level["outcomes"] and counts["success"] == level["wins"],
            f"Wrong total at {stage}",
        )
        check(
            all(r["success"] == (r["reason"] == "success") for r in trials), "Inconsistent result"
        )
        results.append(
            dict(
                stage=stage,
                campaign_decisions=segment["steps"],
                campaign_lives=segment["lives"],
                independent_base_win=int(level["base"]["success"]),
                test_wins=counts["success"],
                test_attempts=len(trials),
                test_rate=counts["success"] / len(trials),
                deaths=counts["death"],
                stalls=counts["stalled"],
                timeouts=counts["timeout"],
            )
        )
    total = suite["summary"]
    for key, col in [
        ("wins", "test_wins"),
        ("attempts", "test_attempts"),
        ("base_wins", "independent_base_win"),
    ]:
        check(total[key] == sum(r[col] for r in results), f"Bad aggregate {key}")
    check(total["stages_at_90"] == sum(r["test_wins"] >= 116 for r in results), "Bad 90% count")
    check(total["stages_cleared"] == sum(r["test_wins"] > 0 for r in results), "Bad stage coverage")
    dist = Counter(r["cleared"] for r in held)
    summary = dict(
        checkpoint=dict(
            file="checkpoints/best.pt",
            sha256=sha,
            parameters=sum(t.numel() for t in metadata["model"].values()),
        ),
        protocol=dict(
            device="cuda",
            strategy="greedy",
            context=config["model"]["context"],
            image_shape=list(metadata["shape"]),
            actions=metadata["actions"],
            down_replaces_b=spec["down_button"],
            frames_per_action=spec["repeat"],
            max_decisions_per_stage=spec["max_steps"],
            stall_cutoff=None if spec["stall_steps"] > spec["max_steps"] else spec["stall_steps"],
            test_starts=128,
            base_in_training=True,
        ),
        campaign=dict(
            base=dict(
                cleared=base["cleared"],
                decisions=base["decisions"],
                lives=base["stages"][-1]["lives"],
            ),
            held_out=dict(
                wins=dist[32],
                attempts=len(held),
                most_stages_cleared=max(dist),
                stages_cleared_histogram=dict(sorted(dist.items())),
            ),
        ),
        independent_stages=dict(
            base=dict(wins=total["base_wins"], attempts=32),
            held_out={
                key: total[key]
                for key in [
                    "wins",
                    "attempts",
                    "rate",
                    "stages_cleared",
                    "stages_at_90",
                    "outcomes",
                ]
            },
        ),
    )
    target = ROOT / "results"
    target.mkdir(exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (target / "stages.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(summary["independent_stages"])


if __name__ == "__main__":
    main()
