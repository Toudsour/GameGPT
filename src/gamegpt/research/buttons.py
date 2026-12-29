"""Measure the causal effect of suppressing controller choices on a frozen policy."""

import argparse
import os
from pathlib import Path

from ..envs import mario
from ..envs.controls import layout_for
from .panels import new_pool, panel, summarize


class Masked:
    """Keep the policy's observation and history intact, even with a factorized head."""

    def __init__(self, model, indices):
        self.model = model
        self.context = model.context
        self.actions = model.actions
        self.position = model.position
        self.encode = model.encode
        self.indices = indices

    def eval(self):
        self.model.eval()
        return self

    def decide(self, tokens):
        scores, values = self.model.decide(tokens)
        for index in self.indices:
            scores[:, index] = -float("inf")
        return scores, values


class DropInput(Masked):
    """For synchronized trials only. The next input contains the executed neutral action."""

    def __init__(self, model, neutral, at):
        super().__init__(model, ())
        self.neutral = neutral
        self.at = at
        self.step = 0
        self.affected = None

    def decide(self, tokens):
        scores, values = self.model.decide(tokens)
        self.step += 1
        if self.step == self.at:
            self.affected = (scores.argmax(-1) != self.neutral).tolist()
            scores.fill_(-float("inf"))
            scores[:, self.neutral] = 0.0
        return scores, values


def stress(model, cfg, pool, device):
    from ..evaluate import run_trials

    base = mario.start_cases("base")[0]
    attempts = changed = passed = changed_passed = 0
    for at in range(10, 151, 20):
        policy = DropInput(model, layout_for(cfg).index(()), at)
        outcomes = run_trials(
            policy, cfg, [base] * pool.count, pool.count, device, shared_pool=pool, log_every=0
        )
        for row in outcomes:
            if row["steps"] < at:
                raise ValueError("A base trial ended before the planned input loss")
            affected = policy.affected[row["index"]]
            attempts += 1
            changed += int(affected)
            passed += int(row["success"])
            changed_passed += int(affected and row["success"])
    return dict(wins=passed, attempts=attempts, changed=changed, wins_after_change=changed_passed)


def main():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cases", type=int, default=8)
    p.add_argument(
        "--stress",
        action="store_true",
        help="Lose one control input per original start, at eight fixed offsets",
    )
    args = p.parse_args()
    import torch

    from ..campaign import play_campaign
    from ..inference import load_policy
    from ..suite import _cases

    torch.set_num_threads(4)
    model, cfg, digest = load_policy(args.checkpoint, args.device)
    base = mario.start_cases("base")[0]
    cases = _cases(mario, "dev", args.cases) + [base]
    actions = layout_for(cfg)
    print(digest, flush=True)
    with new_pool(cfg) as pool:
        if args.stress:
            print("Input loss", stress(model, cfg, pool, args.device), flush=True)
            return
        for button in (None, "UP", "DOWN", "B"):
            # The B control ablation removes B alone and keeps running combinations.
            blocked = [
                i
                for i, keys in enumerate(actions)
                if (keys == ("B",) if button == "B" else button in keys)
            ]
            policy = Masked(model, blocked)
            scores, _ = panel(policy, pool, cases, args.device)
            summary = summarize(scores, False)
            game = play_campaign(policy, cfg, args.device, base)
            print(
                button or "all",
                dict(
                    base=summary["base"],
                    wins=summary["wins"],
                    attempts=summary["attempts"],
                    last_stage_base=int(scores[-1, -1]),
                    campaign=game["cleared"],
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
