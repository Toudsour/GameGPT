"""Phasic policy gradient with a separate critic and an auxiliary value head.

The auxiliary phase distils a block of fixed return targets into the policy.
Its KL reference is the policy *after* the block's policy updates. The extra
critic, frozen targets and old logits never participate in inference.
"""

from copy import deepcopy

import torch
import torch.nn.functional as F

from . import ppo


def optimizer_for(model, config):
    name = config.get("optimizer", "adam")
    args = dict(lr=config["learning_rate"], eps=1e-5, fused=next(model.parameters()).is_cuda)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **args)
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), weight_decay=config.get("weight_decay", 0.01), **args
        )
    raise ValueError(f"Unknown optimizer {name!r}")


def _value_epoch(net, optimizer, batch, config, reference=None):
    losses = []
    for index in ppo.minibatches(batch, config):
        logits, values = ppo.forward_batch(net, batch, config, index)
        regression = 0.5 * F.mse_loss(values, batch[-1][index])
        loss = regression
        if reference is not None:
            clone = F.kl_div(
                logits.log_softmax(-1), reference[index], reduction="batchmean", log_target=True
            )
            loss = loss + config.get("clone_weight", 1.0) * clone
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), config["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean()


class Phasic:
    def __init__(self, model, config):
        self.config = config
        self.interval = config.get("phase_interval", 4)
        self.epochs = config.get("aux_epochs", 2)
        if min(self.interval, self.epochs) < 1:
            raise ValueError("Phases must have positive lengths")
        self.critic = deepcopy(model)
        self.optimizer = optimizer_for(self.critic, config)
        self.pending = []

    def state_dict(self):
        # Only the resumable training checkpoint needs a partially filled buffer.
        return dict(
            critic=self.critic.state_dict(),
            optimizer=self.optimizer.state_dict(),
            pending=self.pending,
        )

    def load_state_dict(self, state):
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
        device = next(self.critic.parameters()).device
        self.pending = [tuple(x.to(device) for x in batch) for batch in state["pending"]]

    def update(self, model, optimizer, batch, *, replay=None):
        stats = ppo.update(
            model, optimizer, batch, dict(self.config, value_weight=0.0), replay=replay
        )
        stats["critic_loss"] = _value_epoch(self.critic, self.optimizer, batch, self.config).item()
        self.pending.append((batch[0], batch[1], batch[-1]))
        if len(self.pending) == self.interval:
            stats["auxiliary_loss"] = self.finish(model, optimizer)
        return stats

    def finish(self, model, optimizer):
        if not self.pending:
            return None
        cfg = self.config
        refs = [ppo.predict(model, b, cfg)[0].log_softmax(-1) for b in self.pending]
        losses = []
        for _ in range(self.epochs):
            for batch, ref in zip(self.pending, refs, strict=True):
                losses.append(_value_epoch(model, optimizer, batch, cfg, ref))
                _value_epoch(self.critic, self.optimizer, batch, cfg)
        self.pending.clear()
        return torch.stack(losses).mean().item()
