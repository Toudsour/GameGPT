"""Phasic Policy Gradient (PPG) adhering to the unified Algorithm protocol."""

from copy import deepcopy

import torch
import torch.nn.functional as F

from . import ppo


def build_optimizer(model, config):
    name = config.get("optimizer", "adam")
    kwargs = dict(lr=config["learning_rate"], eps=1e-5, fused=next(model.parameters()).is_cuda)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), weight_decay=config.get("weight_decay", 0.01), **kwargs
        )
    raise ValueError(f"Unknown optimizer {name!r}")


def _run_value_epoch(net, optimizer, batch, config, reference_logp=None):
    losses = []
    for index in ppo.iter_minibatches(batch, config):
        logits, values = ppo.forward_minibatch(net, batch, config, index)
        loss = 0.5 * F.mse_loss(values, batch[-1][index])
        if reference_logp is not None:
            clone_kl = F.kl_div(
                logits.log_softmax(-1),
                reference_logp[index],
                reduction="batchmean",
                log_target=True,
            )
            loss = loss + config.get("clone_weight", 1.0) * clone_kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), config["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean()


class PPGAlgorithm:
    """Decouple policy and value optimization into policy and auxiliary phases."""

    def __init__(self, model, config):
        self.config = config
        self.interval = config.get("phase_interval", 4)
        self.aux_epochs = config.get("aux_epochs", 2)
        if min(self.interval, self.aux_epochs) < 1:
            raise ValueError("Phases must have positive lengths")
        self.optimizer = build_optimizer(model, config)
        self.critic = deepcopy(model)
        self.critic.frame_head = None
        self.critic_optimizer = build_optimizer(self.critic, config)
        self.pending = []

    def state_dict(self):
        return dict(
            optimizer=self.optimizer.state_dict(),
            critic=self.critic.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),
            pending=self.pending,
        )

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.critic.load_state_dict(state["critic"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        device = next(self.critic.parameters()).device
        self.pending = [tuple(x.to(device) for x in batch) for batch in state["pending"]]

    def update(self, model, batch, *, aux_loss_fn=None, world_model_targets=None):
        stats = ppo.ppo_update(
            model,
            self.optimizer,
            batch,
            dict(self.config, value_weight=0.0),
            aux_loss_fn=aux_loss_fn,
            world_model_targets=world_model_targets,
        )
        stats["critic_loss"] = _run_value_epoch(
            self.critic, self.critic_optimizer, batch, self.config
        ).item()
        self.pending.append((batch[0], batch[1], batch[-1]))
        if len(self.pending) == self.interval:
            stats["auxiliary_loss"] = self.finish(model)
        return stats

    def finish(self, model):
        if not self.pending:
            return None
        cfg = self.config
        references = [ppo.predict_batch(model, b, cfg)[0].log_softmax(-1) for b in self.pending]
        losses = []
        for _ in range(self.aux_epochs):
            for batch, ref in zip(self.pending, references, strict=True):
                losses.append(_run_value_epoch(model, self.optimizer, batch, cfg, ref))
                _run_value_epoch(self.critic, self.critic_optimizer, batch, cfg)
        self.pending.clear()
        return torch.stack(losses).mean().item()
