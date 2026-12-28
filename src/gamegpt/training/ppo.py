"""Clipped PPO on complete causal contexts, with GAE at rollout boundaries."""

import torch
import torch.nn.functional as F


def gae(rewards, values, done, bootstrap, gamma, gae_lambda):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(bootstrap)
    # The benchmark is finite-horizon. Exhausting its budget is a failed attempt.
    for i in reversed(range(len(rewards))):
        discount = gamma * (~done[i])
        delta = rewards[i] + discount * bootstrap - values[i]
        carry = delta + discount * gae_lambda * carry
        advantages[i] = carry
        bootstrap = values[i]
    return advantages, advantages + values


@torch.no_grad()
def collect(pool, model, history, config, device):
    frames, controls, actions, rewards, dones, logps, values, outcomes = ([] for _ in range(8))
    cached = config.get("cache_embeddings", False)
    if cached:
        # Parameters do not change during collection. Rebuild all tokens after each update.
        tokens = model.encode(history.frames, history.previous)
    for _ in range(config["horizon"]):
        frames.append(history.frames)
        controls.append(history.previous)
        if cached:
            logits, value = model.decide(tokens)
        else:
            logits, value = model(history.frames, history.previous)
        # Gumbel-max sampling without a distribution validation or device sync.
        action = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        logp = logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
        obs, reward, done, infos = pool.step(action.cpu().tolist())
        done = torch.as_tensor(done, device=device)
        history.advance(obs, action, done)
        if cached:
            latest = model.encode(history.frames[:, -1:], history.previous[:, -1:])
            past = tokens[:, 1:].masked_fill(done[:, None, None], 0.0)
            tokens = torch.cat((past, latest), dim=1)
        actions.append(action)
        rewards.append(torch.as_tensor(reward, device=device))
        dones.append(done)
        logps.append(logp)
        values.append(value)
        outcomes.extend(info for info in infos if info is not None)
    _, bootstrap = model.decide(tokens) if cached else model(history.frames, history.previous)
    advantages, returns = gae(
        torch.stack(rewards),
        torch.stack(values),
        torch.stack(dones),
        bootstrap,
        config["gamma"],
        config["gae_lambda"],
    )
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    batch = tuple(torch.cat(seq) for seq in (frames, controls, actions, logps))
    return (*batch, advantages.flatten(), returns.flatten()), outcomes


def chunk_forward(model, frames, previous, indices):
    """Overlapping windows share CNN work and retain their own causal attention."""

    def gather(x):
        return torch.cat((x[indices[:, 0], :-1], x[indices, -1]), dim=1)

    tokens = model.encode(gather(frames), gather(previous))
    windows = tokens.unfold(1, model.context, 1).transpose(2, 3).flatten(0, 1)
    # A PPO segment can contain an automatic reset. Apply each window's actual
    # left padding so no preceding episode contributes activations or gradients.
    padding = previous[indices.flatten()] == -2
    windows = windows.masked_fill(padding.unsqueeze(-1), 0.0)
    return model.decide(windows)


def update(model, optimizer, batch, config, *, replay=None):
    stats = []
    length = len(batch[0])
    device = batch[0].device
    chunk = config.get("chunk_size", 1)
    if chunk > 1:
        if config["horizon"] % chunk or config["minibatch"] % chunk:
            raise ValueError("A chunk must divide both horizon and minibatch")
        segments = torch.arange(length, device=device).view(-1, config["envs"]).T.reshape(-1, chunk)
    for _ in range(config["epochs"]):
        permutation = torch.randperm(length // chunk, device=device)
        for ids in permutation.split(config["minibatch"] // chunk):
            index = segments[ids].flatten() if chunk > 1 else ids
            actions, old_logp, advantages, returns = (x[index] for x in batch[2:])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if chunk > 1:
                    logits, values = chunk_forward(model, batch[0], batch[1], index.view(-1, chunk))
                else:
                    logits, values = model(batch[0][index], batch[1][index])
            logp = logits.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1).mean()
            delta = logp.gather(1, actions[:, None]).squeeze(1) - old_logp
            ratio = delta.exp()
            clip = config["clip"]
            surrogate = torch.minimum(
                ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
            )
            policy_loss = -surrogate.mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + config["value_weight"] * value_loss - config["entropy"] * entropy
            kl = ((ratio - 1) - delta).mean().detach()
            if kl.item() > config["target_kl"] and stats:
                return _stats(stats)
            extra = []
            if replay is not None:
                imitation = replay(model)
                loss = loss + config["replay_weight"] * imitation
                extra.append(imitation)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            stats.append(torch.stack((policy_loss, value_loss, entropy, kl, nnorm, *extra)).detach())
    return _stats(stats)


def _stats(stats):
    keys = ("policy_loss", "value_loss", "entropy", "kl", "gradient_norm")
    if len(stats[0]) == len(keys) + 1:
        keys += ("replay_loss",)
    return dict(
        updates_used=len(stats), **dict(zip(keys, torch.stack(stats).mean(0).tolist(), strict=True))
    )
