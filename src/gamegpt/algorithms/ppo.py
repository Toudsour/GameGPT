"""Clipped PPO algorithm, unified rollout collection and GAE computation."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..models import History, reduce_gray, weighted_frame_loss


@dataclass
class RolloutData:
    """Standard rollout container shared by all online reward sources and algorithms."""

    frames: torch.Tensor
    previous: torch.Tensor
    actions: torch.Tensor
    logps: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor
    bootstrap: torch.Tensor
    extrinsic_rewards: torch.Tensor
    outcomes: list[dict]
    video: torch.Tensor | None = None
    next_frames: torch.Tensor | None = None
    last_frames: torch.Tensor | None = None
    last_previous: torch.Tensor | None = None


def compute_gae(rewards, values, done, bootstrap, gamma, gae_lambda):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        discount = gamma * (~done[t])
        delta = rewards[t] + discount * bootstrap - values[t]
        carry = delta + discount * gae_lambda * carry
        advantages[t] = carry
        bootstrap = values[t]
    return advantages, advantages + values


def history_windows(sequence, context, fill):
    """Return a zero-copy view of sliding windows in time-major order."""
    prefix = sequence.new_full((context - 1, *sequence.shape[1:]), fill)
    return torch.cat((prefix, sequence)).unfold(0, context, 1).movedim(-1, 2).flatten(0, 1)


@torch.no_grad()
def collect_rollout(
    pool,
    model,
    device,
    horizon,
    *,
    history=None,
    seed=None,
    pixels_only=False,
    cache_embeddings=False,
    video_size=None,
    compact=False,
):
    """Unified rollout collector for scored and pixel-only environments."""
    actions, logps, values, rewards, dones, outcomes = ([] for _ in range(6))
    video = [] if (pixels_only or video_size is not None) else None
    ref_size = video_size or (pool.shape if video is not None else None)

    if pixels_only and compact:
        raw_frames, raw_controls, raw_next = [], [], []
        prev = torch.full((pool.count,), -1, device=device, dtype=torch.long)
        tokens = model.position.new_zeros(pool.count, model.context, model.position.size(-1))
        obs = torch.as_tensor(pool.reset(seed), device=device)
        for _ in range(horizon):
            video.append(reduce_gray(obs, ref_size))
            current = reduce_gray(obs, model.input_size)
            raw_frames.append(current)
            raw_controls.append(prev)
            tokens = torch.cat(
                (tokens[:, 1:], model.encode(current[:, None], prev[:, None])), dim=1
            )
            logits, value = model.decide(tokens)
            prev = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
            actions.append(prev)
            values.append(value)
            logps.append(logits.log_softmax(-1).gather(1, prev[:, None]).squeeze(1))
            obs = torch.as_tensor(pool.step_frames(prev.cpu().tolist()), device=device)
            raw_next.append(reduce_gray(obs, model.input_size))
        video.append(reduce_gray(obs, ref_size))
        values_t = torch.stack(values)
        dones_t = torch.zeros_like(values_t, dtype=torch.bool)
        dones_t[-1] = True
        return RolloutData(
            frames=history_windows(torch.stack(raw_frames), model.context, 0),
            previous=history_windows(torch.stack(raw_controls), model.context, -2),
            actions=torch.cat(actions),
            logps=torch.cat(logps),
            values=values_t,
            dones=dones_t,
            bootstrap=torch.zeros_like(values_t[0]),
            extrinsic_rewards=torch.zeros_like(values_t),
            outcomes=[],
            video=torch.stack(video),
            next_frames=torch.cat(raw_next),
        )

    if pixels_only:
        history = History(pool.reset(seed), model.context, device)
    elif history is None:
        raise ValueError("Scored rollouts require an initialized History buffer")

    frames, controls, next_frames = [], [], []
    ongoing = torch.zeros(len(history.frames), dtype=torch.bool, device=device)
    tokens = model.encode(history.frames, history.previous) if cache_embeddings else None
    for _ in range(horizon):
        frames.append(history.frames)
        controls.append(history.previous)
        if video is not None:
            video.append(reduce_gray(history.frames[:, -1], ref_size))
        logits, value = (
            model.decide(tokens) if tokens is not None else model(history.frames, history.previous)
        )
        action = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
        logp = logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
        if pixels_only:
            obs = pool.step_frames(action.cpu().tolist())
            done = ongoing
        else:
            obs, reward, done_arr, infos = pool.step(action.cpu().tolist())
            done = torch.as_tensor(done_arr, device=device)
            rewards.append(torch.as_tensor(reward, device=device))
            dones.append(done)
            outcomes.extend(info for info in infos if info is not None)
        history.advance(obs, action, done)
        next_frames.append(history.frames[:, -1])
        if tokens is not None:
            latest = model.encode(history.frames[:, -1:], history.previous[:, -1:])
            tokens = torch.cat((tokens[:, 1:].masked_fill(done[:, None, None], 0.0), latest), dim=1)
        actions.append(action)
        logps.append(logp)
        values.append(value)

    if video is not None:
        video.append(reduce_gray(history.frames[:, -1], ref_size))
    values_t = torch.stack(values)
    if pixels_only:
        dones_t = torch.zeros_like(values_t, dtype=torch.bool)
        dones_t[-1] = True
        bootstrap = torch.zeros_like(values_t[0])
        ext_rewards = torch.zeros_like(values_t)
    else:
        dones_t = torch.stack(dones)
        ext_rewards = torch.stack(rewards)
        _, bootstrap = (
            model.decide(tokens) if tokens is not None else model(history.frames, history.previous)
        )
    return RolloutData(
        frames=torch.cat(frames),
        previous=torch.cat(controls),
        actions=torch.cat(actions),
        logps=torch.cat(logps),
        values=values_t,
        dones=dones_t,
        bootstrap=bootstrap,
        extrinsic_rewards=ext_rewards,
        outcomes=outcomes,
        video=torch.stack(video) if video is not None else None,
        next_frames=torch.cat(next_frames),
        last_frames=history.frames,
        last_previous=history.previous,
    )


@torch.no_grad()
def build_gae_batch(rollout, rewards, batch_cfg, *, critic=None):
    """Compute normalized GAE advantages and returns from a RolloutData and rewards[T, B]."""
    core = (rollout.frames, rollout.previous, rollout.actions, rollout.logps)
    if critic is None:
        estimates, bootstrap = rollout.values, rollout.bootstrap
    else:
        horizon, envs = rewards.shape
        bootstrap = (
            critic(rollout.last_frames, rollout.last_previous)[1]
            if rollout.last_frames is not None
            else rollout.bootstrap
        )
        estimates = predict_batch(critic, core, batch_cfg)[1].view(horizon, envs)
    advantages, returns = compute_gae(
        rewards, estimates, rollout.dones, bootstrap, batch_cfg["gamma"], batch_cfg["gae_lambda"]
    )
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    return (*core, advantages.flatten(), returns.flatten())


def chunked_forward(model, frames, previous, indices, *, actions=None):
    """Overlapping windows share CNN work while retaining exact causal masking."""
    gathered_f = torch.cat((frames[indices[:, 0], :-1], frames[indices, -1]), dim=1)
    gathered_p = torch.cat((previous[indices[:, 0], :-1], previous[indices, -1]), dim=1)
    if actions is None:
        tokens = model.encode(gathered_f, gathered_p)
    else:
        tokens, maps = model.encode(
            gathered_f.flatten(0, 1)[:, None], gathered_p.reshape(-1, 1), return_map=True
        )
        tokens = tokens.reshape(*gathered_p.shape, -1)
    windows = tokens.unfold(1, model.context, 1).transpose(2, 3).flatten(0, 1)
    windows = windows.masked_fill((previous[indices.flatten()] == -2).unsqueeze(-1), 0.0)
    if actions is None:
        return model.decide(windows)
    hidden = model.policy_features(windows)
    logits, values = model.heads(hidden)
    spatial = maps.unflatten(0, gathered_p.shape)[:, model.context - 1 :].flatten(0, 1)
    current = reduce_gray(gathered_f[:, model.context - 1 :].flatten(0, 1), model.input_size)
    return logits, values, model.frame_head(hidden, spatial, current, actions)


def iter_minibatches(batch, config, *, shuffle=True):
    length, device = len(batch[0]), batch[0].device
    chunk = config.get("chunk_size", 1)
    if chunk < 1 or (chunk > 1 and (config["horizon"] % chunk or config["minibatch"] % chunk)):
        raise ValueError("A chunk must divide both horizon and minibatch")
    order = (
        torch.randperm(length // chunk, device=device)
        if shuffle
        else torch.arange(length // chunk, device=device)
    )
    if chunk > 1:
        segments = torch.arange(length, device=device).view(-1, config["envs"]).T.reshape(-1, chunk)
    for ids in order.split(config["minibatch"] // chunk):
        yield segments[ids].flatten() if chunk > 1 else ids


def forward_minibatch(model, batch, config, index, *, actions=None):
    chunk = config.get("chunk_size", 1)
    with torch.autocast(index.device.type, dtype=torch.bfloat16, enabled=index.is_cuda):
        if chunk > 1:
            return chunked_forward(
                model, batch[0], batch[1], index.view(-1, chunk), actions=actions
            )
        return model(batch[0][index], batch[1][index], actions=actions)


@torch.no_grad()
def predict_batch(model, batch, config):
    logits = batch[0].new_empty((len(batch[0]), model.actions), dtype=torch.float32)
    values = logits.new_empty(len(batch[0]))
    for index in iter_minibatches(batch, config, shuffle=False):
        logits[index], values[index] = forward_minibatch(model, batch, config, index)
    return logits, values


def ppo_update(model, optimizer, batch, config, *, aux_loss_fn=None, world_model_targets=None):
    wm_weight = float(config.get("world_model_weight", 0.0))
    use_wm = wm_weight > 0
    if use_wm:
        if model.frame_head is None or len(model.frame_head.offsets) != 1:
            raise ValueError("Online world_model_weight requires a single-offset Agent.frame_head")
        if world_model_targets is None:
            raise ValueError("world_model_weight requires next-frame rollout targets")
        next_frames, valid_next = world_model_targets
    stats = []
    extra_keys = []
    if use_wm:
        extra_keys.append("world_model_loss")
    if aux_loss_fn is not None:
        extra_keys.append("aux_loss")
    for _ in range(config["epochs"]):
        for index in iter_minibatches(batch, config):
            actions, old_logp, advantages, returns = (x[index] for x in batch[2:])
            if use_wm:
                logits, values, pred_delta = forward_minibatch(
                    model, batch, config, index, actions=actions
                )
            else:
                logits, values = forward_minibatch(model, batch, config, index)
            logp = logits.log_softmax(-1)
            entropy = -(logp.exp() * logp).sum(-1).mean()
            delta = logp.gather(1, actions[:, None]).squeeze(1) - old_logp
            ratio = delta.exp()
            clip = config["clip"]
            policy_loss = -torch.minimum(
                ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
            ).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss - config["entropy"] * entropy
            if config["value_weight"]:
                loss = loss + config["value_weight"] * value_loss
            kl = ((ratio - 1) - delta).mean().detach()
            if kl.item() > config["target_kl"] and stats:
                return _aggregate_stats(stats, extra_keys)
            extra = []
            if use_wm:
                current = reduce_gray(batch[0][index, -1], model.input_size)
                target_next = reduce_gray(next_frames[index], model.input_size)
                change = (target_next.float() - current.float())[:, None] / 255.0
                wm_loss = weighted_frame_loss(pred_delta, change, mask=valid_next[index])
                loss = loss + wm_weight * wm_loss
                extra.append(wm_loss)
            if aux_loss_fn is not None:
                aux_loss = aux_loss_fn(model)
                loss = loss + config.get("replay_weight", 1.0) * aux_loss
                extra.append(aux_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            stats.append(
                torch.stack((policy_loss, value_loss, entropy, kl, grad_norm, *extra)).detach()
            )
    return _aggregate_stats(stats, extra_keys)


def _aggregate_stats(stats, extra_keys=()):
    keys = ("policy_loss", "value_loss", "entropy", "kl", "gradient_norm", *extra_keys)
    return dict(
        updates_used=len(stats), **dict(zip(keys, torch.stack(stats).mean(0).tolist(), strict=True))
    )


class PPOAlgorithm:
    """Standard Clipped PPO adhering to the unified Algorithm protocol."""

    critic = None

    def __init__(self, model, config):
        from .ppg import build_optimizer

        self.config = config
        self.optimizer = build_optimizer(model, config)

    def update(self, model, batch, *, aux_loss_fn=None, world_model_targets=None):
        return ppo_update(
            model,
            self.optimizer,
            batch,
            self.config,
            aux_loss_fn=aux_loss_fn,
            world_model_targets=world_model_targets,
        )

    def finish(self, model):
        return None

    def state_dict(self):
        return dict(optimizer=self.optimizer.state_dict())

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
