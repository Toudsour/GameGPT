"""Causal attention, History buffers, GAE, PPO updates and cached inference."""

import numpy as np
import torch

from gamegpt.algorithms.ppo import (
    build_gae_batch,
    chunked_forward,
    collect_rollout,
    compute_gae,
    ppo_update,
)
from gamegpt.eval import GreedyPolicy, SampledPolicy
from gamegpt.models import Agent, CausalBlock, History


def test_future_actions_cannot_affect_the_past():
    block = CausalBlock(width=32, heads=2)
    x = torch.randn(2, 6, 32)
    future = x.clone()
    future[:, 3:] = torch.randn_like(x[:, 3:])
    torch.testing.assert_close(block(x)[:, :3], block(future)[:, :3])


def test_history_resets_one_episode_without_affecting_another():
    history = History(np.full((2, 7, 9), 8, np.uint8), 3, "cpu")
    previous_buffer = history.frames
    history.advance(np.ones((2, 7, 9), np.uint8), torch.tensor([1, 2]), torch.tensor([True, False]))
    assert history.previous.tolist() == [[-2, -2, -1], [-2, -1, 2]]
    assert history.frames[0, :2].count_nonzero() == 0
    assert history.frames[1, -2].eq(8).all()
    assert previous_buffer[:, -1].eq(8).all()


def test_gae_stops_at_each_boundary():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    ends = torch.tensor([[False, True], [True, False], [False, True]])
    values = torch.ones_like(rewards) * 0.5
    advantages, returns = compute_gae(rewards, values, ends, torch.tensor([4.0, 4.0]), 0.5, 1.0)
    torch.testing.assert_close(returns, torch.tensor([[2.0, 1.0], [2.0, 3.5], [5.0, 3.0]]))
    torch.testing.assert_close(advantages, returns - values)


def test_ppo_changes_policy_and_vision_on_synthetic_game():
    torch.manual_seed(42)
    agent = Agent((32, 40), 5, 4, 48, 1, 3)
    frames = torch.randint(0, 256, (8, 4, 32, 40), dtype=torch.uint8)
    actions = torch.arange(8) % 5
    controls = torch.randint(0, 5, (8, 4))
    with torch.no_grad():
        logits, value = agent(frames, controls)
        assert value.shape == (8,) and logits.shape == (8, 5)
        logp = logits.log_softmax(-1)[torch.arange(8), actions]
    batch = (frames, controls, actions, logp, torch.randn(8), torch.randn(8))
    old_vision = agent.vision[0].weight.detach().clone()
    old_actor = agent.policy.weight.detach().clone()
    stats = ppo_update(
        agent,
        torch.optim.Adam(agent.parameters()),
        batch,
        dict(
            epochs=1,
            minibatch=8,
            clip=0.2,
            entropy=0.01,
            value_weight=0.5,
            target_kl=0.1,
            grad_clip=0.5,
        ),
    )
    assert stats["updates_used"] == 1 and np.isfinite(list(stats.values())).all()
    assert not torch.equal(agent.vision[0].weight, old_vision)
    assert not torch.equal(agent.policy.weight, old_actor)


def test_ppo_auxiliary_loss_adds_replay_loss():
    model = Agent((16, 16), 3, 2, 32, 1, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    frames = torch.randint(0, 255, (8, 2, 16, 16), dtype=torch.uint8)
    prev = torch.zeros((8, 2), dtype=torch.long)
    target = torch.ones(8, dtype=torch.long)
    with torch.no_grad():
        logp = model(frames, prev)[0].log_softmax(-1)[:, 1]
    batch = frames, prev, target, logp, torch.ones(8), torch.ones(8)

    def aux(net):
        return torch.nn.functional.cross_entropy(net(frames, prev)[0], target)

    cfg = dict(
        minibatch=8,
        chunk_size=1,
        epochs=1,
        clip=0.15,
        entropy=0.01,
        value_weight=0.5,
        target_kl=0.05,
        grad_clip=0.5,
        replay_weight=0.1,
    )
    result = ppo_update(model, optimizer, batch, cfg, aux_loss_fn=aux)
    assert result["aux_loss"] > 0 and result["updates_used"] == 1


def test_agent_act_supports_deterministic_and_seeded_sampling():
    model = Agent((16, 16), 4, 2, 16, 1, 2).eval()
    frames = torch.randint(0, 256, (6, 2, 16, 16), dtype=torch.uint8)
    prev = torch.full((6, 2), -1, dtype=torch.long)
    with torch.no_grad():
        logits, expected_v = model(frames, prev)
        act_det, logp_det, val_det = model.act(frames, prev, deterministic=True)
        torch.testing.assert_close(val_det, expected_v)
        assert torch.equal(act_det, logits.argmax(-1))
        torch.testing.assert_close(
            logp_det, logits.log_softmax(-1).gather(1, act_det[:, None]).squeeze(1)
        )
        a1, _, _ = model.act(frames, prev, generator=torch.Generator().manual_seed(9))
        a2, _, _ = model.act(frames, prev, generator=torch.Generator().manual_seed(9))
        assert torch.equal(a1, a2)


def test_cached_rollout_and_chunk_gradients_match_even_across_resets():
    class AutoReset:
        def __init__(self):
            self.step_count = 0
            self.rng = np.random.default_rng(30)

        def step(self, acts):
            self.step_count += 1
            return (
                self.rng.integers(0, 256, (3, 16, 16), dtype=np.uint8),
                np.array(acts, dtype=np.float32),
                np.array(
                    [self.step_count % 2 == 0, self.step_count % 3 == 0, self.step_count % 7 == 0]
                ),
                [None] * 3,
            )

    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = Agent((16, 16), 5, 4, 32, 1, 2)
    cfg = dict(gamma=0.99, gae_lambda=0.9)

    def rollout(cached):
        torch.manual_seed(103)
        history = History(np.ones((3, 16, 16), np.uint8), 4, "cpu")
        data = collect_rollout(
            AutoReset(), model, "cpu", 16, history=history, cache_embeddings=cached
        )
        return build_gae_batch(data, data.extrinsic_rewards, cfg)

    full = rollout(False)
    cached = rollout(True)
    for expected, actual in zip(full, cached, strict=True):
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    frames, previous = full[:2]
    ids = torch.arange(48).reshape(-1, 3).T.reshape(-1, 8)[[3, 0, 5]]
    logits, value = model(frames[ids.flatten()], previous[ids.flatten()])
    (logits.sum() + value.sum()).backward()
    expected = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    a, b = chunked_forward(model, frames, previous, ids)
    torch.testing.assert_close(logits, a)
    torch.testing.assert_close(value, b)
    (a.sum() + b.sum()).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected[name], atol=4e-5, rtol=1e-4)


@torch.inference_mode()
def test_cached_evaluation_matches_training_window():
    torch.manual_seed(321)
    rng = np.random.default_rng(509)
    model = Agent((32, 40), 6, 4, 32, 1, 2).eval()
    frames = rng.integers(256, size=(15, 3, 32, 40), dtype=np.uint8)
    history = History(frames[0], model.context, "cpu")
    policy = GreedyPolicy(model, 3, "cpu")
    for step, current in enumerate(frames[:-1]):
        control = policy.act(current)
        logits, _ = model(history.frames, history.previous)
        torch.testing.assert_close(policy.tokens, model.encode(history.frames, history.previous))
        assert control == logits.argmax(-1).tolist()
        history.advance(frames[step + 1], torch.tensor(control), torch.zeros(3, dtype=torch.bool))


def test_sampled_evaluation_is_reproducible_and_uses_policy_logits():
    net = Agent((32, 40), 3, 4, 32, 1, 2).eval()
    logits = torch.zeros(256, 3)
    greedy = GreedyPolicy(net, 256, "cpu")
    assert torch.equal(greedy.choose(logits), torch.zeros((256, 1), dtype=torch.long))

    def draw(seed, values):
        policy = SampledPolicy(net, 256, "cpu", torch.Generator().manual_seed(seed))
        return policy.choose(values)

    sample = draw(123, logits)
    assert sample.shape == (256, 1)
    assert torch.equal(draw(123, logits), sample)
    assert not torch.equal(draw(124, logits), sample)
    assert sample.unique().tolist() == [0, 1, 2]
    logits[:, 2] = 100.0
    assert draw(123, logits).eq(2).all()
