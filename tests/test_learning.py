import numpy as np
import torch

from gamegpt.model import Agent, Block, History
from gamegpt.training.ppo import gae, update


def test_future_actions_cannot_affect_the_past():
    block = Block(width=32, heads=2)
    x = torch.randn(2, 6, 32)
    future = x.clone()
    future[:, 3:] = torch.randn_like(x[:, 3:])
    torch.testing.assert_close(block(x)[:, :3], block(future)[:, :3])


def test_history_resets_one_episode_without_affecting_another():
    h = History(np.full((2, 7, 9), 8, np.uint8), 3, "cpu")
    previous_buffer = h.frames
    h.advance(np.ones((2, 7, 9), np.uint8), torch.tensor([1, 2]), torch.tensor([True, False]))
    assert h.previous.tolist() == [[-2, -2, -1], [-2, -1, 2]]
    assert h.frames[0, :2].count_nonzero() == 0
    assert h.frames[1, -2].eq(8).all()
    assert previous_buffer[:, -1].eq(8).all()


def test_gae_stops_at_each_boundary():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    ends = torch.tensor([[False, True], [True, False], [False, True]])
    values = torch.ones_like(rewards) * 0.5
    a, ret = gae(rewards, values, ends, torch.tensor([4.0, 4.0]), 0.5, 1.0)
    torch.testing.assert_close(ret, torch.tensor([[2.0, 1.0], [2.0, 3.5], [5.0, 3.0]]))
    torch.testing.assert_close(a, ret - values)


def test_ppo_changes_policy_and_vision_on_synthetic_game():
    torch.manual_seed(42)
    agent = Agent((32, 40), 5, 4, 48, 1, 3)
    frames = torch.randint(0, 256, (8, 4, 32, 40), dtype=torch.uint8)
    actions = torch.arange(8) % 5
    controls = torch.randint(0, 5, (8, 4))
    with torch.no_grad():
        logits, v = agent(frames, controls)
        assert v.shape == (8,) and logits.shape == (8, 5)
        logp = logits.log_softmax(-1)[torch.arange(8), actions]
    batch = (frames, controls, actions, logp, torch.randn(8), torch.randn(8))
    old_vision = agent.vision[0].weight.detach().clone()
    old_actor = agent.policy.weight.detach().clone()
    stats = update(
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


@torch.inference_mode()
def test_cached_evaluation_matches_training_window():
    from gamegpt.evaluate import GreedyPolicy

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
    from gamegpt.evaluate import GreedyPolicy, SampledPolicy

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
