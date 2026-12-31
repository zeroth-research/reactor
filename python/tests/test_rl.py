import math

import pytest
import torch
import torch.nn as nn

from reactor import Module as compose
from reactor.petri import Arc, Place, Transition
from reactor.rl import advantages, ppo, reinforce, returns_to_go, rollout


def gated_counter():
    go, out = Arc("enabling"), Arc("production")
    produce = Transition(rate=1.0, inputs=[go], outputs=[out])
    count = Place(inputs=[out])
    return compose(produce, count), go, count


def test_rollout_covers_the_horizon_one_entry_per_step():
    system, go, count = gated_counter()
    episode = rollout(
        system,
        lambda state: ({go.enabled: True}, torch.tensor(0.0)),
        horizon=5.0,
        reward=lambda state, inputs, dt: state[count.count] * dt,
        seed=1,
    )
    assert len(episode.states) == len(episode.actions) == len(episode.rewards) == len(episode.lengths) > 3
    assert math.isclose(sum(episode.lengths), 5.0)
    assert all(dt > 0 for dt in episode.lengths)
    assert all(count.count in state for state in episode.states)


def test_a_held_decision_joins_the_steps_it_lasts():
    system, go, count = gated_counter()
    asked = []

    def act(state):
        asked.append(state[count.count])
        return {go.enabled: True}, torch.tensor(0.0)

    reward = lambda state, inputs, dt: dt  # noqa: E731
    whole = rollout(system, act, horizon=5.0, reward=reward, seed=1, hold=lambda state: state[count.count] // 3)
    decisions = list(asked)
    assert [s[count.count] for s in whole.states] == decisions
    assert all(a // 3 != b // 3 for a, b in zip(decisions, decisions[1:]))
    assert math.isclose(sum(whole.lengths), 5.0) and math.isclose(sum(whole.rewards), 5.0)
    assert len(decisions) < len(rollout(system, act, horizon=5.0, reward=reward, seed=1).states)


def test_returns_to_go_undiscounted_and_discounted():
    assert returns_to_go([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) == [6.0, 5.0, 3.0]
    g = returns_to_go([1.0, 1.0], [2.0, 1.0], discount=math.log(2))
    assert g == pytest.approx([1.0 + 0.25 * 1.0, 1.0])


def test_advantages_are_the_discounted_temporal_differences():
    # one step, no critic: the advantage is the reward
    assert advantages([2.0], [1.0], [0.0]) == [2.0]
    # a perfect critic leaves no advantage
    assert advantages([1.0, 1.0], [1.0, 1.0], [2.0, 1.0], lam=1.0) == pytest.approx([0.0, 0.0])
    # discounting halves the value a unit of time away
    assert advantages([1.0, 1.0], [1.0, 1.0], [0.0, 0.0], discount=math.log(2), lam=1.0) == pytest.approx([1.5, 1.0])


def test_reinforce_learns_to_enable_and_is_reproducible():
    system, go, count = gated_counter()

    def train():
        torch.manual_seed(0)
        logits = nn.Linear(1, 2)
        one = torch.ones(1)

        def act(state):
            a = torch.distributions.Categorical(logits=logits(one)).sample()
            return {go.enabled: bool(a.item())}, a

        def logp(state, a):
            return torch.distributions.Categorical(logits=logits(one)).log_prob(a)

        history = reinforce(
            system,
            logits,
            act,
            logp,
            reward=lambda state, inputs, dt: state[count.count] * dt,
            horizon=5.0,
            iterations=12,
            batch=4,
            lr=0.1,
            after=lambda iteration: seen.append(iteration),
        )
        return history, torch.softmax(logits(one), 0)[1].item()

    seen = []
    history, p_enable = train()
    assert p_enable > 0.8 and seen == list(range(12))
    assert sum(history[-3:]) > sum(history[:3])
    assert train() == (history, p_enable)


def test_ppo_learns_to_enable_and_is_reproducible():
    system, go, count = gated_counter()

    def train():
        torch.manual_seed(0)
        logits, critic = nn.Linear(1, 2), nn.Linear(1, 1)
        one = torch.ones(1)

        def act(state):
            a = torch.distributions.Categorical(logits=logits(one)).sample()
            return {go.enabled: bool(a.item())}, a

        def logp(state, a):
            return torch.distributions.Categorical(logits=logits(one)).log_prob(a)

        def value(state):
            return critic(torch.tensor([state[count.count]], dtype=torch.float32)).reshape(())

        seen = []
        history = ppo(
            system,
            logits,
            critic,
            act,
            logp,
            value,
            reward=lambda state, inputs, dt: state[count.count] * dt,
            horizon=5.0,
            iterations=12,
            batch=4,
            lr=0.05,
            after=lambda iteration: seen.append(iteration),
        )
        return history, torch.softmax(logits(one), 0)[1].item(), seen

    history, p_enable, seen = train()
    assert p_enable > 0.8
    assert sum(history[-3:]) > sum(history[:3])
    assert seen == list(range(12))
    assert train() == (history, p_enable, seen)
