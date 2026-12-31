import math

import pytest
import torch
import torch.nn as nn

from reactor import Module as compose
from reactor import Var
from reactor.bool import Bool
from reactor.petri import TIME, Arc, Place, Transition
from reactor.rl import advantages, ppo, reinforce, returns_to_go, rollout
from reactor.sugar import Module, X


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


def test_a_decision_at_time_zero_is_recorded_with_the_state_it_saw():
    class Echo(Module):
        def init(self, go):
            return X(go)

        def next(self, seen, go):
            return X(go)

    system, go, count = gated_counter()
    echoed = Var(Bool([1, 1]))
    system = compose(system, Echo(ctrl=(echoed,), extl=(go.enabled,)))
    asked = []

    def act(state):
        asked.append(state)
        return {go.enabled: True}, torch.tensor(len(asked))

    episode = rollout(system, act, horizon=3.0, reward=lambda state, inputs, dt: dt, seed=1)
    # the init of Echo waits for the input, so the first decision sees the state without it
    assert echoed not in asked[0] and count.count in asked[0]
    assert episode.states == asked and [a.item() for a in episode.actions] == list(range(1, len(asked) + 1))
    assert math.isclose(sum(episode.rewards), 3.0)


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


def test_a_batch_of_one_decision_trains_nothing_rather_than_breaking_the_parameters():
    system, go, count = gated_counter()
    logits, one = nn.Linear(1, 2), torch.ones(1)
    before = [p.clone() for p in logits.parameters()]

    def act(state):
        a = torch.distributions.Categorical(logits=logits(one)).sample()
        return {go.enabled: bool(a.item())}, a

    def logp(state, a):
        return torch.distributions.Categorical(logits=logits(one)).log_prob(a)

    reward = lambda state, inputs, dt: dt  # noqa: E731
    # held on a constant, an episode is one decision, and a batch of one episode has no spread
    history = reinforce(system, logits, act, logp, reward=reward, horizon=2.0, iterations=3, batch=1, hold=lambda s: 0)
    assert history == pytest.approx([2.0] * 3)
    assert all(torch.equal(p, b) for p, b in zip(logits.parameters(), before))


def test_logp_gives_one_number_for_a_decision():
    system, go, count = gated_counter()
    one = torch.ones(1)
    reward = lambda state, inputs, dt: state[count.count] * dt  # noqa: E731

    def trained(shape):
        torch.manual_seed(0)
        logits = nn.Linear(1, 2)

        def act(state):
            a = torch.distributions.Categorical(logits=logits(one)).sample()
            return {go.enabled: bool(a.item())}, a

        def logp(state, a):
            every = torch.log_softmax(logits(one), 0)
            return every if shape is None else every[a].reshape(shape)

        reinforce(system, logits, act, logp, reward=reward, horizon=5.0, iterations=2, batch=4, lr=0.1)
        return [p.tolist() for p in logits.parameters()]

    with pytest.raises(ValueError, match="one log-probability for a decision"):
        trained(None)
    # a log-probability in a tensor of one entry is that number, not a column to broadcast
    assert trained((1,)) == trained(())


def test_the_trainers_pass_the_time_reference_the_hold_and_the_discount_to_the_episodes():
    system, go, count = gated_counter()
    one = torch.ones(1)
    reward = lambda state, inputs, dt: state[count.count] * dt  # noqa: E731

    def trained(trainer, **options):
        torch.manual_seed(0)
        logits, critic = nn.Linear(1, 2), nn.Linear(1, 1)
        asked = []

        def act(state):
            asked.append(state[count.count])
            a = torch.distributions.Categorical(logits=logits(one)).sample()
            return {go.enabled: bool(a.item())}, a

        def logp(state, a):
            return torch.distributions.Categorical(logits=logits(one)).log_prob(a)

        def value(state):
            return critic(torch.tensor([state[count.count]], dtype=torch.float32)).reshape(())

        models = (logits, act, logp) if trainer is reinforce else (logits, critic, act, logp, value)
        history = trainer(system, *models, reward=reward, horizon=5.0, iterations=3, batch=4, lr=0.1, **options)
        return history, [p.tolist() for p in logits.parameters()], asked

    for trainer in (reinforce, ppo):
        plain = trained(trainer)
        assert trained(trainer, t=TIME) == plain
        discounted = trained(trainer, discount=2.0)
        assert discounted[0][0] == plain[0][0] and discounted[1] != plain[1]
        held = trained(trainer, hold=lambda state: state[count.count] // 3)
        assert all(a // 3 != b // 3 for a, b in zip(held[2], held[2][1:]) if b != 0)
        assert len(held[2]) < len(plain[2])
