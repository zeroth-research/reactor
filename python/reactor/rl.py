"""Train a policy on runs of a module, through `Simulation`.

A policy here is whatever drives the module's inputs step by step. For training it is
split in two: `torch` modules holding the parameters, and `act(state)`, a function that
chooses the inputs of the next step from the state the step starts in and returns them
with the action it sampled, and `logp(state, action)`, the log-probability of an action
under the current parameters. `reward(state, inputs, dt)` is what a step earns: it sees
the state the step started in, the inputs chosen for it and how long it lasted.

    history = reinforce(system, policy, act, logp, reward=reward, horizon=30.0, iterations=40)
    history = ppo(system, policy, critic, act, logp, value, reward=reward, horizon=30.0, iterations=40)

`reinforce` is the plain policy-gradient algorithm: a batch of episodes credits each
action with the discounted return-to-go from its step, the advantages are standardised
over the batch, and one Adam step is taken on `-sum(logp * advantage)`. `ppo` is proximal
policy optimisation with a critic: `value(state)` is the critic's estimate of the return
from the state; each action is credited with its generalised advantage, discounted in continuous
time, and the clipped surrogate plus the value loss are minimised over `epochs` passes on
each batch. Both return the mean episode return of every iteration. The seeds of the
episodes follow `seed`, so a run is reproducible.

`hold(state)`, if given, is what a decision is held on: while it is unchanged from one
step to the next, the inputs are kept and the step joins the previous entry of the
episode, its reward and length added. A policy that reads part of the state decides once
per value of that part, so that a sampled decision lasts long enough to show its effect;
resampled at every step, a decision lasts a step and the gradient sees its price alone.
"""

import math
from dataclasses import dataclass

import torch

from .simulate import Simulation


@dataclass
class Episode:
    """One run step by step: the state each step started in, the action `act` sampled,
    the reward of the step and its length."""

    states: list
    actions: list
    rewards: list
    lengths: list


def rollout(system, act, *, horizon, reward, seed, t=None, hold=None):
    """One run of `system` up to `horizon` under `act`, as an `Episode`; see the module
    docstring for `hold`. When an `init` of the system reads a driven input, `act` is
    asked at time zero on the state initialised so far, and that decision, with the state
    it saw, is the first entry of the episode."""
    first = []

    def at_init(time, state):
        inputs, action = act(state)
        first.append((state, inputs, action))
        return inputs

    sim = Simulation(system, t=t, seed=seed, policy=at_init)
    episode = Episode([], [], [], [])
    inputs = key = None
    while sim.now < horizon:
        state = sim.trace.states[-1]
        if hold is None or not episode.states or hold(state) != key:
            seen, inputs, action = first.pop() if first else (state, *act(state))
            key = hold(state) if hold is not None else None
            episode.states.append(seen)
            episode.actions.append(action)
            episode.rewards.append(0.0)
            episode.lengths.append(0.0)
        before = sim.now
        sim.step(inputs, until=horizon)
        episode.lengths[-1] += sim.now - before
        episode.rewards[-1] += reward(state, inputs, sim.now - before)
    return episode


def returns_to_go(rewards, lengths, discount=0.0):
    """`G_t = r_t + exp(-discount * dt_t) * G_{t+1}`: what the action at every step is
    credited with, the rewards from its step on, discounted at `discount` per unit of time."""
    G, returns = 0.0, []
    for r, dt in zip(reversed(rewards), reversed(lengths)):
        G = r + math.exp(-discount * dt) * G
        returns.append(G)
    return list(reversed(returns))


def advantages(rewards, lengths, values, discount=0.0, lam=0.95):
    """Generalised advantage estimates: `values` is the critic's estimate at the start of
    every step, and zero past the last; `A_t = δ_t + exp(-discount * dt_t) * lam * A_{t+1}`
    with `δ_t = r_t + exp(-discount * dt_t) * V_{t+1} - V_t`."""
    A, following, out = 0.0, 0.0, []
    for r, dt, v in zip(reversed(rewards), reversed(lengths), reversed(values)):
        g = math.exp(-discount * dt)
        A = r + g * following - v + g * lam * A
        out.append(A)
        following = v
    return list(reversed(out))


def _batch(system, act, reward, horizon, batch, seed, t, hold) -> list:
    """`batch` episodes, seeded `seed`, `seed + 1`, and so on."""
    return [rollout(system, act, horizon=horizon, reward=reward, seed=seed + b, t=t, hold=hold) for b in range(batch)]


def _standardised(values) -> torch.Tensor:
    """`values` at zero mean and unit spread; a single one has no spread and is zero."""
    x = torch.tensor(values)
    return (x - x.mean()) / (x.std() + 1e-6) if len(values) > 1 else torch.zeros_like(x)


def _logps(logp, states, actions) -> torch.Tensor:
    """The log-probability of every decision, one entry each."""
    out = [logp(s, a) for s, a in zip(states, actions)]
    for lp in out:
        if lp.numel() != 1:
            raise ValueError(f"logp gives one log-probability for a decision, got a tensor of shape {tuple(lp.shape)}")
    return torch.stack([lp.reshape(()) for lp in out])


def reinforce(
    system,
    policy,
    act,
    logp,
    *,
    reward,
    horizon,
    iterations,
    batch=8,
    discount=0.0,
    lr=0.02,
    seed=0,
    t=None,
    hold=None,
    after=None,
):
    """REINFORCE on `system`; see the module docstring. `policy` holds the parameters that
    `logp` reads. `after(iteration)`, if given, is called at the end of every iteration,
    to record the policy as it trains. Returns the mean episode return of each iteration."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for iteration in range(iterations):
        episodes = _batch(system, act, reward, horizon, batch, seed + iteration * batch, t, hold)
        states = [s for e in episodes for s in e.states]
        actions = [a for e in episodes for a in e.actions]
        credit = _standardised([g for e in episodes for g in returns_to_go(e.rewards, e.lengths, discount)])
        loss = -(_logps(logp, states, actions) * credit).sum() / batch
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(sum(sum(e.rewards) for e in episodes) / batch)
        if after is not None:
            after(iteration)
    return history


def ppo(
    system,
    policy,
    critic,
    act,
    logp,
    value,
    *,
    reward,
    horizon,
    iterations,
    batch=8,
    epochs=4,
    clip=0.2,
    discount=0.0,
    lam=0.95,
    lr=3e-4,
    seed=0,
    t=None,
    hold=None,
    after=None,
):
    """PPO on `system`; see the module docstring. `policy` and `critic` hold the parameters
    that `logp` and `value` read. `after(iteration)`, if given, is called at the end of
    every iteration, to record the policy as it trains. Returns the mean episode return
    of each iteration."""
    opt = torch.optim.Adam([*policy.parameters(), *critic.parameters()], lr=lr)
    history = []
    for iteration in range(iterations):
        episodes = _batch(system, act, reward, horizon, batch, seed + iteration * batch, t, hold)
        states = [s for e in episodes for s in e.states]
        actions = [a for e in episodes for a in e.actions]
        estimates = []
        for e in episodes:
            with torch.no_grad():
                values = [value(s).item() for s in e.states]
            A = advantages(e.rewards, e.lengths, values, discount, lam)
            estimates += [(a, a + v) for a, v in zip(A, values)]
        advantage = _standardised([a for a, _ in estimates])
        target = torch.tensor([g for _, g in estimates])
        with torch.no_grad():
            old = _logps(logp, states, actions)
        for _ in range(epochs):
            ratio = torch.exp(_logps(logp, states, actions) - old)
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
            predicted = torch.stack([value(s) for s in states]).reshape(-1)
            loss = -surrogate + ((predicted - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        history.append(sum(sum(e.rewards) for e in episodes) / batch)
        if after is not None:
            after(iteration)
    return history
