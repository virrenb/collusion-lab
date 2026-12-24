"""Slow path: run any mix of agents, written in plain Python.

An agent is any object with these two methods:

    choose(state, rng)
        Return a position on the price menu, from 0 to n_prices - 1. `state`
        stands for all firms' choices last period (see grid.py). Take random
        numbers only from `rng`, so that a seed always gives the same result.

    learn(state, choice, profit, next_state)
        Called after every period. Agents that don't learn can do nothing.

An agent trained as firm 1 must stay firm 1. A state lists the choices in firm
order, so in another position it would mistake its rival's price for its own.
"""

from operator import index

import numpy as np

from collusion_lab.qlearning import QLearner, make_rngs


class FixedStrategy:
    """A trained agent with learning and exploration switched off.

    q: the agent's finished table, for example session.q[i]. Use this to replay
    a trained agent. A new QLearner would start exploring from scratch.
    """

    def __init__(self, q):
        self.q = np.array(q, dtype=float)
        self.best = self.q.argmax(axis=1)

    def choose(self, state, rng):
        return self.best[state]

    def learn(self, state, choice, profit, next_state):
        pass


class ForcedOnce:
    """Runs another agent, but replaces its choice in one period.

    period: counted from 0, the first period this agent plays
    """

    def __init__(self, agent, period, choice):
        self.agent, self.forced_period, self.forced_choice = agent, period, choice
        self.period = 0

    def choose(self, state, rng):
        choice = self.agent.choose(state, rng)  # always ask, so its random numbers stay in step
        if self.period == self.forced_period:
            choice = self.forced_choice
        self.period += 1
        return choice

    def learn(self, state, choice, profit, next_state):
        self.agent.learn(state, choice, profit, next_state)


class NoMemory:
    """Runs another agent without showing it last period's prices.

    The agent always sees state 0, so a QLearner needs a table with one row,
    for example initial_q(...)[i][:1].
    """

    def __init__(self, agent):
        self.agent = agent

    def choose(self, state, rng):
        return self.agent.choose(0, rng)

    def learn(self, state, choice, profit, next_state):
        self.agent.learn(0, choice, profit, 0)


def _check_table(agent, n_states, n_prices):
    """Reject an agent whose table belongs to a different game.

    Compiled code doesn't check table sizes: it would use stray memory and can
    crash Python. A wrapper hides the table, so look inside it.
    """
    while isinstance(agent, (ForcedOnce, NoMemory)):
        if isinstance(agent, NoMemory):
            n_states = 1
        agent = agent.agent
    if isinstance(agent, (QLearner, FixedStrategy)) and agent.q.shape != (n_states, n_prices):
        raise ValueError(
            f"an agent has a Q table for a different game: its shape is {agent.q.shape},"
            f" not {(n_states, n_prices)}"
        )


def play(agents, profits, n_prices, periods, seed, state=None):
    """Return every firm's choice in every period, shape (periods, n_firms).

    agents: one per firm, in the same order as the columns of `profits`
    profits: from profit_table()
    state: where to start, for example session.state. Random if left out.
    """
    n_states, n_firms = profits.shape
    if len(agents) != n_firms:
        raise ValueError("need one agent per firm")
    if n_states != n_prices**n_firms:
        raise ValueError("profits and n_prices don't belong together")
    for agent in agents:
        _check_table(agent, n_states, n_prices)
    rngs, start = make_rngs(seed, n_firms)
    state = int(start.integers(n_states)) if state is None else index(state)
    if not 0 <= state < n_states:
        raise ValueError("state doesn't exist in this game")
    history = np.empty((periods, n_firms), dtype=np.int16)
    for period in range(periods):
        next_state = 0
        for i, agent in enumerate(agents):
            choice = index(agent.choose(state, rngs[i]))  # a fraction raises TypeError
            # A choice off the menu would silently turn into a wrong state.
            if not 0 <= choice < n_prices:
                raise ValueError(f"agent {i} chose {choice}, which is not on the menu")
            history[period, i] = choice
            next_state = next_state * n_prices + choice
        for i, agent in enumerate(agents):
            agent.learn(state, int(history[period, i]), profits[next_state, i], next_state)
        state = next_state
    return history
