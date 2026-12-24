"""Q-learning agents, as in Calvano et al. (2020).

An agent keeps a table Q. Q[state, choice] is its estimate of all future
profit, if last period's choices were `state` and it now picks `choice`.

The functions marked @njit are compiled to machine code by Numba. Both ways of
running agents, run_q_learners() here and play() in simulate.py, use the same
compiled functions for choosing and learning.
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit


@njit
def choose(q, state, period, beta, rng):
    """Pick a price: usually the best known one, sometimes a random one.

    The chance of a random pick is exp(-beta * period). It starts at 1, so
    agents try everything at first and settle down later.
    """
    if rng.random() < math.exp(-beta * period):
        return int(rng.random() * q.shape[1])
    return int(np.argmax(q[state]))  # on a tie, the cheapest price


@njit
def q_update(q, state, choice, profit, next_state, alpha, delta):
    """Move one entry of q a step towards what was just learned.

        target = profit + delta * (best Q value in the next state)
        new Q  = (1 - alpha) * old Q + alpha * target

    alpha: learning rate, how far to move towards the target
    delta: discount factor, how much next period counts compared with now
    """
    target = profit + delta * q[next_state].max()
    q[state, choice] = (1 - alpha) * q[state, choice] + alpha * target


@njit
def update_and_check(q, state, choice, profit, next_state, alpha, delta):
    """Do one q_update. Return True if the best choice in `state` changed.

    An update changes one entry of q, so no other state's best choice can
    change. Checking this one state is as good as checking the whole table.
    """
    before = np.argmax(q[state])
    q_update(q, state, choice, profit, next_state, alpha, delta)
    return np.argmax(q[state]) != before


def initial_q(profits, n_prices, delta):
    """Return starting Q tables, shape (n_firms, n_states, n_prices).

    Each entry is the value of always charging that price while the rivals
    pick at random: average profit / (1 - delta). It is the same in all states.
    """
    n_states, n_firms = profits.shape
    q = np.empty((n_firms, n_states, n_prices))
    for i in range(n_firms):
        by_choice = profits[:, i].reshape((n_prices,) * n_firms)
        rivals = tuple(j for j in range(n_firms) if j != i)
        q[i] = by_choice.mean(axis=rivals) / (1 - delta)
    return q


def check_settings(alpha, beta, delta):
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be above 0 and at most 1")
    if not (beta >= 0 and math.isfinite(beta)):
        raise ValueError("beta must be zero or a positive number")
    if not 0 <= delta < 1:
        raise ValueError("delta must be at least 0 and below 1")


def make_rngs(seed, n_firms):
    """Return one random generator per firm, and one for the starting state.

    Separate generators mean that swapping one agent for another doesn't
    change the random numbers the other agents get.
    """
    *firms, start = np.random.default_rng(seed).spawn(n_firms + 1)
    return tuple(firms), start


class QLearner:
    """One Q-learning agent, for use with play().

    q: this agent's own table, for example initial_q(...)[i]. It is copied.
    """

    def __init__(self, q, alpha=0.15, beta=4e-6, delta=0.95):
        check_settings(alpha, beta, delta)
        self.q = np.array(q, dtype=float)
        self.alpha, self.beta, self.delta = alpha, beta, delta
        self.period = 0

    def choose(self, state, rng):
        return choose(self.q, state, self.period, self.beta, rng)

    def learn(self, state, choice, profit, next_state):
        q_update(self.q, state, choice, profit, next_state, self.alpha, self.delta)
        self.period += 1


@njit
def _step(q, profits, state, period, alpha, beta, delta, rngs, choices):
    """Play one period: all firms choose, then all firms learn.

    Writes the firms' choices into `choices`. Returns the next state and
    whether any firm's best choice changed.
    """
    n_firms, _, n_prices = q.shape
    next_state = 0
    for i in range(n_firms):
        choices[i] = choose(q[i], state, period, beta, rngs[i])
        next_state = next_state * n_prices + choices[i]
    changed = False
    for i in range(n_firms):
        profit = profits[next_state, i]
        if update_and_check(q[i], state, choices[i], profit, next_state, alpha, delta):
            changed = True
    return next_state, changed


@njit
def _run(q, profits, state, periods, alpha, beta, delta, rngs):
    history = np.empty((periods, q.shape[0]), dtype=np.int16)
    for period in range(periods):
        state, _ = _step(q, profits, state, period, alpha, beta, delta, rngs, history[period])
    return history


@njit
def _run_until_stable(q, profits, state, stable_periods, max_periods, alpha, beta, delta, rngs):
    choices = np.empty(q.shape[0], dtype=np.int16)
    period = unchanged = 0
    while unchanged < stable_periods and period < max_periods:
        state, changed = _step(q, profits, state, period, alpha, beta, delta, rngs, choices)
        unchanged = 0 if changed else unchanged + 1
        period += 1
    return state, period, unchanged >= stable_periods


def _start(profits, n_prices, seed, alpha, beta, delta):
    """Check the inputs and return the Q tables, state and generators to start from."""
    check_settings(alpha, beta, delta)
    n_states, n_firms = profits.shape
    if n_states != n_prices**n_firms:
        raise ValueError("profits and n_prices don't belong together")
    # With NaN profits no best choice ever changes, which would look settled.
    if not np.all(np.isfinite(profits)):
        raise ValueError("profits must be ordinary numbers, not NaN or infinite")
    rngs, start = make_rngs(seed, n_firms)
    return initial_q(profits, n_prices, delta), int(start.integers(n_states)), rngs


def run_q_learners(profits, n_prices, periods, seed, alpha=0.15, beta=4e-6, delta=0.95):
    """Fast path: let Q-learners compete for a fixed number of periods.

    profits: from profit_table()
    Returns (history, q): every firm's choice in every period, shape
    (periods, n_firms), and the final Q tables. The default settings are the
    representative experiment of Calvano et al. (2020).
    """
    q, state, rngs = _start(profits, n_prices, seed, alpha, beta, delta)
    history = _run(q, profits, state, periods, alpha, beta, delta, rngs)
    return history, q


class Session(NamedTuple):
    """The end of a session. `converged` is False if it hit max_periods."""

    q: np.ndarray
    state: int
    periods: int
    converged: bool


def run_until_stable(
    profits,
    n_prices,
    seed,
    alpha=0.15,
    beta=4e-6,
    delta=0.95,
    stable_periods=100_000,
    max_periods=1_000_000_000,
):
    """Let Q-learners compete until they settle, and return a Session.

    They have settled once no firm's best choice, in any state, has changed
    for `stable_periods` periods in a row. This rule and the default limits
    are those of Calvano et al. (2020). Prices are not kept, because a session
    can last hundreds of millions of periods.
    """
    if not (stable_periods >= 1 and max_periods >= 1):
        raise ValueError("stable_periods and max_periods must be at least 1")
    q, state, rngs = _start(profits, n_prices, seed, alpha, beta, delta)
    state, periods, converged = _run_until_stable(
        q, profits, state, stable_periods, max_periods, alpha, beta, delta, rngs
    )
    return Session(q, state, periods, converged)


def limit_cycle(q, state):
    """Return the states that repeat forever once learning and exploring stop.

    Every firm then always makes its best choice, so each state leads to one
    fixed next state and play must end in a loop. A constant price is a loop
    of length 1. Averaging over the loop gives the long-run outcome.
    """
    n_prices = q.shape[2]
    best = q.argmax(axis=2)
    seen = {}  # state -> when it was first visited; dicts keep this order
    while state not in seen:
        seen[state] = len(seen)
        next_state = 0
        for choice in best[:, state]:
            next_state = next_state * n_prices + int(choice)
        state = next_state
    return np.array(list(seen)[seen[state] :])
