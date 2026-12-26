"""Tests that push trained agents off their usual path and watch what happens.

Learning and exploration are off, so a session is described by one array:

    best[firm, state]: the position on the price menu that `firm` picks after
    `state`, for example session.q.argmax(axis=2)

Every state then leads to one next state, and play always ends in a loop. The
"usual loop" is the one from loop_from(). All functions work for any number
of firms. `states` can be one state or an array of them.

The tests come from Calvano et al. (2020), sections III.D and IV.B, and from
Lopes de Moraes and De-Losso (2026). See the README for what each one measures.
"""

from typing import NamedTuple

import numpy as np

from collusion_lab.qlearning import check_settings, next_states


def _check(best, profits, n_prices, firm, delta):
    """Stop on input that would give a wrong answer or never finish."""
    check_settings(alpha=1, beta=0, delta=delta)
    if profits.shape != (n_prices ** len(best), len(best)) or best.shape != profits.T.shape:
        raise ValueError("best, profits and n_prices don't belong together")
    if best.min() < 0 or best.max() >= n_prices:
        raise ValueError("a strategy uses a price that is not on the menu")
    # The gains are shares of a profit, which mean nothing if it is negative.
    if not (np.all(np.isfinite(profits)) and np.all(profits >= 0)):
        raise ValueError("profits must be ordinary numbers of at least 0")
    if not 0 <= firm < len(best):
        raise ValueError("there is no such firm")


def switch(states, n_firms, n_prices, firm):
    """Return the states reached when only `firm` changes its choice.

    The last axis has one state per price. State numbers read the choices as
    digits (see grid.py). Raising firm 0's choice by 1 adds the most.
    """
    step = n_prices ** (n_firms - 1 - firm)
    states = np.asarray(states)[..., None]
    now = states // step % n_prices
    return states + (np.arange(n_prices) - now) * step


def static_best_reply(profits, n_prices, states, firm):
    """Return the choice that earns `firm` the most this period.

    The rivals keep the choices they have in `states`, and the future is
    ignored. On a tie, the cheapest price wins.
    """
    options = switch(states, profits.shape[1], n_prices, firm)
    return profits[options, firm].argmax(axis=-1)


def best_repliers(profits, n_prices):
    """Return the strategies of firms that only think one period ahead.

    Each picks the best reply to its rivals' last prices. They compete by
    design, so their reaction to a forced price is a baseline: a price cut in
    reply to a cut is not punishment if a best replier would cut as much.
    """
    states = np.arange(len(profits))
    firms = range(profits.shape[1])
    return np.array([static_best_reply(profits, n_prices, states, firm) for firm in firms])


def values(profits, follow, delta):
    """Return each firm's discounted profit from every state onwards.

    follow: the state after each state
    Entry [s, i] is profit next period + delta * the one after, and so on. One
    pass doubles the number of periods counted: the first 2 are known once the
    first 1 is, then 4, 8, 16, ... This repeats until later periods are worth
    nothing. `weight` is delta to the power of the periods counted so far.
    """
    total, weight = profits[follow], delta
    while weight > 1e-18:
        total = total + weight * total[follow]
        follow, weight = follow[follow], weight * weight
    return total


def on_a_loop(follow):
    """Return True for every state that lies on a loop.

    After at least as many periods as there are states, play from any state
    must be on a loop, and every state on a loop is reached from itself.
    """
    steps = 1
    while steps < len(follow):
        follow, steps = follow[follow], 2 * steps
    result = np.zeros(len(follow), dtype=bool)
    result[follow] = True
    return result


class Response(NamedTuple):
    """What happened after a forced price, one entry per starting state."""

    forced: np.ndarray  # the state right after the forced price
    push: np.ndarray  # forced price minus the price the firm would have charged
    rival_before: np.ndarray  # rivals' average price in the forced period
    rival_after: np.ndarray  # their average price one period later
    gain: np.ndarray  # change in the forced firm's discounted profit, as a share
    length: np.ndarray  # first period on a loop again; 1 is the forced period
    returned: np.ndarray  # True if that is the usual loop


def force_price(best, profits, prices, n_prices, cycle, firm, choices, delta=0.95):
    """Force `firm` to pick `choices` for one period, then let everyone be.

    cycle: the usual loop, from loop_from(). The test starts from each of its
        states, as in Calvano et al. (2020), footnote 29.
    choices: the forced choice for each state in `cycle`, or one for all
    prices: every firm's price in every state, shape (n_states, n_firms)

    The rivals can't react in the forced period: they only see it afterwards.
    """
    _check(best, profits, n_prices, firm, delta)
    n_firms = len(best)
    follow = next_states(best, n_prices)
    choices = np.broadcast_to(choices, len(cycle))
    if choices.min() < 0 or choices.max() >= n_prices:
        raise ValueError("a forced choice is not on the price menu")
    usual = follow[cycle]
    forced = switch(usual, n_firms, n_prices, firm)[np.arange(len(cycle)), choices]

    total = values(profits[:, [firm]], follow, delta)[:, 0]
    without = profits[usual, firm] + delta * total[usual]
    with_it = profits[forced, firm] + delta * total[forced]

    loop = on_a_loop(follow)
    length = np.ones(len(cycle), dtype=np.int64)
    state = forced
    while not loop[state].all():
        length += ~loop[state]
        state = np.where(loop[state], state, follow[state])

    rivals = [i for i in range(n_firms) if i != firm]
    return Response(
        forced=forced,
        push=prices[forced, firm] - prices[usual, firm],
        rival_before=prices[usual][:, rivals].mean(axis=1),
        rival_after=prices[follow[forced]][:, rivals].mean(axis=1),
        gain=with_it / without - 1,
        length=length,
        returned=np.isin(state, cycle),
    )


def one_change_gain(best, profits, n_prices, states, firm, delta=0.95):
    """Return how much `firm` could gain by changing one choice.

    It may pick any price now, but must return to its own strategy afterwards.
    The gain is a share of the profit it earns without the change. This is the
    best-reply check in the published code of Calvano et al. (2020). If it is 0
    for every firm on the usual loop, they call it equilibrium play on path.
    """
    _check(best, profits, n_prices, firm, delta)
    follow = next_states(best, n_prices)
    total = values(profits[:, [firm]], follow, delta)[:, 0]
    worth = profits[:, firm] + delta * total  # of moving to each state
    usual = follow[states]
    options = worth[switch(usual, len(best), n_prices, firm)]
    return options.max(axis=-1) / worth[usual] - 1


def full_plan_gain(best, profits, n_prices, states, firm, delta=0.95):
    """Return how much `firm` could gain by changing its whole strategy.

    The rivals keep theirs. Unlike one_change_gain(), the firm may change every
    later choice too, as in Lopes de Moraes and De-Losso (2026).

    This is policy iteration: work out what the current strategy is worth,
    switch to the best choice in every state, and repeat until nothing
    improves. The result is the best possible strategy.
    """
    _check(best, profits, n_prices, firm, delta)
    follow = next_states(best, n_prices)
    options = switch(follow, len(best), n_prices, firm)  # reachable from each state
    mine = profits[:, [firm]]
    start = total = values(mine, follow, delta)[:, 0]
    rows = np.arange(len(follow))
    while True:
        worth = mine[options, 0] + delta * total[options]
        choice = worth.argmax(axis=1)
        # Ignore differences that are only rounding, or this might never end.
        better = worth[rows, choice] > total + 1e-12 * total.max()
        if not better.any():
            return total[states] / start[states] - 1
        follow = np.where(better, options[rows, choice], follow)
        total = values(mine, follow, delta)[:, 0]
