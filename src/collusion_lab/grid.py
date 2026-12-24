"""The prices firms can choose from, and what every combination of them earns.

Agents never handle prices directly. They pick a position on their price menu:
0 is the cheapest price, n_prices - 1 the most expensive.

A "state" is one number that stands for the choices of all firms in a period.
It reads the choices as digits: with 15 prices, choices (3, 7) are state
3 * 15 + 7 = 52.
"""

import numpy as np


def price_grid(market, n_prices=15, margin=0.1):
    """Return each firm's price menu, shape (n_firms, n_prices).

    Each row is evenly spaced, from a little below that firm's Nash price to a
    little above its cartel price. "A little" is margin * (cartel - Nash).
    The defaults are the Calvano et al. (2020) baseline.
    """
    if market.n_firms < 2:
        raise ValueError("a price grid needs at least 2 firms")
    if n_prices < 2:
        raise ValueError("n_prices must be at least 2")
    if not 0 <= margin < np.inf:  # written this way so that NaN is rejected too
        raise ValueError("margin must be zero or a positive number")
    nash, cartel = market.nash_prices(), market.monopoly_prices()
    extra = margin * (cartel - nash)
    return np.linspace(nash - extra, cartel + extra, n_prices, axis=1)


def all_choices(n_firms, n_prices):
    """Return the choices behind every state, shape (n_states, n_firms)."""
    return np.indices((n_prices,) * n_firms).reshape(n_firms, -1).T


def profit_table(market, grid):
    """Return every firm's profit in every state, shape (n_states, n_firms).

    The same price combinations come up millions of times in a simulation, so
    it is much faster to calculate each one once and look it up afterwards.
    """
    n_firms, n_prices = grid.shape
    choices = all_choices(n_firms, n_prices)
    return market.profits(grid[np.arange(n_firms), choices])


def grid_equilibria(profits, n_prices):
    """Return the states that are competitive on the grid itself.

    In these states no firm can earn more this period by changing only its own
    price (a Nash equilibrium of the one-period game, without random choices).
    There can be several, because the exact Nash price is usually not on the
    grid. If mu is very small, rounding can decide between almost equal profits.

    profits: from profit_table()
    """
    n_states, n_firms = profits.shape
    if n_states != n_prices**n_firms:
        raise ValueError("profits and n_prices don't belong together")
    stable = np.full(n_states, True)
    for i in range(n_firms):
        by_choice = profits[:, i].reshape((n_prices,) * n_firms)
        best = by_choice.max(axis=i, keepdims=True)  # firm i's best, rivals unchanged
        stable &= (by_choice == best).reshape(-1)
    return np.flatnonzero(stable)
