"""Logit-demand Bertrand market with N firms.

Each firm i sets a price p_i. Buyers choose one of the N products or the
"outside option" (buy nothing). Under logit demand, firm i's market share is

    s_i = exp((a_i - p_i)/mu) / ( sum_j exp((a_j - p_j)/mu) + exp(a0/mu) )

where a_i is product quality, a0 is the outside option's quality, and mu
controls how much buyers prefer one product over another (small mu: products
are close substitutes; large mu: buyers care more about which brand they get).

Firm i's profit is (p_i - c_i) * s_i, where c_i is its marginal cost.

Two benchmark prices:
- Nash (competitive): each firm picks the price that maximizes its own profit,
  given the other firms' prices. No firm wants to change on its own.
- Monopoly (cartel): the firms act as one company and pick prices that
  maximize their combined profit.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, root


def demand(prices, a, a0, mu):
    """Return each firm's market share under logit demand.

    prices, a: numpy arrays, one entry per firm
    a0: quality of the outside option
    mu: how much buyers prefer one product over another
    """
    prices = np.asarray(prices, dtype=float)
    a = np.asarray(a, dtype=float)
    utilities = (a - prices) / mu
    outside = a0 / mu
    # Subtracting the largest utility before exp() avoids overflow when mu is
    # small. It doesn't change the answer, because the same factor cancels
    # out of the top and bottom of the fraction.
    shift = max(utilities.max(), outside)
    top = np.exp(utilities - shift)
    bottom = top.sum() + np.exp(outside - shift)
    return top / bottom


def profits(prices, costs, a, a0, mu):
    """Return each firm's profit: (price - cost) * market share."""
    prices = np.asarray(prices, dtype=float)
    costs = np.asarray(costs, dtype=float)
    return (prices - costs) * demand(prices, a, a0, mu)


@dataclass
class LogitMarket:
    """A market with fixed parameters, so they aren't passed around every time.

    a, costs: one entry per firm
    """

    a: np.ndarray
    costs: np.ndarray
    a0: float
    mu: float

    def __post_init__(self):
        self.a = np.asarray(self.a, dtype=float)
        self.costs = np.asarray(self.costs, dtype=float)
        if self.a.shape != self.costs.shape:
            raise ValueError("a and costs need one entry per firm")
        if self.mu <= 0:
            raise ValueError("mu must be positive")

    @classmethod
    def symmetric(cls, n_firms, a=2.0, cost=1.0, a0=0.0, mu=0.25):
        """N identical firms. Defaults are the Calvano et al. (2020) baseline."""
        return cls(np.full(n_firms, a), np.full(n_firms, cost), a0, mu)

    @property
    def n_firms(self):
        return len(self.a)

    def demand(self, prices):
        return demand(prices, self.a, self.a0, self.mu)

    def profits(self, prices):
        return profits(prices, self.costs, self.a, self.a0, self.mu)

    def nash_prices(self):
        """Competitive benchmark: the Bertrand-Nash equilibrium prices.

        Setting the derivative of firm i's own profit to zero gives
            p_i - c_i = mu / (1 - s_i)
        and the Nash prices are where that holds for every firm at once.
        """

        def foc_gap(p):
            return p - self.costs - self.mu / (1 - self.demand(p))

        guess = self.costs + self.mu
        result = root(foc_gap, guess)
        if not result.success:
            raise RuntimeError(f"Nash solver failed: {result.message}")
        return result.x

    def monopoly_prices(self):
        """Cartel benchmark: prices that maximize the firms' combined profit.

        For logit demand the joint-profit maximum gives every product the
        same markup m = p_i - c_i, solving
            m = mu / (1 - total share)
        so it reduces to a one-variable equation.
        """

        def gap(m):
            return m - self.mu / (1 - self.demand(self.costs + m).sum())

        # gap(0) < 0, and gap(m) > 0 once m is large, so a root lies between.
        upper = self.mu
        while gap(upper) <= 0:
            upper *= 2
        markup = brentq(gap, 0.0, upper, xtol=1e-14)
        return self.costs + markup
