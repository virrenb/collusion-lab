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
from scipy.special import wrightomega


def demand(prices, a, a0, mu):
    """Return each firm's market share under logit demand.

    prices: one price per firm on the last axis. Extra axes in front are
        allowed, e.g. (periods, n_firms) for a whole price history.
    a: product quality, one entry per firm
    a0: quality of the outside option
    mu: how much buyers prefer one product over another

    a0 and mu are single numbers. To change them every period, give them shape
    (periods, 1), so each value lines up with one row of prices.
    """
    prices = np.asarray(prices, dtype=float)
    a = np.asarray(a, dtype=float)
    a0 = np.asarray(a0, dtype=float)
    mu = np.asarray(mu, dtype=float)
    # NumPy would silently match a plain list of values to firms, not periods.
    for value in (a0, mu):
        if value.ndim > 0 and value.shape[-1] != 1:
            raise ValueError("a0 and mu must be single numbers or have shape (periods, 1)")
    if not np.all(mu > 0):
        raise ValueError("mu must be positive")
    utilities = (a - prices) / mu
    outside = a0 / mu
    # Subtracting the largest utility before exp() avoids overflow when mu is
    # small. It doesn't change the answer, because the same factor cancels
    # out of the top and bottom of the fraction.
    shift = np.maximum(utilities.max(axis=-1, keepdims=True), outside)
    top = np.exp(utilities - shift)
    bottom = top.sum(axis=-1, keepdims=True) + np.exp(outside - shift)
    return top / bottom


def profits(prices, costs, a, a0, mu):
    """Return each firm's profit: (price - cost) * market share."""
    prices = np.asarray(prices, dtype=float)
    costs = np.asarray(costs, dtype=float)
    return (prices - costs) * demand(prices, a, a0, mu)


def _best_markup(own_values, other_utilities):
    """Return the profit-maximizing markup, in units of mu.

    own_values: (a - cost)/mu of the products that are priced together
    other_utilities: (a - price)/mu of everything else a buyer could choose,
        including the outside option

    The best markup solves markup = 1/(1 - share). Computing 1 - share loses
    all precision when the share is close to 1, so use w = share/(1 - share)
    instead. Then markup = 1 + w, and the equation becomes
        w + log(w) = log(sum(exp(own_values))) - log(sum(exp(other_utilities))) - 1
    SciPy's wrightomega(x) is exactly the w that solves w + log(w) = x.
    """
    # logaddexp.reduce is log(sum(exp(...))) without overflow.
    x = np.logaddexp.reduce(own_values) - np.logaddexp.reduce(other_utilities) - 1
    return 1 + wrightomega(x)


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
        # np.array copies, so later changes to the caller's arrays can't
        # change this market.
        self.a = np.array(self.a, dtype=float)
        self.costs = np.array(self.costs, dtype=float)
        if self.a.ndim != 1 or self.a.size == 0 or self.a.shape != self.costs.shape:
            raise ValueError("a and costs need one entry per firm")
        if np.ndim(self.a0) != 0 or np.ndim(self.mu) != 0:
            raise ValueError("a0 and mu must be single numbers")
        if not np.all(np.isfinite([*self.a, *self.costs, self.a0, self.mu])):
            raise ValueError("a, costs, a0 and mu must be finite")
        if self.mu <= 0:
            raise ValueError("mu must be positive")

    @classmethod
    def symmetric(cls, n_firms, a=2.0, cost=1.0, a0=0.0, mu=0.25):
        """N identical firms. Defaults are the Calvano et al. (2020) baseline."""
        return cls(np.full(n_firms, a), np.full(n_firms, cost), a0, mu)

    @property
    def n_firms(self):
        return len(self.a)

    def _check_prices(self, prices):
        # Without this, NumPy would silently stretch one price to all firms.
        shape = np.shape(prices)
        if not shape or shape[-1] != self.n_firms:
            raise ValueError("prices needs one price per firm on its last axis")

    def demand(self, prices):
        self._check_prices(prices)
        return demand(prices, self.a, self.a0, self.mu)

    def profits(self, prices):
        self._check_prices(prices)
        return profits(prices, self.costs, self.a, self.a0, self.mu)

    def nash_prices(self):
        """Competitive benchmark: the Bertrand-Nash equilibrium prices.

        Setting the derivative of firm i's own profit to zero gives
            p_i - c_i = mu / (1 - s_i)
        and the Nash prices are where that holds for every firm at once.
        To find them, let firms take turns playing their best reply to the
        others' current prices, until nobody's price moves.
        """
        values = (self.a - self.costs) / self.mu
        outside = self.a0 / self.mu
        markups = np.ones(self.n_firms)  # in units of mu; 1 is the lowest possible
        for _ in range(1000):
            previous = markups.copy()
            for i in range(self.n_firms):
                rivals = np.delete(values - markups, i)
                markups[i] = _best_markup(values[[i]], np.append(rivals, outside))
            if np.all(np.abs(markups - previous) <= 1e-12 * markups):
                return self.costs + self.mu * markups
        raise RuntimeError("Nash solver did not converge")

    def monopoly_prices(self):
        """Cartel benchmark: prices that maximize the firms' combined profit.

        For logit demand the joint-profit maximum gives every product the
        same markup m = p_i - c_i, solving
            m = mu / (1 - total share)
        This is the best markup of one firm that owns every product and only
        competes with the outside option.
        """
        values = (self.a - self.costs) / self.mu
        markup = _best_markup(values, np.array([self.a0 / self.mu]))
        return self.costs + self.mu * markup
