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


def _check_one_per_firm(values, n_firms, name):
    # Without this, NumPy would silently stretch one value to all firms.
    shape = np.shape(values)
    if not shape or shape[-1] != n_firms:
        raise ValueError(f"need one {name} per firm on the last axis")


def demand(prices, a, a0, mu):
    """Return each firm's market share under logit demand.

    prices: one price per firm on the last axis. Extra axes in front are
        allowed, e.g. (periods, n_firms) for a whole price history.
    a: product quality, one entry per firm
    a0: quality of the outside option, a single number
    mu: how much buyers prefer one product over another, a single number
    """
    prices = np.asarray(prices, dtype=float)
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        raise ValueError("a needs one entry per firm")
    _check_one_per_firm(prices, a.shape[-1], "price")
    if np.ndim(a0) != 0 or np.ndim(mu) != 0:
        raise ValueError("a0 and mu must be single numbers")
    if not mu > 0:  # written this way so that NaN is rejected too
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
    shares = demand(prices, a, a0, mu)  # this also checks the prices
    _check_one_per_firm(costs, shares.shape[-1], "cost")
    return (prices - costs) * shares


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


@dataclass(frozen=True, eq=False)
class LogitMarket:
    """A market with fixed parameters, so they aren't passed around every time.

    a, costs: one entry per firm

    Parameters can't be changed later, because that would skip the checks
    below. Create a new market instead.
    """

    a: np.ndarray
    costs: np.ndarray
    a0: float
    mu: float

    def __post_init__(self):
        for name in ("a", "costs"):
            # np.array copies, so later changes to the caller's array can't
            # change this market.
            values = np.array(getattr(self, name), dtype=float)
            values.flags.writeable = False
            # A frozen dataclass blocks self.a = ..., even in here.
            object.__setattr__(self, name, values)
        if self.a.ndim != 1 or self.a.size == 0 or self.a.shape != self.costs.shape:
            raise ValueError("a and costs need one entry per firm")
        if np.ndim(self.a0) != 0 or np.ndim(self.mu) != 0:
            raise ValueError("a0 and mu must be single numbers")
        if not np.all(np.isfinite([*self.a, *self.costs, self.a0, self.mu])):
            raise ValueError("a, costs, a0 and mu must be finite")
        if self.mu <= 0:
            raise ValueError("mu must be positive")
        # float() also copies: a0 or mu could be a NumPy array holding one number.
        object.__setattr__(self, "a0", float(self.a0))
        object.__setattr__(self, "mu", float(self.mu))

    def __reduce__(self):
        # Copying and pickling call this. NumPy forgets that an array is
        # read-only when it is copied, so build the copy as a new market.
        return type(self), (self.a, self.costs, self.a0, self.mu)

    @classmethod
    def symmetric(cls, n_firms, a=2.0, cost=1.0, a0=0.0, mu=0.25):
        """N identical firms. Defaults are the Calvano et al. (2020) baseline."""
        return cls(np.full(n_firms, a), np.full(n_firms, cost), a0, mu)

    @property
    def n_firms(self):
        return len(self.a)

    def __eq__(self, other):
        # The version a dataclass writes for you can't compare arrays.
        if not isinstance(other, LogitMarket):
            return NotImplemented
        return (
            np.array_equal(self.a, other.a)
            and np.array_equal(self.costs, other.costs)
            and self.a0 == other.a0
            and self.mu == other.mu
        )

    def demand(self, prices):
        return demand(prices, self.a, self.a0, self.mu)

    def profits(self, prices):
        return profits(prices, self.costs, self.a, self.a0, self.mu)

    def consumer_surplus(self, prices):
        """Return the average benefit per buyer, in the same units as prices.

            surplus = mu * log(sum_j exp((a_j - p_j)/mu) + exp(a0/mu))

        Only differences mean something: the surplus at Nash prices minus the
        surplus at the actual prices is what higher prices cost each buyer.
        """
        prices = np.asarray(prices, dtype=float)
        _check_one_per_firm(prices, self.n_firms, "price")
        products = np.logaddexp.reduce((self.a - prices) / self.mu, axis=-1)
        return self.mu * np.logaddexp(products, self.a0 / self.mu)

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
