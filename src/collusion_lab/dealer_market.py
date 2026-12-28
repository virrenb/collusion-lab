"""A market where identical stock dealers compete by choosing a half-spread.

It has the same methods as LogitMarket, so the price menu, the profit gain and
the learning agents can use it. A half-spread takes the place of a price, and
all amounts are in cents per share. See spreads.py for what a half-spread is.

Two kinds of traders arrive, and both choose a dealer or stay away:
- ordinary traders like some dealers better than others, and differ in that
- informed traders know that the price will move by `move`. They shop around
  more, and mostly stay away when the half-spread is larger than the move.

    profit = (1 - informed) * ordinary share * half-spread
             + informed * informed share * (half-spread - move)

Undercutting a rival therefore also attracts the traders who cost money. That
keeps half-spreads up without any collusion, so always compare with this
market's own competitive half-spread and not with LogitMarket's.

This two-group model is our own design. It isn't taken from a paper.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from collusion_lab.market import demand


@dataclass(frozen=True)
class DealerMarket:
    """The defaults are one made-up stock, chosen so that the market behaves well.

    value: what trading is worth to an ordinary trader, compared with not trading
    mu: how much ordinary traders prefer one dealer over another
    informed: the share of arriving traders who are informed. Their share of the
        orders is another number, because some of each group stay away.
    move: how far the price moves against the dealer after an informed order
    informed_mu: like mu, for informed traders. If it is very small there is
        often no competitive outcome, and nash_prices() says so.
    """

    n_firms: int = 2
    value: float = 10.0
    mu: float = 2.0
    informed: float = 0.15
    move: float = 12.0
    informed_mu: float = 1.0

    def __post_init__(self):
        if self.n_firms < 2:
            raise ValueError("need at least two dealers")
        if not np.all(np.isfinite([self.value, self.mu, self.move, self.informed_mu])):
            raise ValueError("all settings must be finite")
        if not (self.mu > 0 and self.informed_mu > 0):
            raise ValueError("mu and informed_mu must be positive")
        if self.mu < 0.002 * self.informed_mu:
            raise ValueError("mu is too small next to informed_mu to search reliably")
        if not 0 <= self.informed < 1:
            raise ValueError("informed must be at least 0 and below 1")
        if self.move < 0:
            raise ValueError("move must be zero or positive")

    def profits(self, half_spreads):
        """Return each dealer's average profit per arriving trader.

        half_spreads: one per dealer on the last axis, as in LogitMarket.
        """
        half_spreads = np.asarray(half_spreads, dtype=float)
        same = np.ones(self.n_firms)
        ordinary = demand(half_spreads, self.value * same, 0.0, self.mu)
        informed = demand(half_spreads, self.move * same, 0.0, self.informed_mu)
        return (1 - self.informed) * ordinary * half_spreads + self.informed * informed * (
            half_spreads - self.move
        )

    def _highest(self):
        """Return a half-spread that is too high to be worth charging."""
        return max(self.value, self.move, 0) + 10 * max(self.mu, self.informed_mu)

    def _search(self, profit):
        """Return the half-spread with the highest profit.

        It is off by about 1e-7 times the larger of mu and informed_mu.

        Tries 1,001 values, then again between the neighbours of the best one.
        Trying them all first finds the highest peak if there are several.
        """
        low, high = 0.0, self._highest()
        for _ in range(4):
            tries = np.linspace(low, high, 1001)
            best = profit(tries).argmax()
            low, high = tries[max(best - 1, 0)], tries[min(best + 1, 1000)]
        return tries[best]

    def best_reply(self, others):
        """Return a dealer's best half-spread if all the others charge `others`."""

        def profit(own):
            table = np.full((len(own), self.n_firms), float(others))
            table[:, 0] = own
            return self.profits(table)[:, 0]

        return self._search(profit)

    def nash_prices(self):
        """Return the competitive half-spreads, where nobody gains by moving alone.

        At such a half-spread, a tiny step up or down doesn't change a dealer's
        own profit. This finds every point where that holds, then keeps those
        that beat all other half-spreads too, not just the closest ones. Only
        outcomes where all dealers charge the same are considered. If there is
        none, or more than one, there is no single benchmark: ValueError.
        """
        step = 1e-5

        def slope(common):
            """Return what a dealer gains by going from just below to just above."""
            table = np.repeat(np.atleast_1d(common)[:, None], self.n_firms, axis=1)
            above, below = table.copy(), table.copy()
            above[:, 0] += step
            below[:, 0] -= step
            return self.profits(above)[:, 0] - self.profits(below)[:, 0]

        points = np.linspace(0, self._highest(), 20_001)
        rising = slope(points) > 0
        found = []
        for i in np.flatnonzero(rising[:-1] != rising[1:]):
            ends = points[i], points[i + 1]
            flat = [end for end in ends if slope(end)[0] == 0]
            common = flat[0] if flat else brentq(lambda x: slope(x)[0], *ends, xtol=1e-9)
            if abs(self.best_reply(common) - common) < 1e-4:
                found.append(common)
        if len(found) != 1:
            raise ValueError(f"this market has {len(found)} competitive outcomes instead of 1")
        return np.full(self.n_firms, found[0])

    def monopoly_prices(self):
        """Return the most profitable half-spreads if all dealers charge the same.

        If informed_mu is very small, unequal half-spreads can earn slightly more
        (0.2% in the worst case we found). With many informed traders the result
        can be below the competitive level, because a wide spread pushes them
        to the rivals. Then the profit gain means nothing: ValueError.
        """
        common = self._search(
            lambda tries: self.profits(np.repeat(tries[:, None], self.n_firms, axis=1)).sum(axis=1)
        )
        if not common > self.nash_prices()[0] + 1e-4:
            raise ValueError("the cartel half-spread is not above the competitive one")
        return np.full(self.n_firms, common)
