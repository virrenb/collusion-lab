"""Train agents that choose half-spreads, in markets that differ in one thing.

That thing is the loss level: the share of the competitive half-spread that
dealers lose to informed traders on an average order. The other settings stay
fixed. The unit of money doesn't matter: multiplying all amounts by 10 leaves the
game the same.

These markets are made up. They don't stand for named stocks, because real
reports are too noisy to give the loss level of one stock.

The learning is the same as in sessions.py. This is a separate file because any
change to the training part of sessions.py would mark every agent trained so far
as out of date.
"""

import hashlib
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

from collusion_lab import dealer_market, grid, market, qlearning, spreads

MOST_INFORMED = 0.9  # the search for a loss level goes no higher


class DealerSetting(NamedTuple):
    """One dealer market to train in. See DealerMarket for what the numbers mean."""

    n_firms: int
    value: float = 10.0
    mu: float = 2.0
    informed: float = 0.0
    move: float = 12.0
    informed_mu: float = 1.0
    stream: int = 0  # another number gives other random numbers

    def tables(self):
        return dealer_tables(self)

    def train(self, number):
        return train_dealers(self, number)


@cache  # once per worker process
def dealer_tables(setting):
    """Return the market, its profits and half-spreads in every state, and the menu size."""
    dealers = dealer_market.DealerMarket(*setting[:-1])
    menu = grid.price_grid(dealers)
    n_firms, n_prices = menu.shape
    half_spreads = menu[np.arange(n_firms), grid.all_choices(n_firms, n_prices)]
    return dealers, grid.profit_table(dealers, menu), half_spreads, n_prices


def train_dealers(setting, number):
    """Train one session. The same steps as train_one() in sessions.py."""
    _, profits, _, n_prices = dealer_tables(setting)
    session = qlearning.run_until_stable(profits, n_prices, [setting.n_firms, number, setting.stream])
    return session.q.argmax(axis=2).astype(np.uint8), session.state, session.periods, session.converged


def informed_order_share(dealers, half_spread):
    """Return the share of orders that are informed if all dealers charge `half_spread`.

    This is not `informed`, the share of traders who arrive, because some traders
    of both kinds stay away.
    """
    same = np.ones(dealers.n_firms)
    ordinary = market.demand(half_spread * same, dealers.value * same, 0.0, dealers.mu).sum()
    informed = market.demand(half_spread * same, dealers.move * same, 0.0, dealers.informed_mu).sum()
    orders = (1 - dealers.informed) * ordinary + dealers.informed * informed
    return dealers.informed * informed / orders


def loss_share(dealers):
    """Return the share of the competitive half-spread lost to informed traders."""
    half_spread = dealers.nash_prices()[0]
    share = informed_order_share(dealers, half_spread)
    return 1 - spreads.profit_per_order(half_spread, share, dealers.move) / half_spread


def setting_for_loss(n_firms, loss, stream=0):
    """Return the market with this loss level. Only `informed` differs between levels.

    `informed` is rounded to 4 decimals, so the loss is off by up to about 0.0002.
    """
    if not 0 <= loss < 1:
        raise ValueError("loss must be at least 0 and below 1")
    if loss == 0:
        return DealerSetting(n_firms, stream=stream)

    def too_much(informed):
        return loss_share(dealer_market.DealerMarket(n_firms, informed=informed)) - loss

    if too_much(MOST_INFORMED) < 0:
        raise ValueError(f"dealers never lose {loss:.0%} of the half-spread in this market")
    informed = round(brentq(too_much, 0, MOST_INFORMED, xtol=1e-6), 4)
    return DealerSetting(n_firms, informed=informed, stream=stream)


def code_version():
    """Return a short code that changes whenever this training code changes."""
    parts = [Path(part.__file__).read_text() for part in (market, dealer_market, grid, qlearning)]
    parts.append(Path(__file__).read_text())
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:10]
