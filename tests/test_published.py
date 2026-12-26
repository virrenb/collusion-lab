"""Check the toolkit against numbers printed in published research.

Every expected value is copied from the paper named above it, with the same
number of decimals. If one of these tests fails, the code is wrong: don't
change a number to make it pass.

All markets here have two identical firms with a=2, cost=1 and a0=0.
"""

import numpy as np
import pytest

from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain


def rounding(decimals):
    """Largest difference that rounding a printed number can cause."""
    return 0.5 * 10**-decimals + 1e-12


def every_price_pair(grid):
    """Return all combinations of two firms' prices, one pair per row."""
    return np.array([[p, q] for p in grid for q in grid])


# den Boer, Meylahn & Schinkel (2022), Tinbergen Institute Discussion Paper
# 2022-067, section 3. "C" charges the cartel price, "D" the Nash price.
def test_den_boer_cooperate_or_defect_payoffs():
    market = LogitMarket.symmetric(2)
    nash, cartel = market.nash_prices()[0], market.monopoly_prices()[0]
    assert market.profits([cartel, cartel])[0] == pytest.approx(0.3375, abs=rounding(4))
    assert market.profits([cartel, nash]) == pytest.approx([0.1180, 0.3679], abs=rounding(4))
    assert market.profits([nash, nash])[0] == pytest.approx(0.2229, abs=rounding(4))


# Same paper, appendix B, table 6: both firms pick prices at random.
# On the grid used by Calvano et al. this already gives a gain of about 0.5.
@pytest.mark.parametrize("name, mean_price, mean_profit, mean_gain", [
    ("around both benchmarks", 1.69895, 0.279906, 0.497357),
    ("centered on Nash", 1.47293, 0.164479, -0.510177),
    ("from cost upwards", 1.47293, 0.172288, -0.442015),
])
def test_den_boer_random_pricing(name, mean_price, mean_profit, mean_gain):
    market = LogitMarket.symmetric(2)
    nash, cartel = market.nash_prices()[0], market.monopoly_prices()[0]
    gap = cartel - nash
    grid = {
        "around both benchmarks": np.linspace(nash - 0.1 * gap, cartel + 0.1 * gap, 15),
        "centered on Nash": np.linspace(nash - gap, nash + gap, 15),
        "from cost upwards": np.linspace(1, 2 * nash - 1, 17)[1:-1],
    }[name]
    prices = every_price_pair(grid)
    assert prices.mean() == pytest.approx(mean_price, abs=rounding(5))
    assert market.profits(prices).mean() == pytest.approx(mean_profit, abs=rounding(6))
    assert profit_gain(market, prices).mean() == pytest.approx(mean_gain, abs=rounding(6))


# Johnson, Rhodes & Wildenbeest (July 2021), TSE Working Paper 1146, tables 1 and 2.
@pytest.mark.parametrize("mu, nash, cartel", [(1 / 4, 1.473, 1.925), (1 / 20, 1.100, 1.893)])
def test_johnson_rhodes_wildenbeest_prices(mu, nash, cartel):
    market = LogitMarket.symmetric(2, mu=mu)
    assert market.nash_prices() == pytest.approx([nash] * 2, abs=rounding(3))
    assert market.monopoly_prices() == pytest.approx([cartel] * 2, abs=rounding(3))
