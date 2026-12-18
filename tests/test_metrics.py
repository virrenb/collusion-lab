import numpy as np
import pytest

from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_change, profit_gain


@pytest.fixture
def market():
    """Three different firms, so mixing up firms would change the answer."""
    return LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)


def test_gain_is_zero_at_nash_prices(market):
    assert profit_gain(market, market.nash_prices()) == pytest.approx(0.0, abs=1e-9)


def test_gain_is_one_at_cartel_prices(market):
    assert profit_gain(market, market.monopoly_prices()) == pytest.approx(1.0)


def test_gain_is_negative_when_pricing_at_cost(market):
    assert profit_gain(market, market.costs) < 0


def test_halfway_prices_capture_more_than_half_the_gain():
    """Profit is flat near its peak, so the first price rises matter most."""
    market = LogitMarket.symmetric(2)
    halfway = (market.nash_prices() + market.monopoly_prices()) / 2
    assert 0.5 < profit_gain(market, halfway) < 1


def test_gain_uses_average_profit_of_unequal_firms():
    """Average the profits first, then take the ratio; not one firm's ratio.

    Profits are recomputed here from the formula, and the two benchmark prices
    come from tests/reference_solver.py.
    """
    a, costs, a0, mu = np.array([2.0, 2.3, 1.8]), np.array([1.0, 1.1, 0.9]), 1.0, 0.25

    def average_profit(p):
        weights = np.exp((a - p) / mu)
        return ((p - costs) * weights / (weights.sum() + np.exp(a0 / mu))).sum() / 3

    nash = average_profit(np.array([1.293327122, 1.442488384, 1.179250772]))
    cartel = average_profit(costs + 0.426712655)
    prices = np.array([1.4, 1.7, 1.3])
    expected = (average_profit(prices) - nash) / (cartel - nash)
    assert expected == pytest.approx(0.110037, abs=1e-6)
    assert profit_gain(LogitMarket(a, costs, a0, mu), prices) == pytest.approx(expected, abs=1e-7)


def test_price_history_gives_one_gain_per_period(market):
    history = np.random.default_rng(0).uniform(1.0, 2.5, size=(4, 5, 3))
    gains = profit_gain(market, history)
    assert gains.shape == (4, 5)
    for index in np.ndindex(4, 5):
        assert gains[index] == pytest.approx(profit_gain(market, history[index]))


def test_wrong_number_of_firms_is_rejected(market):
    # Without a check, NumPy would silently stretch one price to all firms.
    with pytest.raises(ValueError, match="one price per firm"):
        profit_gain(market, [[1.5], [1.6]])


def test_single_firm_market_is_rejected():
    """With one firm, Nash and cartel coincide, so the index is 0/0."""
    with pytest.raises(ValueError, match="at least 2 firms"):
        profit_gain(LogitMarket.symmetric(1), [1.5])


@pytest.mark.parametrize("a0", [3.5, 4.0, 10.0])
def test_nearly_equal_benchmarks_are_rejected(a0):
    """When almost nobody buys, collusion gains nothing and the index is 0/0."""
    with pytest.raises(ValueError, match="too close"):
        profit_gain(LogitMarket.symmetric(2, a0=a0), [1.5, 1.5])


def test_small_but_measurable_gain_is_accepted():
    """At a0=3 the cartel earns only 8e-9 more than Nash, which is still measurable."""
    market = LogitMarket.symmetric(2, a0=3.0)
    assert profit_gain(market, market.monopoly_prices()) == pytest.approx(1.0, abs=1e-6)


# ---------- profit change per firm ----------

def test_nobody_gains_or_loses_at_nash_prices(market):
    assert profit_change(market, market.nash_prices()) == pytest.approx([0.0] * 3, abs=1e-9)


def test_profit_change_shows_a_firm_that_loses():
    """The index is positive here even though firm 1 earns less than at Nash."""
    market = LogitMarket.symmetric(2)
    prices = [1.925, 1.6]
    assert profit_gain(market, prices) > 0
    change = profit_change(market, prices)
    assert change[0] < 0 < change[1]


def test_profit_change_matches_profits_computed_by_hand():
    # Nash price 1.472927 is the published-parameter baseline checked elsewhere.
    def profit(own, rival):
        top = np.exp((2 - own) / 0.25)
        return (own - 1) * top / (top + np.exp((2 - rival) / 0.25) + 1)

    nash = profit(1.472926660, 1.472926660)
    expected = [profit(1.6, 1.8) - nash, profit(1.8, 1.6) - nash]
    assert profit_change(LogitMarket.symmetric(2), [1.6, 1.8]) == pytest.approx(expected, abs=1e-8)


def test_profit_change_keeps_the_shape_of_a_price_history(market):
    history = np.random.default_rng(0).uniform(1.0, 2.5, size=(4, 3))
    change = profit_change(market, history)
    assert change.shape == (4, 3)
    assert change[2] == pytest.approx(profit_change(market, history[2]))
