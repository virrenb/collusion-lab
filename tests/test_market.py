import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from collusion_lab.market import LogitMarket, demand, profits

# Calvano et al. (2020) baseline: 2 firms, a=2, cost=1, a0=0, mu=0.25.
# Their paper reports Nash price ~1.473 and monopoly price ~1.925.
CALVANO_NASH_PRICE = 1.4729
CALVANO_MONOPOLY_PRICE = 1.9249


# ---------- demand ----------

def test_identical_firms_same_price_get_equal_shares():
    shares = demand([1.5, 1.5], a=[2.0, 2.0], a0=0.0, mu=0.25)
    assert shares[0] == pytest.approx(shares[1])


def test_shares_sum_below_one_because_of_outside_option():
    shares = demand([1.5, 1.5], a=[2.0, 2.0], a0=0.0, mu=0.25)
    assert shares.sum() < 1


def test_shares_plus_outside_share_equal_one():
    prices, a, a0, mu = np.array([1.2, 1.7, 2.1]), np.array([2.0, 2.5, 1.8]), 0.3, 0.4
    shares = demand(prices, a, a0, mu)
    # Outside share computed by hand from the formula.
    bottom = np.exp((a - prices) / mu).sum() + np.exp(a0 / mu)
    outside_share = np.exp(a0 / mu) / bottom
    assert shares.sum() + outside_share == pytest.approx(1.0)


def test_demand_matches_formula_by_hand():
    # Single firm, numbers simple enough to check on a calculator:
    # share = e^1 / (e^1 + e^0) = e / (e + 1)
    share = demand([1.0], a=[2.0], a0=0.0, mu=1.0)
    assert share[0] == pytest.approx(np.e / (np.e + 1))


def test_raising_own_price_lowers_own_share_and_raises_rivals():
    base = demand([1.5, 1.5], a=[2.0, 2.0], a0=0.0, mu=0.25)
    higher = demand([1.6, 1.5], a=[2.0, 2.0], a0=0.0, mu=0.25)
    assert higher[0] < base[0]
    assert higher[1] > base[1]


def test_demand_does_not_overflow_with_tiny_mu():
    shares = demand([1.0, 1.0], a=[2.0, 2.0], a0=0.0, mu=1e-3)
    assert np.all(np.isfinite(shares))
    assert shares.sum() <= 1.0


# ---------- profits ----------

def test_profit_is_markup_times_share():
    prices, costs = np.array([1.5, 1.8]), np.array([1.0, 1.0])
    a = np.array([2.0, 2.0])
    expected = (prices - costs) * demand(prices, a, 0.0, 0.25)
    assert profits(prices, costs, a, 0.0, 0.25) == pytest.approx(expected)


def test_pricing_at_cost_earns_zero_profit():
    assert profits([1.0, 1.0], [1.0, 1.0], [2.0, 2.0], 0.0, 0.25) == pytest.approx([0.0, 0.0])


# ---------- market setup ----------

def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError):
        LogitMarket(a=[2.0, 2.0], costs=[1.0], a0=0.0, mu=0.25)


def test_nonpositive_mu_is_rejected():
    with pytest.raises(ValueError):
        LogitMarket.symmetric(2, mu=0.0)


# ---------- Nash (competitive) benchmark ----------

def test_nash_price_matches_calvano_baseline():
    p = LogitMarket.symmetric(2).nash_prices()
    assert p == pytest.approx([CALVANO_NASH_PRICE] * 2, abs=1e-4)


def test_no_firm_gains_by_deviating_from_nash():
    """The definition of Nash: each price is the best reply to the others."""
    market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)
    nash = market.nash_prices()
    for i in range(market.n_firms):
        def own_loss(p_i):
            p = nash.copy()
            p[i] = p_i
            return -market.profits(p)[i]
        best = minimize_scalar(own_loss, bounds=(0.0, 5.0), method="bounded",
                               options={"xatol": 1e-10})
        assert best.x == pytest.approx(nash[i], abs=1e-5)


def test_nash_price_falls_as_firms_are_added():
    prices = [LogitMarket.symmetric(n).nash_prices()[0] for n in (2, 3, 5, 10)]
    assert all(later < earlier for earlier, later in zip(prices, prices[1:]))
    assert all(p > 1.0 for p in prices)  # still above cost


# ---------- monopoly (cartel) benchmark ----------

def test_monopoly_price_matches_calvano_baseline():
    p = LogitMarket.symmetric(2).monopoly_prices()
    assert p == pytest.approx([CALVANO_MONOPOLY_PRICE] * 2, abs=1e-4)


def test_monopoly_matches_brute_force_joint_optimization():
    """Check the equal-markup shortcut against a general-purpose optimizer."""
    market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)
    brute = minimize(lambda p: -market.profits(p).sum(), x0=market.costs + 0.5,
                     method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14,
                                                    "maxiter": 20000})
    assert market.monopoly_prices() == pytest.approx(brute.x, abs=1e-5)


@pytest.mark.parametrize("n_firms", [2, 3, 5])
def test_cartel_prices_and_total_profit_exceed_nash(n_firms):
    market = LogitMarket.symmetric(n_firms)
    nash, mono = market.nash_prices(), market.monopoly_prices()
    assert np.all(mono > nash)
    assert market.profits(mono).sum() > market.profits(nash).sum()
