import copy
import pickle
from itertools import count

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from collusion_lab import market as market_module
from collusion_lab.market import LogitMarket, demand, profits
from reference_solver import solve

# Calvano et al. (2020) baseline: 2 firms, a=2, cost=1, a0=0, mu=0.25.
# These are the benchmark prices implied by those baseline parameters.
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


def test_demand_handles_many_price_sets_at_once():
    a = [2.0, 2.3, 1.8]
    price_sets = np.array([[1.2, 1.7, 2.1], [1.5, 1.5, 1.5]])
    expected = [demand(p, a, a0=0.0, mu=0.25) for p in price_sets]
    assert demand(price_sets, a, a0=0.0, mu=0.25) == pytest.approx(np.array(expected))


def test_each_row_of_a_price_history_is_scaled_on_its_own():
    """One huge utility must not push the other rows' shares to 0/0.

    In row 2 both products and the outside option are equally attractive, so
    each gets 1/3.
    """
    shares = demand([[1.0, 1.0], [2.0, 2.0]], a=[2.0, 2.0], a0=0.0, mu=1e-3)
    assert shares == pytest.approx(np.array([[1 / 2, 1 / 2], [1 / 3, 1 / 3]]))


def test_demand_does_not_overflow_when_outside_option_is_best():
    # Utilities are 0, 0 and 1000, so nobody buys.
    with np.errstate(over="raise"):
        shares = demand([2.0, 2.0], a=[2.0, 2.0], a0=1.0, mu=1e-3)
    assert shares == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize("a0, mu", [
    ([0.0, 1.0], 0.25), (0.0, [0.2, 0.4]), ([[0.0], [1.0]], 0.25), (0.0, [[0.2], [0.4]]),
])
def test_demand_accepts_only_single_numbers_for_a0_and_mu(a0, mu):
    # With 2 periods and 2 firms, NumPy could match a list to firms by mistake.
    with pytest.raises(ValueError, match="single numbers"):
        demand([[1.4, 1.5], [1.5, 1.6]], [2.0, 2.0], a0, mu)


@pytest.mark.parametrize("mu", [0.0, -0.25, np.nan])
def test_demand_rejects_bad_mu(mu):
    with pytest.raises(ValueError, match="mu must be positive"):
        demand([1.5, 1.5], [2.0, 2.0], 0.0, mu)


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


@pytest.mark.parametrize("bad", [
    {"a": [2.0, np.nan]},
    {"a": [2.0, np.inf]},
    {"costs": [1.0, np.nan]},
    {"a0": np.nan},
    {"a0": -np.inf},
    {"mu": np.nan},
    {"mu": np.inf},
    {"a0": [0.0, 1.0]},
    {"mu": [0.2, 0.4]},
    {"a": [[2.0, 2.0]], "costs": [[1.0, 1.0]]},  # 2-D
    {"a": 2.0, "costs": 1.0},                    # not a list
    {"a": [], "costs": []},                      # no firms
])
def test_bad_market_parameters_are_rejected(bad):
    good = {"a": [2.0, 2.0], "costs": [1.0, 1.0], "a0": 0.0, "mu": 0.25}
    with pytest.raises(ValueError):
        LogitMarket(**(good | bad))


def test_changing_the_input_arrays_later_does_not_change_the_market():
    a, costs = np.array([2.0, 2.0]), np.array([1.0, 1.0])
    market = LogitMarket(a, costs, a0=0.0, mu=0.25)
    a[0] = costs[0] = 99.0
    assert market.a.tolist() == [2.0, 2.0]
    assert market.costs.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("prices", [1.5, [1.5], [1.5, 1.5, 1.5], [[1.5], [1.6]]])
def test_market_rejects_wrong_number_of_prices(prices):
    market = LogitMarket.symmetric(2)
    with pytest.raises(ValueError, match="one price per firm"):
        market.demand(prices)
    with pytest.raises(ValueError, match="one price per firm"):
        market.profits(prices)


def test_market_methods_use_the_market_parameters():
    a, costs, prices = [2.0, 2.3], [1.0, 1.1], [1.5, 1.7]
    market = LogitMarket(a, costs, a0=1.0, mu=0.4)
    assert market.demand(prices) == pytest.approx(demand(prices, a, 1.0, 0.4))
    assert market.profits(prices) == pytest.approx(profits(prices, costs, a, 1.0, 0.4))


def test_symmetric_passes_every_parameter_on():
    market = LogitMarket.symmetric(3, a=5.0, cost=2.0, a0=1.0, mu=0.5)
    assert market.a.tolist() == [5.0] * 3
    assert market.costs.tolist() == [2.0] * 3
    assert (market.a0, market.mu) == (1.0, 0.5)


@pytest.mark.parametrize("name", ["a", "costs", "a0", "mu"])
def test_market_parameters_cannot_be_replaced(name):
    # Otherwise mu could be set to a negative number after the checks have run.
    with pytest.raises(AttributeError):
        setattr(LogitMarket.symmetric(2), name, -0.25)


@pytest.mark.parametrize("name", ["a", "costs"])
def test_market_arrays_cannot_be_edited(name):
    with pytest.raises(ValueError, match="read-only"):
        getattr(LogitMarket.symmetric(2), name)[0] = np.nan


def test_changing_a_number_passed_as_an_array_does_not_change_the_market():
    a0, mu = np.array(0.0), np.array(0.25)
    market = LogitMarket([2.0, 2.0], [1.0, 1.0], a0, mu)
    a0[()], mu[()] = 5.0, -1.0
    assert (market.a0, market.mu) == (0.0, 0.25)


@pytest.mark.parametrize("make_copy", [
    copy.copy, copy.deepcopy, lambda market: pickle.loads(pickle.dumps(market)),
])
def test_copied_markets_are_equal_and_still_read_only(make_copy):
    market = LogitMarket([2.0, 2.3], [1.0, 1.1], 0.4, 0.25)
    copied = make_copy(market)
    assert copied == market
    with pytest.raises(ValueError, match="read-only"):
        copied.a[0] = np.nan
    with pytest.raises(ValueError, match="read-only"):
        copied.costs[0] = np.nan


def test_equal_markets_compare_equal():
    assert LogitMarket([2.0, 2.3], [1.0, 1.1], 0.0, 0.25) == LogitMarket([2.0, 2.3], [1.0, 1.1], 0.0, 0.25)


@pytest.mark.parametrize("other", [
    LogitMarket([2.0, 2.4], [1.0, 1.1], 0.0, 0.25),
    LogitMarket([2.0, 2.3], [1.0, 1.2], 0.0, 0.25),
    LogitMarket([2.0, 2.3], [1.0, 1.1], 0.1, 0.25),
    LogitMarket([2.0, 2.3], [1.0, 1.1], 0.0, 0.26),
    LogitMarket([2.0, 2.3, 2.3], [1.0, 1.1, 1.1], 0.0, 0.25),
    "not a market",
])
def test_different_markets_compare_unequal(other):
    assert LogitMarket([2.0, 2.3], [1.0, 1.1], 0.0, 0.25) != other


# ---------- wrong number of prices or costs ----------

@pytest.mark.parametrize("prices", [1.5, [1.5], [[1.5], [1.6]], [1.5, 1.5, 1.5]])
def test_demand_function_rejects_wrong_number_of_prices(prices):
    with pytest.raises(ValueError, match="one price per firm"):
        demand(prices, a=[2.0, 2.0], a0=0.0, mu=0.25)


def test_demand_function_rejects_a_single_number_for_quality():
    with pytest.raises(ValueError, match="a needs one entry per firm"):
        demand([1.5, 1.5], a=2.0, a0=0.0, mu=0.25)


@pytest.mark.parametrize("costs", [1.0, [1.0], [1.0, 1.0, 1.0]])
def test_profits_function_rejects_wrong_number_of_costs(costs):
    with pytest.raises(ValueError, match="one cost per firm"):
        profits([1.5, 1.5], costs, a=[2.0, 2.0], a0=0.0, mu=0.25)


# ---------- consumer surplus ----------

def test_surplus_matches_formula_by_hand():
    # One firm, mu = 1: surplus = ln(e^(2-1) + e^0) = ln(e + 1)
    market = LogitMarket(a=[2.0], costs=[1.0], a0=0.0, mu=1.0)
    assert market.consumer_surplus([1.0]) == pytest.approx(np.log(np.e + 1))


def test_raising_a_price_costs_buyers_the_quantity_they_buy():
    """Economic theory: the slope of surplus in a firm's price is minus its share."""
    market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.4, mu=0.25)
    prices, step = np.array([1.4, 1.7, 1.3]), 1e-6
    for i in range(3):
        bump = step * np.eye(3)[i]
        slope = (market.consumer_surplus(prices + bump)
                 - market.consumer_surplus(prices - bump)) / (2 * step)
        assert slope == pytest.approx(-market.demand(prices)[i], abs=1e-8)


def test_surplus_handles_a_price_history():
    market = LogitMarket(a=[2.0, 2.3], costs=[1.0, 1.1], a0=0.4, mu=0.25)
    history = np.random.default_rng(0).uniform(1.0, 2.5, size=(4, 5, 2))
    surplus = market.consumer_surplus(history)
    assert surplus.shape == (4, 5)
    for index in np.ndindex(4, 5):
        assert surplus[index] == pytest.approx(market.consumer_surplus(history[index]))


def test_surplus_does_not_overflow_with_tiny_mu():
    # With almost no differentiation, buyers just take the best deal: 2 - 1.2.
    market = LogitMarket.symmetric(2, mu=1e-4)
    assert market.consumer_surplus([1.2, 1.5]) == pytest.approx(0.8)


def test_surplus_rejects_wrong_number_of_prices():
    with pytest.raises(ValueError, match="one price per firm"):
        LogitMarket.symmetric(2).consumer_surplus([1.5])


# ---------- hard markets for both solvers ----------

# Correct answers come from tests/reference_solver.py, a separate 60-digit solver.
# Each row: a, costs, a0, mu, Nash prices, cartel markup.
SOLVER_CASES = [
    # Outside option with a0 != 0.
    ([2.0, 2.3, 1.8], [1.0, 1.1, 0.9], 1.0, 0.25,
     [1.293327122, 1.442488384, 1.179250772], 0.426712655),
    # One firm is much better than the others.
    ([7.0, 2.0], [1.0, 1.0], 0.0, 0.25, [5.540316848, 1.263799365], 5.251016131),
    ([2.1, 2.4, 7.6], [1.0, 1.0, 1.0], 0.0, 0.25,
     [1.253181652, 1.260555149, 5.672751481], 5.823902549),
    ([18.0, 40.0], [15.0, 15.0], 0.0, 1.0, [16.045871444, 34.970479601], 21.957503267),
    ([275.0, 200.0], [100.0, 100.0], 0.0, 3.0, [168.869446668, 103.136633909], 163.069021545),
    # A firm nobody wants settles at once, while the other two still move.
    ([-20.0, 2.0, 2.3], [1.0, 1.0, 1.0], 0.0, 0.25,
     [1.25, 1.404557527, 1.599036994], 1.069126281),
    # Small mu: almost everyone buys, so 1 - total share rounds to about 0.
    ([2.0, 4.0], [1.0, 1.0], 0.0, 0.08, [1.083643532, 2.836517730], 2.720271178),
    ([1.05, 2.3], [1.0, 1.0], 0.0, 0.05, [1.051135490, 2.113062839], 1.145646171),
    ([2.8, 3.0], [1.0, 1.0], 0.0, 0.04, [1.050265500, 1.195861871], 1.847828524),
    ([2.0, 2.1], [1.0, 1.0], 0.0, 0.026, [1.034507325, 1.105460933], 1.006178952),
    ([2.0, 2.1], [1.0, 1.0], 0.0, 0.02, [1.025132750, 1.097930936], 1.021856746),
    ([2.0, 2.1], [1.0, 1.0], 0.0, 0.005, [1.005290487, 1.091062318], 1.073178638),
]


@pytest.mark.parametrize("a, costs, a0, mu, nash, cartel_markup", SOLVER_CASES)
def test_solvers_match_high_precision_answers(a, costs, a0, mu, nash, cartel_markup):
    market = LogitMarket(a, costs, a0, mu)
    reference_nash, reference_cartel = solve(a, costs, a0, mu)
    assert reference_nash == pytest.approx(nash, rel=1e-8)
    assert reference_cartel == pytest.approx(market.costs + cartel_markup, rel=1e-8)
    assert market.nash_prices() == pytest.approx(nash, rel=1e-8)
    assert market.monopoly_prices() == pytest.approx(market.costs + cartel_markup, rel=1e-8)


def test_solvers_only_depend_on_quality_differences():
    """Adding the same amount to every quality, outside option included, changes nothing."""
    shifted = LogitMarket([1e6 + 2.0] * 2, [1.0, 1.0], a0=1e6, mu=0.25)
    assert shifted.nash_prices() == pytest.approx([CALVANO_NASH_PRICE] * 2, abs=1e-4)
    assert shifted.monopoly_prices() == pytest.approx([CALVANO_MONOPOLY_PRICE] * 2, abs=1e-4)


def test_nash_solver_raises_if_prices_never_settle(monkeypatch):
    # Replace the best reply with 1, 2, 3, ... so that prices keep moving.
    numbers = count(1)
    monkeypatch.setattr(market_module, "_best_markup", lambda own, others: next(numbers))
    with pytest.raises(RuntimeError, match="did not converge"):
        LogitMarket.symmetric(2).nash_prices()


def test_single_firm_nash_and_cartel_prices_are_equal():
    market = LogitMarket([2.0], [1.0], a0=0.0, mu=0.25)
    assert market.nash_prices() == pytest.approx(market.monopoly_prices())


# ---------- Nash (competitive) benchmark ----------

def test_nash_price_matches_calvano_baseline():
    p = LogitMarket.symmetric(2).nash_prices()
    assert p == pytest.approx([CALVANO_NASH_PRICE] * 2, abs=1e-4)


@pytest.mark.parametrize("cost_2, share_2", [
    (1.0, 0.500), (0.875, 0.545), (0.75, 0.588), (0.625, 0.627), (0.5, 0.662), (0.25, 0.722),
])
def test_nash_shares_match_calvano_table_4(cost_2, share_2):
    """Table 4 of Calvano et al. (2020): firm 2's Nash market share when c_1 = 1.

    The paper's shares add up to 1 (identical firms get 0.500 each), so divide
    by the total share to leave out the outside option.
    """
    market = LogitMarket([2.0, 2.0], [1.0, cost_2], a0=0.0, mu=0.25)
    shares = market.demand(market.nash_prices())
    assert shares[1] / shares.sum() == pytest.approx(share_2, abs=0.0006)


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
