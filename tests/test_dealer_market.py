import numpy as np
import pytest

from collusion_lab.dealer_market import DealerMarket
from collusion_lab.grid import grid_equilibria, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain

# value, mu, informed, move, informed_mu, competitive, cartel, extra cartel profit.
# The last three numbers were worked out by the math checker with its own code.
SOLVED = [
    (10, 2, 0.2, 10, 2, 5.783, 9.400, 0.514),
    (10, 2, 0.2, 10, 1, 6.473, 9.450, 0.324),
    (10, 2, 0.2, 10, 0.5, 7.317, 9.511, 0.160),
    (10, 4, 0.2, 10, 1, 9.055, 10.997, 0.081),
    (10, 1, 0.2, 10, 0.5, 4.996, 8.932, 0.977),
    (10, 2, 0.2, 5, 0.5, 4.800, 8.904, 0.505),
    (10, 2, 0.2, 15, 1, 8.045, 9.534, 0.086),
    (10, 2, 0.15, 12, 1, 6.409, 9.372, 0.301),
]

# Markets whose best half-spread is far above value, move or mu.
FAR = [
    (0, 2, 0, 0, 1, 2.4535, 2.9261),
    (1, 0.5, 0.3, 20, 0.5, 20.6134, 20.7315),
    (2, 1, 0.3, 2, 20, 26.5350, 31.2611),
]


@pytest.mark.parametrize("value, mu, informed, move, informed_mu, nash, cartel, extra", SOLVED)
def test_half_spreads_match_a_separate_solution(value, mu, informed, move, informed_mu, nash, cartel, extra):
    market = DealerMarket(2, value, mu, informed, move, informed_mu)
    assert market.nash_prices() == pytest.approx([nash, nash], abs=6e-4)
    assert market.monopoly_prices() == pytest.approx([cartel, cartel], abs=6e-4)
    ratio = market.profits(market.monopoly_prices()).sum() / market.profits(market.nash_prices()).sum()
    assert ratio - 1 == pytest.approx(extra, abs=6e-4)


@pytest.mark.parametrize("value, mu, informed, move, informed_mu, nash, cartel", FAR)
def test_the_search_goes_high_enough(value, mu, informed, move, informed_mu, nash, cartel):
    market = DealerMarket(2, value, mu, informed, move, informed_mu)
    assert market.nash_prices()[0] == pytest.approx(nash, abs=6e-5)
    assert market.monopoly_prices()[0] == pytest.approx(cartel, abs=6e-5)


def test_one_outcome_is_found_even_if_informed_traders_hardly_differ():
    market = DealerMarket(4, 3.6151, 2.19703, 0.347236, 2.51204, 0.020583)
    assert market.nash_prices()[0] == pytest.approx(2.7927, abs=6e-5)


@pytest.mark.parametrize("n_firms", [2, 3, 4])
def test_it_is_the_old_market_if_both_groups_choose_alike(n_firms):
    dealers = DealerMarket(n_firms, value=10, mu=2, informed=0.2, move=10, informed_mu=2)
    logit = LogitMarket.symmetric(n_firms, a=10, cost=0.2 * 10, mu=2)
    tries = np.random.default_rng(0).uniform(1, 12, (50, n_firms))
    assert dealers.profits(tries) == pytest.approx(logit.profits(tries), abs=1e-12)
    assert dealers.nash_prices() == pytest.approx(logit.nash_prices(), abs=1e-5)
    assert dealers.monopoly_prices() == pytest.approx(logit.monopoly_prices(), abs=1e-5)


def test_nobody_gains_by_moving_alone():
    market = DealerMarket()
    nash = market.nash_prices()
    own = np.linspace(0, 30, 30_001)
    alone = market.profits(np.column_stack([own, np.full_like(own, nash[1])]))[:, 0]
    assert alone.max() <= market.profits(nash)[0] + 1e-9


def test_the_two_dealers_have_no_unequal_competitive_outcome():
    market = DealerMarket()
    points = np.linspace(0, 25, 251)
    gaps = [market.best_reply(market.best_reply(point)) - point for point in points]
    assert np.count_nonzero(np.diff(np.sign(gaps))) == 1


def test_a_cartel_gains_nothing_from_unequal_half_spreads():
    market = DealerMarket()
    tries = np.linspace(0, 20, 401)
    pairs = np.stack(np.meshgrid(tries, tries), axis=-1)
    assert market.profits(pairs).sum(axis=-1).max() <= market.profits(market.monopoly_prices()).sum() + 1e-9


def test_informed_traders_widen_competitive_spreads_without_collusion():
    choose_alike = DealerMarket(2, 10, 2, 0.2, 10, informed_mu=2)
    shop_around = DealerMarket(2, 10, 2, 0.2, 10, informed_mu=0.5)
    assert shop_around.nash_prices()[0] > choose_alike.nash_prices()[0] + 1.5


@pytest.mark.parametrize(
    "settings, message",
    [
        ((2, 10, 1, 0.3, 10, 0.05), "0 competitive"),
        ((2, 6, 2, 0.5, 3, 0.05), "2 competitive"),
        # Pairs that lie close together, or where a best reply jumps in between.
        ((2, 4, 2.5, 0.45, 3, 0.1), "2 competitive"),
        ((2, 11, 3, 0.65, 3.5, 0.2), "2 competitive"),
        ((3, 6, 3, 0.3, 3.5, 0.1), "2 competitive"),
        # Nobody trades, so every profit is rounded to 0.
        ((2, -10, 0.01, 0, 0, 0.01), "0 competitive"),
        ((2, 6, 1, 0.3, 10, 0.5), "not above"),
    ],
)
def test_markets_without_a_clear_benchmark_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        DealerMarket(*settings).monopoly_prices()


@pytest.mark.parametrize(
    "wrong",
    [{"n_firms": 1}, {"mu": 0}, {"informed_mu": 0}, {"informed": 1}, {"informed": -0.1}, {"move": -1},
     {"value": np.nan}, {"mu": 0.001}],
)  # fmt: skip
def test_impossible_settings_are_refused(wrong):
    with pytest.raises(ValueError):
        DealerMarket(**wrong)


def test_menu_and_profit_gain_work_with_dealers():
    market = DealerMarket()
    menu = price_grid(market)
    assert menu[0, [0, -1]] == pytest.approx([6.113, 9.669], abs=6e-4)
    (state,) = grid_equilibria(profit_table(market, menu), 15)  # one competitive outcome
    competitive = menu[0, [state // 15, state % 15]]
    assert competitive == pytest.approx([6.367, 6.367], abs=6e-4)
    assert profit_gain(market, competitive) == pytest.approx(-0.025, abs=6e-4)
    assert profit_gain(market, market.monopoly_prices()) == pytest.approx(1)
