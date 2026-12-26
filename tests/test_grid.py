import numpy as np
import pytest

from collusion_lab.grid import all_choices, grid_equilibria, price_grid, profit_table
from collusion_lab.market import LogitMarket


@pytest.fixture
def market():
    """Three different firms, so mixing up firms would change the answer."""
    return LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)


def test_baseline_grid_matches_hand_calculation():
    """Nash 1.4729 and cartel 1.9250, so the gap is 0.4521."""
    grid = price_grid(LogitMarket.symmetric(2))
    assert grid.shape == (2, 15)
    assert grid[:, 0] == pytest.approx([1.4277, 1.4277], abs=2e-4)
    assert grid[:, -1] == pytest.approx([1.9702, 1.9702], abs=2e-4)


def test_each_firm_gets_its_own_row(market):
    nash, cartel = market.nash_prices(), market.monopoly_prices()
    grid = price_grid(market, n_prices=7, margin=0.2)
    assert grid.shape == (3, 7)
    for i in range(3):
        gap = cartel[i] - nash[i]
        assert grid[i, 0] == pytest.approx(nash[i] - 0.2 * gap)
        assert grid[i, -1] == pytest.approx(cartel[i] + 0.2 * gap)


def test_prices_rise_in_equal_steps(market):
    steps = np.diff(price_grid(market), axis=1)
    assert np.all(steps > 0)
    assert steps == pytest.approx(np.repeat(steps[:, :1], 14, axis=1))


def test_zero_margin_runs_from_nash_to_cartel(market):
    grid = price_grid(market, margin=0)
    assert grid[:, 0] == pytest.approx(market.nash_prices())
    assert grid[:, -1] == pytest.approx(market.monopoly_prices())


def test_bad_grid_settings_are_rejected(market):
    with pytest.raises(ValueError):
        price_grid(LogitMarket.symmetric(1))
    with pytest.raises(ValueError):
        price_grid(market, n_prices=1)
    with pytest.raises(ValueError):
        price_grid(market, margin=-0.1)
    with pytest.raises(ValueError):
        price_grid(market, margin=np.inf)


def test_states_read_choices_as_digits():
    choices = all_choices(n_firms=2, n_prices=15)
    assert choices.shape == (225, 2)
    assert list(choices[3 * 15 + 7]) == [3, 7]


def test_profit_table_matches_the_market(market):
    grid = price_grid(market, n_prices=4)
    table = profit_table(market, grid)
    assert table.shape == (64, 3)
    # Choices (2, 0, 3) are state 2*16 + 0*4 + 3 = 35.
    prices = [grid[0, 2], grid[1, 0], grid[2, 3]]
    assert table[35] == pytest.approx(market.profits(prices))


@pytest.mark.parametrize(
    "n_firms, expected", [(2, [(1, 1), (2, 2)]), (3, [(1, 1, 1)]), (4, [(1, 1, 1, 1)])]
)
def test_competitive_choices_on_the_baseline_grid(n_firms, expected):
    market = LogitMarket.symmetric(n_firms)
    found = grid_equilibria(profit_table(market, price_grid(market)), 15)
    assert [tuple(row) for row in all_choices(n_firms, 15)[found]] == expected


def test_grid_equilibria_match_a_slow_check(market):
    """Different firms: try every change by every firm, one at a time."""
    n_prices = 6
    grid = price_grid(market, n_prices)
    expected = []
    for state, choices in enumerate(all_choices(3, n_prices)):
        prices = grid[np.arange(3), choices]
        now = market.profits(prices)
        tempted = False
        for i in range(3):
            for other in grid[i]:
                changed = prices.copy()
                changed[i] = other
                tempted |= market.profits(changed)[i] > now[i] + 1e-12
        if not tempted:
            expected.append(state)
    assert list(grid_equilibria(profit_table(market, grid), n_prices)) == expected


def test_grid_equilibria_of_known_games():
    # Prisoner's dilemma: 0 = cut, 1 = cooperate. Only (cut, cut) is stable.
    dilemma = np.array([[1.0, 1.0], [5.0, 0.0], [0.0, 5.0], [3.0, 3.0]])
    assert list(grid_equilibria(dilemma, 2)) == [0]
    # Matching pennies: somebody always wants to change.
    pennies = np.array([[1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
    assert list(grid_equilibria(pennies, 2)) == []
    with pytest.raises(ValueError):
        grid_equilibria(dilemma, 3)
