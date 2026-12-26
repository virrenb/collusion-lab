import inspect

import numpy as np
import pytest

from collusion_lab.deviation import (
    best_repliers,
    force_price,
    full_plan_gain,
    on_a_loop,
    one_change_gain,
    static_best_reply,
    switch,
    values,
)
from collusion_lab.grid import all_choices, grid_equilibria, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.qlearning import loop_from, next_states
from collusion_lab.simulate import FixedStrategy, ForcedOnce, play

# A game to check by hand. 0 = low price, 1 = high price. Both high earns 3
# each, both low earns 1 each, and undercutting earns 5 against 0.
# The states are (0,0), (0,1), (1,0) and (1,1).
GAME = np.array([[1.0, 1.0], [5.0, 0.0], [0.0, 5.0], [3.0, 3.0]])
PRICES = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])
GRIM = np.array([[0, 0, 0, 1], [0, 0, 0, 1]])  # high only after both were high
COPY = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])  # tit-for-tat
ALWAYS_HIGH = np.ones((2, 4), dtype=int)
HIGH = np.array([3])  # the loop in which both prices stay high


def random_case(n_firms, n_prices, seed):
    """Unequal firms with random strategies."""
    rng = np.random.default_rng(seed)
    market = LogitMarket(a=[2.0, 2.3, 1.8][:n_firms], costs=[1.0, 1.1, 0.9][:n_firms], a0=0, mu=0.25)
    grid = price_grid(market, n_prices)
    prices = grid[np.arange(n_firms), all_choices(n_firms, n_prices)]
    best = rng.integers(n_prices, size=(n_firms, n_prices**n_firms))
    return best, profit_table(market, grid), prices


def test_switch_changes_only_one_firm():
    states = switch([3 * 15 + 7, 0], n_firms=2, n_prices=15, firm=0)
    assert states[0].tolist() == [c * 15 + 7 for c in range(15)]
    assert states[1].tolist() == [c * 15 for c in range(15)]
    assert switch(3 * 15 + 7, 2, 15, firm=1).tolist() == [3 * 15 + c for c in range(15)]


def test_best_reply_in_the_hand_game():
    # Undercutting always pays for one period: 5 beats 3 and 1 beats 0.
    for firm in (0, 1):
        assert static_best_reply(GAME, 2, np.arange(4), firm).tolist() == [0, 0, 0, 0]


def test_best_reply_matches_trying_every_price():
    market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)
    grid = price_grid(market, 6)
    table = profit_table(market, grid)
    for firm in range(3):
        found = static_best_reply(table, 6, np.arange(6**3), firm)
        for state, choices in enumerate(all_choices(3, 6)):
            earned = []
            for other in range(6):
                changed = choices.copy()
                changed[firm] = other
                earned.append(market.profits(grid[np.arange(3), changed])[firm])
            assert found[state] == np.argmax(earned)


@pytest.mark.parametrize("n_firms", [2, 3])
def test_nobody_wants_to_move_at_a_competitive_outcome(n_firms):
    market = LogitMarket.symmetric(n_firms)
    table = profit_table(market, price_grid(market))
    states = grid_equilibria(table, 15)
    for firm in range(n_firms):
        expected = all_choices(n_firms, 15)[states, firm]
        assert static_best_reply(table, 15, states, firm).tolist() == expected.tolist()


def test_values_match_adding_up_the_periods():
    best, profits, _ = random_case(3, 3, seed=1)
    follow = next_states(best, 3)
    for delta in (0.0, 0.5, 0.95):
        expected = np.zeros_like(profits)
        state = follow
        for period in range(1500):
            expected += delta**period * profits[state]
            state = follow[state]
        assert values(profits, follow, delta) == pytest.approx(expected, rel=1e-12)


def test_on_a_loop_matches_following_every_state():
    for seed in range(20):
        best, _, _ = random_case(2, 4, seed)
        follow = next_states(best, 4)
        expected = [state in loop_from(follow, state) for state in range(16)]
        assert on_a_loop(follow).tolist() == expected


def test_cut_against_grim_trigger():
    result = force_price(GRIM, GAME, PRICES, 2, HIGH, firm=0, choices=0, delta=0.8)
    # Cut: 5 now, then 1 forever, 5 + 0.8 * 1 / 0.2 = 9. No cut: 3 / 0.2 = 15.
    assert result.gain == pytest.approx([9 / 15 - 1])
    assert result.push.tolist() == [-1.0]  # from price 2 to price 1
    assert result.rival_before.tolist() == [2.0]
    assert result.rival_after.tolist() == [1.0]
    assert result.length.tolist() == [2]  # both low from period 2 on
    assert not result.returned[0]


def test_cut_against_tit_for_tat():
    result = force_price(COPY, GAME, PRICES, 2, HIGH, firm=0, choices=0, delta=0.8)
    # The firms take turns undercutting: 5, 0, 5, 0, ... = 5 / (1 - 0.64).
    assert result.gain == pytest.approx([5 / 0.36 / 15 - 1])
    assert result.length.tolist() == [1]  # the forced state is already on the new loop
    assert not result.returned[0]


def test_forcing_the_usual_price_changes_nothing():
    result = force_price(GRIM, GAME, PRICES, 2, HIGH, firm=1, choices=1, delta=0.8)
    assert result.gain.tolist() == [0.0]
    assert result.length.tolist() == [1]
    assert result.returned[0]


def test_one_change_and_full_plan_differ_when_the_rival_never_reacts():
    # One change: 5 + 0.8 * 15 = 17. Undercutting forever: 5 / 0.2 = 25.
    args = (ALWAYS_HIGH, GAME, 2, HIGH, 0, 0.8)
    assert one_change_gain(*args) == pytest.approx([17 / 15 - 1])
    assert full_plan_gain(*args) == pytest.approx([25 / 15 - 1])


def test_nothing_beats_cooperating_with_a_patient_grim_trigger():
    assert one_change_gain(GRIM, GAME, 2, HIGH, 0, 0.8) == pytest.approx([0])
    assert full_plan_gain(GRIM, GAME, 2, HIGH, 0, 0.8) == pytest.approx([0])
    # An impatient firm cuts: 5 + 0.3 / 0.7 against 3 / 0.7.
    impatient = (5 + 0.3 / 0.7) / (3 / 0.7) - 1
    assert full_plan_gain(GRIM, GAME, 2, HIGH, 0, 0.3) == pytest.approx([impatient])


@pytest.mark.parametrize("n_firms, seed", [(2, 0), (2, 1), (3, 2), (3, 3)])
def test_forced_price_matches_playing_it_out(n_firms, seed):
    """Compare with the slow simulator, period by period."""
    n_prices, periods, delta = 4, 900, 0.95
    best, profits, prices = random_case(n_firms, n_prices, seed)
    follow = next_states(best, n_prices)
    cycle = loop_from(follow, 0)
    discount = delta ** np.arange(periods)
    for firm in range(n_firms):
        rivals = [i for i in range(n_firms) if i != firm]
        for choice in range(n_prices):
            result = force_price(best, profits, prices, n_prices, cycle, firm, choice, delta)
            for k, state in enumerate(cycle):
                earned = []
                for forced in (False, True):
                    agents = [FixedStrategy(np.eye(n_prices)[row]) for row in best]
                    if forced:
                        agents[firm] = ForcedOnce(agents[firm], 0, choice)
                    history = play(agents, profits, n_prices, periods, seed=0, state=state)
                    visited = history @ n_prices ** np.arange(n_firms)[::-1]
                    earned.append(discount @ profits[visited, firm])
                assert result.gain[k] == pytest.approx(earned[1] / earned[0] - 1, abs=1e-10)
                assert result.rival_after[k] == pytest.approx(prices[visited[1], rivals].mean())
                on_loop = [s in loop_from(follow, s) for s in visited[:300]]
                assert result.length[k] == on_loop.index(True) + 1
                assert result.returned[k] == (visited[-1] in cycle)


@pytest.mark.parametrize("n_firms, seed", [(2, 0), (3, 1)])
def test_gains_match_slow_calculations(n_firms, seed):
    n_prices, delta = 4, 0.9
    best, profits, _ = random_case(n_firms, n_prices, seed)
    follow = next_states(best, n_prices)
    states = np.arange(len(follow))
    for firm in range(n_firms):
        options = switch(follow, n_firms, n_prices, firm)
        own = np.zeros(len(follow))
        plan = np.zeros(len(follow))
        for _ in range(500):  # 0.9 ** 500 is about 1e-23
            own = profits[follow, firm] + delta * own[follow]
            plan = (profits[options, firm] + delta * plan[options]).max(axis=1)
        one = (profits[options, firm] + delta * own[options]).max(axis=1)
        found = one_change_gain(best, profits, n_prices, states, firm, delta)
        assert found == pytest.approx(one / own - 1, abs=1e-10)
        found = full_plan_gain(best, profits, n_prices, states, firm, delta)
        assert found == pytest.approx(plan / own - 1, abs=1e-10)
        assert np.all(plan >= one - 1e-12)


def test_best_repliers_rest_at_every_competitive_outcome():
    market = LogitMarket.symmetric(2)
    table = profit_table(market, price_grid(market))
    follow = next_states(best_repliers(table, 15), 15)
    for state in grid_equilibria(table, 15):
        assert follow[state] == state


def test_the_published_cut_does_not_push_a_competitive_firm():
    """The reason for also testing a cut of a fixed size."""
    market = LogitMarket.symmetric(2)
    grid = price_grid(market)
    table, prices = profit_table(market, grid), grid[[0, 1], all_choices(2, 15)]
    best = best_repliers(table, 15)
    cycle = np.array([2 * 15 + 2])  # the higher competitive outcome
    reply = static_best_reply(table, 15, cycle, 0)
    assert force_price(best, table, prices, 15, cycle, 0, reply).push.tolist() == [0.0]
    lower = force_price(best, table, prices, 15, cycle, 0, 0)
    assert lower.push[0] < 0
    assert lower.rival_after[0] < lower.rival_before[0]  # a cut, yet not a punishment


def test_a_moving_loop_uses_the_right_period():
    """The loop is 0 -> 1 -> 2 -> 0, so a mix-up of periods shows."""
    best = np.array([[0, 1, 0, 0], [1, 0, 0, 0]])
    prices = np.array([[1.0, 10.0], [1.0, 20.0], [2.0, 10.0], [2.0, 20.0]])
    result = force_price(best, GAME, prices, 2, np.array([0, 1, 2]), 0, [1, 0, 1], 0.8)
    assert result.forced.tolist() == [3, 0, 2]
    assert result.rival_before.tolist() == [20.0, 10.0, 10.0]
    assert result.push.tolist() == [1.0, -1.0, 1.0]


def test_ties_go_to_the_cheapest_price():
    assert static_best_reply(np.ones((4, 2)), 2, np.arange(4), 0).tolist() == [0] * 4


def test_default_patience_is_the_published_one():
    for function in (force_price, one_change_gain, full_plan_gain):
        assert inspect.signature(function).parameters["delta"].default == 0.95


def test_full_plan_finds_a_tiny_gain():
    game = GAME.copy()
    game[1, 0] = 3.0001
    gain = full_plan_gain(ALWAYS_HIGH, game, 2, HIGH, 0, 0.8)
    assert gain == pytest.approx([0.0001 / 3], rel=1e-6)


def test_small_whole_numbers_do_not_overflow():
    best = np.random.default_rng(1).integers(15, size=(4, 15**4))
    assert np.array_equal(next_states(best.astype(np.uint8), 15), next_states(best, 15))


@pytest.mark.parametrize("delta", [1.0, -0.5, float("nan")])
def test_impossible_patience_is_refused(delta):
    for function in (one_change_gain, full_plan_gain):
        with pytest.raises(ValueError, match="delta"):
            function(GRIM, GAME, 2, HIGH, 0, delta)
    with pytest.raises(ValueError, match="delta"):
        force_price(GRIM, GAME, PRICES, 2, HIGH, 0, 0, delta)


def test_input_that_does_not_fit_is_refused():
    for choice in (-1, 2):
        with pytest.raises(ValueError, match="not on the price menu"):
            force_price(GRIM, GAME, PRICES, 2, HIGH, 0, choice)
    for firm in (-1, 2):
        with pytest.raises(ValueError, match="no such firm"):
            one_change_gain(GRIM, GAME, 2, HIGH, firm)
    with pytest.raises(ValueError, match="belong together"):
        one_change_gain(GRIM, GAME, 3, HIGH, 0)
    with pytest.raises(ValueError, match="not on the menu"):
        one_change_gain(GRIM + 1, GAME, 2, HIGH, 0)
    for bad in (GAME - 1, GAME * np.nan):
        with pytest.raises(ValueError, match="profits"):
            full_plan_gain(GRIM, bad, 2, HIGH, 0)
