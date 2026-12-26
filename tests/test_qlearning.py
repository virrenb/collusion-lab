import inspect
import math

import numpy as np
import pytest

from collusion_lab.grid import all_choices, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import (
    QLearner,
    choose,
    initial_q,
    learn,
    limit_cycle,
    q_update,
    run_q_learners,
    run_until_stable,
)
from collusion_lab.simulate import play


def make_table(market, n_prices):
    return profit_table(market, price_grid(market, n_prices))


class Fixed:
    """A plug-in agent that always picks the same price and records its profit."""

    def __init__(self, choice):
        self.choice = choice
        self.profits = []

    def choose(self, state, rng):
        return self.choice

    def learn(self, state, choice, profit, next_state):
        self.profits.append(profit)


def test_update_matches_hand_calculation():
    q = np.array([[1.0, 2.0], [3.0, 5.0]])
    q_update(q, 0, 1, 10.0, 1, 0.1, 0.5)
    # target = 10 + 0.5 * 5 = 12.5, new value = 0.9 * 2 + 0.1 * 12.5 = 3.05
    assert q == pytest.approx(np.array([[1.0, 3.05], [3.0, 5.0]]))


def test_update_uses_old_values_when_the_state_repeats():
    q = np.array([[4.0, 1.0]])
    q_update(q, 0, 0, 2.0, 0, 0.5, 0.5)
    assert q[0, 0] == pytest.approx(0.5 * 4 + 0.5 * (2 + 0.5 * 4))


def test_choice_is_greedy_once_exploration_has_ended():
    q = np.array([[0.0, 5.0, 1.0], [9.0, 5.0, 1.0]])
    rng = np.random.default_rng(0)
    assert {choose(q, 0, 10**9, 1.0, rng) for _ in range(50)} == {1}
    assert {choose(q, 1, 10**9, 1.0, rng) for _ in range(50)} == {0}


def test_exploration_rate_and_random_choices():
    """With chance 0.5 of exploring 4 prices, non-best ones get 1/8 each."""
    q = np.array([[0.0, 0.0, 1.0, 0.0]])
    rng = np.random.default_rng(0)
    picks = [choose(q, 0, 1, math.log(2), rng) for _ in range(40_000)]
    shares = np.bincount(picks, minlength=4) / len(picks)
    assert shares == pytest.approx([0.125, 0.125, 0.625, 0.125], abs=0.01)


def test_initial_q_matches_published_random_play_profit():
    """den Boer et al. (2022), Table 6: random play earns 0.279906 on average."""
    q = initial_q(make_table(LogitMarket.symmetric(2), 15), 15, 0.95)
    assert q.shape == (2, 225, 15)
    assert q.mean() * 0.05 == pytest.approx(0.279906, abs=1e-6)


def test_initial_q_averages_over_rivals_only():
    market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)
    grid = price_grid(market, 3)
    q = initial_q(profit_table(market, grid), 3, 0.5)
    for firm in range(3):
        for choice in range(3):
            menus = list(grid)
            menus[firm] = [grid[firm, choice]]  # this price is fixed, rivals vary
            outcomes = [
                market.profits([first, middle, last])[firm]
                for first in menus[0]
                for middle in menus[1]
                for last in menus[2]
            ]
            assert q[firm, :, choice] == pytest.approx(np.full(27, np.mean(outcomes) / 0.5))


@pytest.mark.parametrize(
    "a, costs, n_prices",
    [([2.0, 2.0], [1.0, 1.0], 15), ([2.0, 2.3, 1.8], [1.0, 1.1, 0.9], 4)],
)
def test_fast_and_slow_paths_are_identical(a, costs, n_prices):
    table = make_table(LogitMarket(a, costs, 0.0, 0.25), n_prices)
    # A large beta, so the run covers both exploring and settling down.
    settings = dict(alpha=0.15, beta=2e-4, delta=0.95)
    fast, fast_q = run_q_learners(table, n_prices, 20_000, seed=7, **settings)
    agents = [QLearner(q, **settings) for q in initial_q(table, n_prices, 0.95)]
    slow = play(agents, table, n_prices, 20_000, seed=7)
    assert np.array_equal(fast, slow)
    assert np.array_equal(fast_q, [agent.q for agent in agents])


def test_seed_decides_the_result():
    table = make_table(LogitMarket.symmetric(2), 15)
    first, _ = run_q_learners(table, 15, 1000, seed=1)
    same, _ = run_q_learners(table, 15, 1000, seed=1)
    other, _ = run_q_learners(table, 15, 1000, seed=2)
    assert np.array_equal(first, same)
    assert not np.array_equal(first, other)


def test_learner_finds_the_best_reply_to_a_fixed_rival():
    """Against a rival that never reacts, the right answer is known."""
    market = LogitMarket.symmetric(2)
    table = make_table(market, 15)
    rival = 12
    best = table[:, 0].reshape(15, 15)[:, rival].argmax()
    # High delta slows this down without changing the answer, so use 0.5.
    learner = QLearner(initial_q(table, 15, 0.5)[0], beta=1e-4, delta=0.5)
    history = play([learner, Fixed(rival)], table, 15, 100_000, seed=0)
    assert np.mean(history[-1000:, 0] == best) > 0.99


def test_plug_in_agents_get_their_own_profit():
    market = LogitMarket(a=[2.0, 2.3], costs=[1.0, 1.1], a0=0.0, mu=0.25)
    grid = price_grid(market, 5)
    agents = [Fixed(4), Fixed(1)]
    history = play(agents, profit_table(market, grid), 5, 3, seed=0)
    assert history.tolist() == [[4, 1]] * 3
    expected = market.profits([grid[0, 4], grid[1, 1]])
    assert agents[0].profits == pytest.approx([expected[0]] * 3)
    assert agents[1].profits == pytest.approx([expected[1]] * 3)


def test_mistakes_are_rejected():
    table = make_table(LogitMarket.symmetric(2), 5)
    with pytest.raises(ValueError, match="not on the menu"):
        play([Fixed(5), Fixed(0)], table, 5, 1, seed=0)
    with pytest.raises(ValueError, match="one agent per firm"):
        play([Fixed(0)], table, 5, 1, seed=0)
    with pytest.raises(ValueError, match="belong together"):
        run_q_learners(table, 6, 1, seed=0)
    with pytest.raises(ValueError, match="belong together"):
        play([Fixed(0), Fixed(0)], table, 6, 1, seed=0)
    with pytest.raises(TypeError):
        play([Fixed(2.9), Fixed(0)], table, 5, 1, seed=0)
    with pytest.raises(ValueError, match="different game"):
        play([QLearner(np.zeros((9, 3))), Fixed(0)], table, 5, 1, seed=0)
    broken = table.copy()
    broken[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_until_stable(broken, 5, seed=0)
    bad_settings = (
        dict(alpha=0), dict(beta=-1), dict(beta=math.inf), dict(beta=math.nan), dict(delta=1)
    )
    for bad in bad_settings:
        with pytest.raises(ValueError):
            run_q_learners(table, 5, 1, seed=0, **bad)


@pytest.mark.parametrize(
    "choice, profit, changed",
    [
        (0, 10.0, True),  # a worse choice overtakes the best one
        (0, 1.5, False),  # a worse choice improves, but not enough
        (1, 0.0, True),  # the best choice falls behind
        (1, 9.0, False),  # the best choice gets even better
    ],
)
def test_learning_reports_a_new_best_choice(choice, profit, changed):
    q = np.array([[1.0, 2.0], [0.0, 0.0]])
    expected = q.copy()
    q_update(expected, 0, choice, profit, 1, 0.9, 0.5)
    best = q.argmax(axis=1)
    assert learn(q, best, 0, choice, profit, 1, 0.9, 0.5) == changed
    assert np.array_equal(q, expected)
    assert np.array_equal(best, expected.argmax(axis=1))


def test_remembered_best_choices_stay_correct():
    """Small whole numbers make ties common, where a mistake would show."""
    rng = np.random.default_rng(0)
    q = np.zeros((3, 4))
    best = q.argmax(axis=1)
    for _ in range(5000):
        state, choice, next_state = rng.integers(3), rng.integers(4), rng.integers(3)
        before, expected = best.copy(), q.copy()
        profit = float(rng.integers(-2, 3))
        q_update(expected, state, choice, profit, next_state, 1.0, 0.0)
        changed = learn(q, best, state, choice, profit, next_state, 1.0, 0.0)
        assert np.array_equal(q, expected)
        assert np.array_equal(best, q.argmax(axis=1))
        assert changed == (not np.array_equal(best, before))


@pytest.mark.parametrize("n_firms", [2, 3])
def test_session_stops_exactly_when_the_rule_says(n_firms):
    """Replay the session slowly, comparing whole tables after every period."""
    n_prices, stable = 3, 500
    table = make_table(LogitMarket.symmetric(n_firms), n_prices)
    settings = dict(alpha=0.15, beta=2e-3, delta=0.95)
    session = run_until_stable(table, n_prices, seed=3, stable_periods=stable, **settings)
    assert session.converged

    agents = [QLearner(q, **settings) for q in initial_q(table, n_prices, 0.95)]
    best = [np.array([agent.q.argmax(axis=1) for agent in agents])]

    class Watcher(QLearner):
        def learn(self, *args):
            super().learn(*args)
            best.append(np.array([agent.q.argmax(axis=1) for agent in agents]))

    # The last firm learns last, so it sees every table after the period.
    agents[-1].__class__ = Watcher
    history = play(agents, table, n_prices, session.periods, seed=3)

    changes = [t for t in range(1, len(best)) if not np.array_equal(best[t], best[t - 1])]
    assert session.periods == changes[-1] + stable
    assert max(np.diff([0, *changes])) <= stable  # it could not have stopped earlier
    assert np.array_equal(session.q, [agent.q for agent in agents])
    assert np.array_equal(all_choices(n_firms, n_prices)[session.state], history[-1])


def test_session_gives_up_at_the_period_limit():
    table = make_table(LogitMarket.symmetric(2), 5)
    session = run_until_stable(table, 5, seed=0, max_periods=1000)
    assert session.periods == 1000
    assert not session.converged
    _, q = run_q_learners(table, 5, 1000, seed=0)
    assert np.array_equal(session.q, q)


def test_limit_cycle_drops_the_run_up():
    """Two firms, two prices. States lead 0 -> 1 -> 2 -> 1, and 3 -> 3."""
    best = np.array([[0, 1, 0, 1], [1, 0, 1, 1]])  # digits of the next state
    q = np.eye(2)[best]
    assert limit_cycle(q, 0).tolist() == [1, 2]
    assert limit_cycle(q, 2).tolist() == [2, 1]
    assert limit_cycle(q, 3).tolist() == [3]


def test_small_sample_agrees_with_calvano():
    """Calvano et al. (2020), two firms: gain 0.849 (appendix, table A5), sd 0.112 (table 1).

    A quick guard with 40 sessions, so it allows 4 standard errors. The full
    replication is scripts/replicate_calvano.py.
    """
    market = LogitMarket.symmetric(2)
    grid = price_grid(market)
    table = profit_table(market, grid)
    gain = profit_gain(market, grid[[0, 1], all_choices(2, 15)])
    sessions = [run_until_stable(table, 15, seed) for seed in range(40)]
    assert all(session.converged for session in sessions)
    gains = [gain[limit_cycle(session.q, session.state)].mean() for session in sessions]
    assert np.mean(gains) == pytest.approx(0.849, abs=4 * 0.112 / math.sqrt(40))


def test_bad_stopping_limits_are_rejected():
    table = make_table(LogitMarket.symmetric(2), 5)
    bad_limits = (
        dict(stable_periods=0),
        dict(max_periods=0),
        dict(stable_periods=math.nan),
        dict(max_periods=math.nan),
    )
    for bad in bad_limits:
        with pytest.raises(ValueError):
            run_until_stable(table, 5, seed=0, **bad)


def test_defaults_are_the_published_settings():
    """Calvano et al. (2020): the representative experiment and stopping rule."""
    published = dict(alpha=0.15, beta=4e-6, delta=0.95)
    limits = dict(stable_periods=100_000, max_periods=10**9)
    for function, expected in (
        (QLearner, published),
        (run_q_learners, published),
        (run_until_stable, published | limits),
    ):
        parameters = inspect.signature(function).parameters
        assert {name: parameters[name].default for name in expected} == expected


def test_each_firm_has_its_own_random_numbers():
    """Replacing firm 0 must not change what firm 1 draws."""
    table = make_table(LogitMarket.symmetric(2), 5)
    q = initial_q(table, 5, 0.95)
    always_exploring = [QLearner(q[0], beta=0), QLearner(q[1], beta=0)]
    both = play(always_exploring, table, 5, 200, seed=0)
    alone = play([Fixed(0), QLearner(q[1], beta=0)], table, 5, 200, seed=0)
    assert np.array_equal(both[:, 1], alone[:, 1])
    assert not np.array_equal(both[:, 0], both[:, 1])


def test_learner_copies_its_table():
    q = np.zeros((25, 5))
    QLearner(q).learn(0, 0, 1.0, 0)
    assert not q.any()


def test_ties_go_to_the_cheapest_price():
    assert choose(np.zeros((1, 3)), 0, 10**9, 1.0, np.random.default_rng(0)) == 0


def test_session_can_settle_in_the_last_allowed_period():
    table = make_table(LogitMarket.symmetric(2), 5)
    # Learning is too slow to change any best choice.
    session = run_until_stable(
        table, 5, seed=0, alpha=1e-9, beta=700.0, stable_periods=100, max_periods=100
    )
    assert (session.periods, session.converged) == (100, True)


def test_session_returns_the_state_after_the_last_period():
    table = make_table(LogitMarket.symmetric(2), 5)
    settings = dict(seed=0, alpha=1e-9, beta=0.0)  # always exploring, so prices keep moving
    session = run_until_stable(table, 5, stable_periods=50, **settings)
    history, _ = run_q_learners(table, 5, session.periods, **settings)
    assert np.array_equal(all_choices(2, 5)[session.state], history[-1])
