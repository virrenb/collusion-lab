"""Agents and options for testing trained agents, all used through play()."""

import numpy as np
import pytest

from collusion_lab.grid import all_choices, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.qlearning import QLearner, initial_q, limit_cycle, run_until_stable
from collusion_lab.simulate import FixedStrategy, ForcedOnce, NoMemory, play

N = 15
PROFITS = profit_table(LogitMarket.symmetric(2), price_grid(LogitMarket.symmetric(2)))


@pytest.fixture(scope="module")
def session():
    return run_until_stable(PROFITS, N, seed=[2, 1])  # settles on a loop of two states


def test_trained_agents_replay_their_loop(session):
    cycle = limit_cycle(session.q, session.state)
    assert len(cycle) == 2  # a loop of one would not show a wrong order
    history = play([FixedStrategy(q) for q in session.q], PROFITS, N, 6, seed=0, state=cycle[-1])
    np.testing.assert_array_equal(history, np.tile(all_choices(2, N)[cycle], (3, 1)))


def test_forced_price_lasts_one_period_and_the_rival_reacts_later(session):
    start = limit_cycle(session.q, session.state)[-1]
    agents = [FixedStrategy(q) for q in session.q]
    usual = play(agents, PROFITS, N, 5, seed=0, state=start)
    agents[0] = ForcedOnce(agents[0], period=2, choice=3)
    history = play(agents, PROFITS, N, 5, seed=0, state=start)
    np.testing.assert_array_equal(history[:2], usual[:2])
    assert history[2, 0] == 3
    assert history[2, 1] == usual[2, 1]  # the rival can't see the cut yet
    after = 3 * N + usual[2, 1]
    assert list(history[3]) == list(session.q[:, after].argmax(axis=1))


def test_forced_period_does_not_shift_random_numbers():
    def learners():
        return [QLearner(q) for q in initial_q(PROFITS, N, 0.95)]

    usual = play(learners(), PROFITS, N, 50, seed=3)
    agents = learners()
    agents[0] = ForcedOnce(agents[0], period=10, choice=(usual[10, 0] + 1) % N)
    history = play(agents, PROFITS, N, 50, seed=3)
    # At this point nearly every choice is random, so only the forced one differs.
    assert np.argwhere(history != usual).tolist() == [[10, 0]]


def test_agent_without_memory_ignores_past_prices():
    start = initial_q(PROFITS, N, 0.95)
    learner = QLearner(start[0][:1], beta=0.01)
    rival = FixedStrategy(np.eye(N)[np.arange(N**2) % N])  # repeats its own last price
    play([NoMemory(learner), rival], PROFITS, N, 5000, seed=0, state=7)
    assert learner.q.shape == (1, N)
    # The rival stays at price 7, so the best reply to 7 must win.
    assert learner.q[0].argmax() == PROFITS[np.arange(N) * N + 7, 0].argmax()


def test_impossible_starting_states_are_rejected(session):
    agents = [FixedStrategy(q) for q in session.q]
    for state in (-1, N**2):
        with pytest.raises(ValueError):
            play(agents, PROFITS, N, 1, seed=0, state=state)


def test_tables_of_the_wrong_size_are_rejected_inside_wrappers():
    full, other = initial_q(PROFITS, N, 0.95)
    bad_agents = [
        ForcedOnce(QLearner(full[:1]), period=0, choice=3),  # this used to crash Python
        NoMemory(QLearner(full)),
        NoMemory(QLearner(full[:1, :7])),
        ForcedOnce(NoMemory(QLearner(full)), period=0, choice=3),
        NoMemory(ForcedOnce(QLearner(full), period=0, choice=3)),
        FixedStrategy(full[:1]),
    ]
    for agent in bad_agents:
        with pytest.raises(ValueError):
            play([agent, FixedStrategy(other)], PROFITS, N, 1, seed=0)
    for agent in (
        ForcedOnce(NoMemory(QLearner(full[:1])), period=0, choice=3),
        NoMemory(ForcedOnce(QLearner(full[:1]), period=0, choice=3)),
    ):
        play([agent, FixedStrategy(other)], PROFITS, N, 1, seed=0)
