import numpy as np
import pandas as pd
import pytest
from replicate_calvano import measure as measure_gain
from run_collusion_tests import SESSIONS, file_name, measure, meet_strangers, reaction, summarize

from collusion_lab.deviation import best_repliers
from collusion_lab.grid import grid_equilibria
from collusion_lab.metrics import profit_gain
from collusion_lab.sessions import Trained, baseline, baseline_setting
from collusion_lab.simulate import FixedStrategy, play

BASE = baseline_setting(2)
MARKET, PROFITS, PRICES, M = baseline(2)


def random_sessions(count, n_firms=2, seed=0):
    """Untrained strategies, saved the way trained ones are."""
    rng = np.random.default_rng(seed)
    n_states = M**n_firms
    best = rng.integers(M, size=(count, n_firms, n_states)).astype(np.uint8)
    state = rng.integers(n_states, size=count)
    return Trained(best, state, np.full(count, 200_000), np.ones(count, dtype=bool))


def test_best_repliers_never_count_as_punishing():
    """Measured against themselves, they react exactly as much as expected."""
    simple = best_repliers(PROFITS, M)
    states = grid_equilibria(PROFITS, M)
    rows = pd.DataFrame(row for s in states for row in measure((BASE, int(s), simple, s)))
    assert (rows["cut_push"] == 0).all()  # the published cut doesn't move them
    assert (rows["fixed_push"] < 0).all()
    assert (rows["rise_push"] > 0).all()
    # A patient firm would raise its price here, because its rival follows it up.
    assert (rows["one_change"] > 0).all()
    assert np.isnan(reaction(rows, "cut")).all()
    for name in ("fixed", "rise"):
        trained, expected = reaction(rows, name)
        assert trained == pytest.approx(expected)


def test_grim_trigger_reacts_more_than_best_repliers():
    high = 12
    start = high * M + high
    best = np.zeros((2, M * M), dtype=np.uint8)
    best[:, start] = high
    rows = pd.DataFrame(measure((BASE, 0, best, start)))
    trained, expected = reaction(rows, "fixed")
    fall = PRICES[start, 0] - PRICES[0, 0]
    pushed = PRICES[start, 0] - PRICES[(high - 2) * M + high, 0]
    assert trained == pytest.approx(fall / pushed)
    assert trained > 2 * abs(expected)
    assert (rows["cut_loses"] == 1).all()
    assert (rows["is_cut"] == 1).all()


def test_rises_never_push_down_and_cuts_never_push_up():
    trained = random_sessions(20)
    rows = pd.DataFrame(row for k in range(20) for row in measure((BASE, k, trained.best[k], trained.state[k])))
    assert (rows["rise_push"] >= 0).all()
    assert (rows["fixed_push"] <= 0).all()
    assert (rows["full_plan"] >= rows["one_change"] - 1e-9).all()


@pytest.mark.parametrize("n_firms", [2, 3])
def test_strangers_match_playing_it_out(n_firms):
    market, _, prices, _ = baseline(n_firms)
    trained = random_sessions(4, n_firms)
    gain = profit_gain(market, prices)
    steps = M ** np.arange(n_firms)[::-1]
    before, after = meet_strangers(n_firms, trained)
    for k in range(4):
        for source, found in (([k] * n_firms, before[k]), ([(k + i) % 4 for i in range(n_firms)], after[k])):
            agents = [FixedStrategy(np.eye(M)[trained.best[s, i]]) for i, s in enumerate(source)]
            start = sum(trained.state[s] // steps[i] % M * steps[i] for i, s in enumerate(source))
            periods = 40_000
            history = play(agents, baseline(n_firms)[1], M, periods, 0, state=int(start))
            played = gain[np.asarray(history) @ steps]
            assert played[periods // 2 :].mean() == pytest.approx(found, abs=2e-3)


def test_summary_by_hand():
    rows = pd.DataFrame(
        {
            "session": [0, 0, 1, 1],
            "cut_before": [2.0, 2.0, 1.0, 1.0],
            "cut_after": [1.0, 1.0, 1.0, 1.0],
            "cut_loses": [1.0, 0.0, 1.0, 1.0],
            "cut_length": [2.0, 4.0, 6.0, 8.0],
            "best_reply": [True, False, True, True],
        }
    )
    found = summarize(rows)
    assert found["rival_change"][0] == pytest.approx(1 / 1.5 - 1)  # not the -0.25 of averaged ratios
    assert found["cut_loses"] == pytest.approx((0.75, 0.25))
    assert found["length"] == pytest.approx((5.0, 2.0))
    assert found["equilibrium"] == pytest.approx((0.5, 0.5))  # one firm is not enough


def test_replication_averages_the_loop_and_not_the_way_there():
    a, b, c = 0, 16, 32  # both firms at positions 0, 1 and 2
    best = np.zeros((1, 2, M * M), dtype=np.uint8)
    best[0, :, a], best[0, :, b], best[0, :, c] = 1, 2, 1  # 0 -> 1 -> 2 -> 1 -> ...
    trained = Trained(best, np.array([a]), np.array([200_000]), np.array([True]))
    gain = profit_gain(MARKET, PRICES)
    row = measure_gain(2, trained).iloc[0]
    assert any(np.isclose(value, gain[[b, c]].mean()) for value in row if np.isreal(value))


def test_trial_runs_cannot_replace_the_full_results():
    assert file_name(SESSIONS) == "collusion_tests.csv"
    assert file_name(10) != file_name(SESSIONS)
