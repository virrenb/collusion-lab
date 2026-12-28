import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import train_dealers as script

from collusion_lab import sessions
from collusion_lab.database import connect, load_agents
from collusion_lab.dealer_market import DealerMarket
from collusion_lab.dealer_sessions import DealerSetting
from collusion_lab.metrics import profit_gain

EASY = ("easy", 0.0, DealerSetting(2, informed=0.1, stream=9))
HOPELESS = ("hopeless", 0.75, DealerSetting(2, informed=0.62))  # a cartel adds only 2.5%


@pytest.fixture
def database(tmp_path):
    return connect(tmp_path / "test.db")


def rows(database, query):
    return database.execute(query).fetchall()


def test_there_are_eight_different_markets():
    found = list(script.dealer_markets())
    assert len({name for name, _, _ in found}) == len({m[2].stream for m in found}) == 8
    assert {(setting.n_firms, loss) for _, loss, setting in found} == {
        (n, loss) for n in (2, 3) for loss in (0, 0.25, 0.5, 0.75)
    }


def test_benchmarks_match_the_math_checkers_numbers():
    # The same market as in test_dealer_market.py: 6.409, 9.372 and 0.301.
    assert script.benchmarks(DealerSetting(2, informed=0.15)) == pytest.approx((6.409, 9.372, 0.301), abs=6e-4)


def test_agents_are_trained_tested_and_saved(database):
    assert script.run(database, [EASY, HOPELESS], 3, 2)["easy"] == "trained"
    trained = load_agents(database, "easy")
    for number in range(3):
        for saved, again in zip(trained, EASY[2].train(number)):
            assert np.array_equal(saved[number], again)
    dealers = DealerMarket(2, informed=0.1)
    stored = {row[:3]: row[3] for row in rows(database, "SELECT session, firm, measure, value FROM results")}
    assert len(stored) == 3 * 2 * 20
    for number in range(3):
        assert stored[number, 1, "gain"] == stored[number, 2, "gain"]
        if stored[number, 1, "loop"] == 1:  # one constant pair of half-spreads
            pair = [stored[number, firm, "price"] for firm in (1, 2)]
            assert stored[number, 1, "gain"] == pytest.approx(profit_gain(dealers, pair))
    [(status, sessions_kept)] = rows(
        database, "SELECT status, (SELECT COUNT(*) FROM agents) FROM dealer_markets WHERE name = 'hopeless'"
    )
    assert status == "rejected: a cartel would add less than 5% to profits" and sessions_kept == 1


def test_finished_markets_are_skipped_until_something_changes(database, monkeypatch):
    calls = []

    def quick(setting, count):
        calls.append(setting.stream)
        return "trained", b"agents", [(0, 1, "gain", 0.5)], 0.1

    monkeypatch.setattr(script, "train_market", quick)
    monkeypatch.setattr(sessions, "background", ThreadPoolExecutor)
    assert script.run(database, [EASY], 2, 1) == {"easy": "trained"}
    assert script.run(database, [EASY], 2, 1) == {}
    changed = ("easy", 0.0, EASY[2]._replace(stream=10))
    assert script.run(database, [changed], 2, 1) == {"easy": "trained"}
    assert script.run(database, [changed], 3, 1) == {"easy": "trained"}
    monkeypatch.setattr(script, "code_version", lambda: "changed")
    assert script.run(database, [changed], 3, 1) == {"easy": "trained"}
    assert calls == [9, 10, 10, 10]
    assert rows(database, "SELECT setting, sessions FROM dealer_markets") == [(json.dumps(changed[2]), 3)]


def test_damaged_dealer_agents_are_found():
    setting = EASY[2]
    parts = zip(*(setting.train(number) for number in range(3)))
    trained = sessions.Trained(*(np.array(part) for part in parts))
    assert sessions.check_trained(setting, trained) == []
    best = trained.best.copy()
    best[1, 0, 100] = (best[1, 0, 100] + 1) % 15
    assert "training session 1 again gave another result" in sessions.check_trained(
        setting, trained._replace(best=best)
    )
