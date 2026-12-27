import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import train_on_real_markets as script

from collusion_lab import sessions
from collusion_lab.database import connect, load_agents
from collusion_lab.fuel import stream_for
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain
from collusion_lab.sessions import baseline_setting

BASE = baseline_setting(2)
LATER = datetime.now() + timedelta(days=1)
DETAILS = {
    "suburb": "PERTH",
    "quarter": "2024Q1",
    "firms": '["A", "B"]',
    "prices": "[150, 155]",
    "cost": 130.0,
    "outside_share": 0.2,
}


@pytest.fixture
def database(tmp_path):
    return connect(tmp_path / "test.db")


def rows(database, query):
    return database.execute(query).fetchall()


def market(name, setting=BASE):
    details = dict(DETAILS)
    if setting is None:
        details["status"] = "rejected: made up"
    return name, details, setting


def add_station(database, number, suburb, brand, cents, days, month=1, region="Metro"):
    database.execute(
        "INSERT INTO stations VALUES (?, ?, ?, ?, '6000', ?)", (number, str(number), "Road", suburb, region)
    )
    for day in range(1, days + 1):
        row = (number, "ULP", f"2024-{month:02d}-{day:02d}", cents, brand)
        database.execute("INSERT INTO prices VALUES (?, ?, ?, ?, ?)", row)
        database.execute("INSERT INTO prices VALUES (?, 'Diesel', ?, 900, ?)", (number, row[2], brand))


@pytest.fixture
def suburbs(database):
    for month in (1, 4):
        for day in range(1, 11):
            for terminal, location, cents in (("a", "KEWDALE", 128), ("b", "KWINANA", 132), ("c", "BROOME", 500)):
                database.execute(
                    "INSERT INTO wholesale VALUES (?, ?, 'ULP', ?, ?)",
                    (terminal, location, f"2024-{month:02d}-{day:02d}", cents),
                )
    add_station(database, 1, "BUSY", "Zed", 149, days=8)
    add_station(database, 2, "BUSY", "Zed", 152, days=10)
    add_station(database, 3, "BUSY", "Amp", 150, days=8)  # exactly 80% of the days
    add_station(database, 4, "BUSY", "Bee", 151, days=10)
    add_station(database, 5, "BUSY", "Cat", 153, days=10)
    add_station(database, 6, "ALONE", "Zed", 150, days=10)
    add_station(database, 7, "ALONE", "Zed", 151, days=10)
    add_station(database, 8, "ALONE", "Amp", 152, days=7)  # too few days
    add_station(database, 9, "CHEAP", "Zed", 150, days=10)
    add_station(database, 10, "CHEAP", "Amp", 120, days=10)
    add_station(database, 11, "FARAWAY", "Zed", 150, days=10, region="South West")
    add_station(database, 12, "FARAWAY", "Amp", 151, days=10, region="South West")
    add_station(database, 13, "LATE", "Zed", 150, days=10, month=4)
    add_station(database, 14, "LATE", "Amp", 151, days=10, month=4)
    return database


def test_markets_come_from_perth_suburbs_newest_quarter_first(suburbs):
    found = list(script.fuel_markets(suburbs, 0.2))
    assert [name for name, _, _ in found] == [
        "fuel/2024Q2/LATE/0.2",
        "fuel/2024Q1/BUSY/0.2",
        "fuel/2024Q1/CHEAP/0.2",
    ]


def test_each_brand_has_one_station_and_the_biggest_brand_is_first(suburbs):
    name, details, setting = list(script.fuel_markets(suburbs, 0.2))[1]
    assert json.loads(details["firms"]) == ["Zed", "Amp", "Bee"]
    assert json.loads(details["prices"]) == [152, 150, 151]  # Zed's station with more days
    assert details["cost"] == 130  # Perth terminals only
    assert setting.stream == stream_for(name)
    firms = LogitMarket(a=setting.a, costs=setting.costs, a0=setting.a0, mu=setting.mu)
    assert firms.nash_prices() == pytest.approx([152, 150, 151])
    assert firms.demand(firms.nash_prices()).sum() == pytest.approx(0.8)


def test_prices_and_costs_are_compared_on_the_same_days(database):
    for day in range(1, 11):
        cost = 100 if day <= 8 else 200
        row = ("a", "KEWDALE", f"2024-01-{day:02d}", cost)
        database.execute("INSERT INTO wholesale VALUES (?, ?, 'ULP', ?, ?)", row)
    add_station(database, 1, "HERE", "Amp", 110, days=10)
    add_station(database, 2, "HERE", "Bee", 112, days=8)
    database.execute("UPDATE prices SET cents = 210 WHERE station = 1 AND day > '2024-01-08'")
    [(_, details, _)] = script.fuel_markets(database, 0.2)
    assert json.loads(details["prices"]) == [110, 112]
    assert details["cost"] == 100


def test_a_market_the_model_cannot_explain_is_kept_with_the_reason(suburbs):
    _, details, setting = list(script.fuel_markets(suburbs, 0.2))[2]
    assert setting is None
    assert details["status"] == "rejected: a firm sells below cost"


@pytest.fixture(scope="module")
def outcome():
    return script.train_market(BASE, 2)


def test_a_trained_market_keeps_its_agents_and_measurements(outcome, database):
    status, agents, results, seconds = outcome
    assert status == "trained" and seconds > 0
    script.save(database, "here", DETAILS, BASE, outcome, 2)
    trained = load_agents(database, "here")
    for number in range(2):
        for saved, again in zip(trained, sessions.train_one((BASE, number))):
            assert np.array_equal(saved[number], again)
    assert len(results) == 2 * 2 * (len(script.KEPT) + 2)
    assert len({row[:3] for row in results}) == len(results)
    firms, _, prices, n_prices = sessions.tables(BASE)
    seen, state = [], int(trained.state[1])
    while state not in seen:  # play on until a state comes back
        seen.append(state)
        state = int(trained.best[1, 0, state]) * n_prices + int(trained.best[1, 1, state])
    loop = seen[seen.index(state) :]
    stored = {(number, firm, name): value for number, firm, name, value in results}
    assert stored[1, 2, "price"] == pytest.approx(prices[loop, 1].mean())
    assert stored[1, 2, "gain"] == pytest.approx(profit_gain(firms, prices)[loop].mean())
    assert stored[1, 2, "loop"] == len(loop)


def test_unusable_and_failed_markets_keep_no_agents(monkeypatch):
    status, agents, results, _ = script.train_market(BASE._replace(mu=-1.0), 2)
    assert status.startswith("rejected: ") and agents is None and results == []
    monkeypatch.setattr(sessions, "train_one", lambda job: (np.zeros((2, 225)), 0, 1, False))
    monkeypatch.setattr(sessions, "check_trained", lambda setting, trained: ["broken", "worse"])
    status, agents, results, _ = script.train_market(BASE, 2)
    assert status == "failed: broken; worse" and agents is None and results == []


def test_a_saved_market_can_be_read_by_others(database, tmp_path):
    script.save(database, "here", DETAILS, BASE, ("trained", b"agents", [(0, 1, "gain", 0.5)], 2.0), 2)
    other = connect(tmp_path / "test.db")
    query = "SELECT name, code, suburb, quarter, cost, outside_share, setting, status, seconds FROM markets"
    assert rows(other, query) == [
        ("here", sessions._code_version(), "PERTH", "2024Q1", 130, 0.2, json.dumps(BASE), "trained", 2)
    ]
    assert rows(other, "SELECT * FROM agents") == [("here", 2, b"agents")]
    assert rows(other, "SELECT * FROM results") == [("here", 0, 1, "gain", 0.5)]


def test_a_market_that_became_unusable_loses_its_old_agents(database):
    script.save(database, "here", DETAILS, BASE, ("trained", b"agents", [(0, 1, "gain", 0.5)], 2.0), 2)
    script.save(database, "here", DETAILS, None, ("rejected: made up", None, [], 0.0), 2)
    assert rows(database, "SELECT status FROM markets") == [("rejected: made up",)]
    assert rows(database, "SELECT * FROM agents") == rows(database, "SELECT * FROM results") == []


def test_run_trains_again_when_the_real_prices_changed(database, quick):
    script.run(database, markets(1), LATER, 2, 1)
    changed = [market("m0", BASE._replace(stream=7))]
    assert script.run(database, changed, LATER, 2, 1) == 1
    assert script.run(database, changed, LATER, 2, 1) == 0
    assert quick == [0, 7]


def test_a_save_stopped_halfway_stores_nothing(database):
    def stopped():
        yield 0, 1, "gain", 0.5
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        script.save(database, "here", DETAILS, BASE, ("trained", b"agents", stopped(), 2.0), 2)
    database.commit()  # would keep anything that was left waiting
    for table in ("markets", "agents", "results"):
        assert rows(database, f"SELECT * FROM {table}") == []


@pytest.fixture
def quick(monkeypatch):
    """Replace training, and return the settings that were trained."""
    trained = []

    def train(setting, count):
        trained.append(setting.stream)
        return "trained", b"agents", [(0, 1, "gain", 0.5)], 0.1

    monkeypatch.setattr(script, "train_market", train)
    monkeypatch.setattr(sessions, "background", ThreadPoolExecutor)
    return trained


def markets(number):
    return [market(f"m{n}", BASE._replace(stream=n)) for n in range(number)]


def test_run_skips_markets_that_this_code_has_done(database, quick, monkeypatch):
    assert script.run(database, markets(2), LATER, 2, 1) == 2
    assert script.run(database, markets(3), LATER, 2, 1) == 1
    assert quick == [0, 1, 2]
    monkeypatch.setattr(sessions, "_code_version", lambda: "changed")
    assert script.run(database, markets(3), LATER, 2, 1) == 3


def test_run_starts_nothing_after_the_stop_time(database, quick):
    assert script.run(database, markets(3), datetime.now(), 2, 1) == 0
    assert quick == [] and rows(database, "SELECT * FROM markets") == []


def test_run_finishes_what_it_started_and_then_stops(database, quick, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls):  # it is late as soon as one market is saved
            late = rows(database, "SELECT COUNT(*) FROM markets")[0][0] > 0
            return datetime(2024, 1, 1, 13 if late else 11)

    monkeypatch.setattr(script, "datetime", Clock)
    assert script.run(database, markets(5), datetime(2024, 1, 1, 12), 2, 1) == 2
    assert sorted(quick) == [0, 1]  # one running and one waiting per worker


def test_run_records_rejected_markets_without_training_them(database, quick):
    assert script.run(database, [market("no", None), *markets(1)], LATER, 2, 1) == 1
    assert rows(database, "SELECT name, status FROM markets ORDER BY name") == [
        ("m0", "trained"),
        ("no", "rejected: made up"),
    ]
    assert rows(database, "SELECT market FROM agents") == [("m0",)]


def test_run_trains_in_background_processes(database):
    assert script.run(database, markets(1), LATER, 2, 1) == 1
    assert load_agents(database, "m0").best.shape == (2, 2, 225)
    assert rows(database, "SELECT status FROM markets") == [("trained",)]
