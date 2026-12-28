"""The page must show the real prices and the agents that were trained on them."""

import json
import os
from datetime import datetime, timedelta

import make_market_view as view
import numpy as np
import pytest
import train_on_real_markets as training

from collusion_lab.database import connect, load_agents
from collusion_lab.qlearning import loop_from, next_states
from collusion_lab.sessions import Setting, tables


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    """One suburb where BP has two stations and Vibe misses a day, trained twice."""
    data = connect(tmp_path_factory.mktemp("data") / "market.db")
    stations = [(1, "BP", 150, 9), (2, "BP", 160, 10), (3, "Vibe", 155, 9)]
    for number, brand, cents, days in stations:
        data.execute("INSERT INTO stations VALUES (?, ?, '', 'HERE', '6000', 'Metro')", (number, str(number)))
        for day in range(1, days + 1):
            row = (number, f"2024-01-{day:02d}", cents + day, brand)
            data.execute("INSERT INTO prices VALUES (?, 'ULP', ?, ?, ?)", row)
    for day in range(1, 11):
        data.execute("INSERT INTO wholesale VALUES ('a', 'KEWDALE', 'ULP', ?, 140)", (f"2024-01-{day:02d}",))
    [(name, details, setting)] = training.fuel_markets(data, 0.2)
    training.save(data, name, details, setting, training.train_market(setting, 2), 2)
    return data


NAME = "fuel/2024Q1/HERE/0.2"


def test_real_prices_are_those_of_the_stations_used_for_training(database):
    real = view.market_data(database, "fuel", NAME)["real"]
    assert real["days"] == [f"2024-01-{day:02d}" for day in range(1, 11)]
    assert real["prices"] == [[160 + day for day in range(1, 11)], [155 + day for day in range(1, 10)] + [None]]
    assert real["cost"] == [140] * 10


def test_prices_that_do_not_match_the_training_are_refused(database):
    with pytest.raises(ValueError, match="not those it was trained on"):
        view.real_fuel(database, "HERE", "2024Q1", ["BP", "Vibe"], [165, 150])


def test_the_page_gets_the_trained_strategies(database):
    page = view.market_data(database, "fuel", NAME)
    trained = load_agents(database, NAME)
    setting = Setting(*json.loads(database.execute("SELECT setting FROM markets").fetchone()[0]))
    _, _, prices, n_prices = tables.__wrapped__(setting)  # its lists can't be cached
    assert len(page["gains"]) == len(page["sessions"]) == 2
    for number, session in enumerate(page["sessions"]):
        loop = loop_from(next_states(trained.best[number], n_prices), session["start"])
        assert np.mean([page["profit"][state] for state in loop]) == pytest.approx(session["gain"], abs=0.001)
        best = np.array([[view.LETTERS.index(letter) for letter in firm] for firm in session["best"]])
        assert np.array_equal(best, trained.best[number])
        # The page works out prices from menu positions, firm 1 first.
        state = session["start"]
        assert [page["menus"][0][state // n_prices], page["menus"][1][state % n_prices]] == prices[state].tolist()


def test_update_counts_markets_and_removes_old_files(database, tmp_path):
    old = tmp_path / "markets" / "old.js"
    old.parent.mkdir()
    old.write_text("")
    status = view.update({"fuel": database}, tmp_path, datetime.now())
    fuel = status["industries"]["fuel"]
    assert (fuel["trained"], fuel["sessions"], fuel["agents"], fuel["recent"]) == (1, 2, 4, 1)
    assert fuel["markets"][0]["gain"] == pytest.approx(np.mean(view.market_data(database, "fuel", NAME)["gains"]))
    [path] = tmp_path.joinpath("markets").iterdir()
    assert path.name == fuel["markets"][0]["file"]
    assert path.read_text().startswith("onMarket(") and (tmp_path / "status.js").read_text().startswith("onStatus(")
    path.write_text("kept")
    view.update({"fuel": database}, tmp_path, datetime.now())
    assert path.read_text() == "kept"  # not written again
    before = (datetime.now() - timedelta(days=1)).timestamp()
    os.utime(path, (before, before))
    view.update({"fuel": database}, tmp_path, datetime.now())
    assert path.read_text() != "kept"  # trained again since then


def test_trading_firms_reports_are_shown_as_filed():
    from test_dealers import database as reports

    data = reports(("NITE", "F", 5000, 300, 5.0, 2.0), ("ETMM", "F", 5000, 100, 4.0, 3.0))
    rows = view.real_finance(data, "F", "2026-10", ["Virtu Americas", "G1 Execution Services"])["reports"]
    assert rows == [
        {"shares": 300, "spread": 5.0, "margin": 3.0, "share": 0.75},
        {"shares": 100, "spread": 4.0, "margin": 1.0, "share": 0.25},
    ]


def test_pinned_places_stay_on_the_page_with_their_latest_period(database, tmp_path, monkeypatch):
    monkeypatch.setattr(view, "NEWEST", 0)
    assert view.update({"fuel": database}, tmp_path, datetime.now())["industries"]["fuel"]["pinned"] == []
    assert list(tmp_path.joinpath("markets").iterdir()) == []
    monkeypatch.setattr(view, "PINNED", ("HERE", "NOWHERE"))
    [pinned] = view.update({"fuel": database}, tmp_path, datetime.now())["industries"]["fuel"]["pinned"]
    assert (pinned["name"], pinned["period"]) == (NAME, "2024Q1")
    assert (tmp_path / "markets" / pinned["file"]).exists()
    with database:
        columns = "code, suburb, '2023Q4', firms, prices, cost, outside_share, setting, status, finished, seconds"
        database.execute(f"INSERT INTO markets SELECT 'older', {columns} FROM markets")
    try:
        [pinned] = view.update({"fuel": database}, tmp_path, datetime.now())["industries"]["fuel"]["pinned"]
        assert pinned["name"] == NAME
    finally:
        with database:
            database.execute("DELETE FROM markets WHERE name = 'older'")
