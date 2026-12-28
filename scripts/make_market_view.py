"""Build a web page that shows the real markets while agents are trained in them.

Run from the project folder, next to train_on_real_markets.py:
python scripts/make_market_view.py --until 23:59
Then open results/market_view/index.html in a browser. It needs no internet.

Every few seconds this looks for newly trained markets in data/market.db and
data/finance.db and writes them where the page finds them. It only reads the
databases. The page shows two different things, and keeps them apart:

real data: the stations' daily prices, or the trading firms' monthly reports
trained agents: a replay of the first sessions of that market, not the best ones

The map shows every combination of prices and where the agents' strategies lead.
Press F for a full-screen show, in which price cuts happen by themselves.

The agents were given a market built from averages of the real data. They never
saw the daily prices, so the two pictures aren't supposed to look the same.
"""

import argparse
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from collusion_lab.database import connect, load_agents
from collusion_lab.dealers import DEALERS
from collusion_lab.fuel import PERTH_TERMINALS
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import loop_from, next_states
from collusion_lab.sessions import Setting, tables

PROJECT = Path(__file__).resolve().parents[1]
FILES = {"fuel": "market.db", "finance": "finance.db"}
TEMPLATE = Path(__file__).with_name("market_view.html")
NEWEST = 30  # markets of each industry on the page
PINNED = ("SPY", "VOO", "IVV")  # the S&P 500 funds are always on the page
SESSIONS = 3  # sessions of each market on the page
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def real_fuel(database, place, quarter, brands, averages):
    """Return the daily prices behind a fuel market, chosen as in fuel_markets()."""
    period = pd.Period(quarter, freq="Q")
    limits = (f"{period.start_time:%Y-%m-%d}", f"{period.end_time:%Y-%m-%d}")
    marks = ",".join("?" * len(PERTH_TERMINALS))
    cost = pd.read_sql(
        f"SELECT day, AVG(cents) AS cost FROM wholesale WHERE product = 'ULP'"
        f" AND location IN ({marks}) AND day BETWEEN ? AND ? GROUP BY day",
        database,
        params=(*PERTH_TERMINALS, *limits),
    ).set_index("day")["cost"]
    prices = pd.read_sql(
        "SELECT station, brand, day, cents FROM stations JOIN prices ON station = id"
        " WHERE product = 'ULP' AND region = 'Metro' AND suburb = ? AND day BETWEEN ? AND ?",
        database,
        params=(place, *limits),
    )
    prices = prices[prices["day"].isin(cost.index)]
    daily = {}
    for brand in brands:
        own = prices[prices["brand"] == brand]
        days = own.groupby("station")["day"].nunique()
        station = days[days == days.max()].index.min()
        daily[brand] = own[own["station"] == station].set_index("day")["cents"]
    table = pd.DataFrame(daily).sort_index()
    means = table.dropna().mean()
    if any(abs(means[brand] - average) > 0.01 for brand, average in zip(brands, averages)):
        raise ValueError(f"the prices found for {place} {quarter} are not those it was trained on")
    return {
        "days": table.index.tolist(),
        "prices": [[None if pd.isna(x) else x for x in table[brand]] for brand in brands],
        "cost": cost[table.index].round(1).tolist(),
    }


def real_finance(database, symbol, month, names):
    """Return what the trading firms reported for one stock and month."""
    codes = {name: code for code, name in DEALERS.items()}
    rows = []
    for name in names:
        shares, spread, margin = database.execute(
            "SELECT own_shares, price, margin FROM dealer_months WHERE dealer = ? AND month = ? AND symbol = ?",
            (codes[name], month, symbol),
        ).fetchone()
        rows.append({"shares": round(shares), "spread": round(spread, 3), "margin": round(margin, 3)})
    total = sum(row["shares"] for row in rows)
    for row in rows:
        row["share"] = row["shares"] / total
    return {"reports": rows}


def file_name(name):
    return re.sub(r"[^A-Za-z0-9.]+", "-", name) + ".js"


def market_data(database, industry, name):
    """Return everything the page needs to show one trained market."""
    place, period, firms, averages, outside, setting = database.execute(
        "SELECT suburb, quarter, firms, prices, outside_share, setting FROM markets WHERE name = ?", (name,)
    ).fetchone()
    firms, averages = json.loads(firms), json.loads(averages)
    market, _, prices, n_prices = tables.__wrapped__(Setting(*json.loads(setting)))  # not kept in memory
    trained = load_agents(database, name)
    gains = [
        value
        for (value,) in database.execute(
            "SELECT value FROM results WHERE market = ? AND measure = 'gain' AND firm = 1 ORDER BY session", (name,)
        )
    ]
    sessions = []
    for best, state, gain in list(zip(trained.best, trained.state, gains))[:SESSIONS]:
        start = loop_from(next_states(best, n_prices), int(state))[0]
        # One letter per state: a is the lowest price on the firm's menu.
        strategies = ["".join(LETTERS[choice] for choice in firm) for firm in best]
        sessions.append({"best": strategies, "start": int(start), "gain": gain})
    real = real_fuel(database, place, period, firms, averages) if industry == "fuel" else (
        real_finance(database, place, period, firms))  # fmt: skip
    return {
        "name": name,
        "industry": industry,
        "place": place,
        "period": period,
        "outside": outside,
        "firms": firms,
        "menus": [sorted(set(prices[:, firm].tolist())) for firm in range(len(firms))],
        "nash": market.nash_prices().tolist(),
        "cartel": market.monopoly_prices().tolist(),
        "gains": gains,  # of every session, also those not on the page
        "profit": profit_gain(market, prices).round(3).tolist(),  # one value per state
        "sessions": sessions,
        "real": real,
    }


def write(path, function, data):
    """Write a script that hands `data` to a function of the page, in one step."""
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(f"{function}({json.dumps(data)});", encoding="utf-8")
    unfinished.replace(path)


def update(databases, folder, now):
    """Write what changed since the last time. Return the page's status."""
    folder.joinpath("markets").mkdir(parents=True, exist_ok=True)
    status, wanted = {"updated": now.isoformat(timespec="seconds"), "industries": {}}, set()
    hour_ago = (now - timedelta(hours=1)).isoformat(timespec="seconds")
    for industry, database in databases.items():
        trained, sessions, agents, recent = database.execute(
            "SELECT COUNT(*), COALESCE(SUM(sessions), 0), COALESCE(SUM(sessions * json_array_length(firms)), 0),"
            " COALESCE(SUM(finished > ?), 0) FROM markets JOIN agents ON market = name WHERE status = 'trained'",
            (hour_ago,),
        ).fetchone()
        newest = database.execute(
            "SELECT name, suburb, quarter, finished, (SELECT AVG(value) FROM results"
            " WHERE market = name AND measure = 'gain') FROM markets WHERE status = 'trained'"
            " ORDER BY finished DESC, name LIMIT ?",
            (NEWEST,),
        ).fetchall()
        pinned = []
        for place in PINNED:
            pinned += database.execute(
                "SELECT name, suburb, quarter, finished, (SELECT AVG(value) FROM results"
                " WHERE market = name AND measure = 'gain') FROM markets WHERE status = 'trained'"
                " AND suburb = ? ORDER BY quarter DESC, name LIMIT 1",
                (place,),
            ).fetchall()
        markets = []
        for name, place, period, finished, gain in pinned + newest:
            path = folder / "markets" / file_name(name)
            wanted.add(path)
            if not path.exists() or datetime.fromtimestamp(path.stat().st_mtime) < datetime.fromisoformat(finished):
                write(path, "onMarket", market_data(database, industry, name))
            markets.append(
                {"file": path.name, "name": name, "place": place, "period": period, "finished": finished, "gain": gain}
            )
        status["industries"][industry] = {
            "trained": trained, "sessions": sessions, "agents": agents, "recent": recent,
            "pinned": markets[: len(pinned)], "markets": markets[len(pinned) :],
        }  # fmt: skip
    write(folder / "status.js", "onStatus", status)
    for path in folder.joinpath("markets").glob("*.js"):  # made by this script and no longer listed
        if path not in wanted:
            path.unlink()
    return status


def main():
    parser = argparse.ArgumentParser(description="Show the real markets while agents are trained.")
    parser.add_argument("--until", help="keep updating until this time today, such as 23:59 (default: update once)")
    parser.add_argument("--every", type=float, default=10, help="seconds between updates")
    options = parser.parse_args()
    databases = {name: connect(PROJECT / "data" / file) for name, file in FILES.items()}
    folder = PROJECT / "results" / "market_view"
    update(databases, folder, datetime.now())
    (folder / "index.html").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Open {folder / 'index.html'}", flush=True)
    if options.until:
        stop_at = datetime.combine(datetime.now().date(), datetime.strptime(options.until, "%H:%M").time())
        while datetime.now() < stop_at:
            time.sleep(options.every)
            update(databases, folder, datetime.now())


if __name__ == "__main__":
    main()
