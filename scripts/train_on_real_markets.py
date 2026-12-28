"""Train agents in markets built from real data, until a set time.

Run from the project folder:
python scripts/train_on_real_markets.py fuel --until 23:59
python scripts/train_on_real_markets.py finance --until 23:59

Each market is a real group of competitors in one period: the petrol stations of
a suburb (see fuel_markets below), or the trading firms that fill orders for a
stock (see share_markets in dealers.py). Real data decide how much the firms
differ. The agents still learn by playing against each other: a file of
past prices can't answer when an agent tries a new one.

Every market gets --sessions independent sessions. The supervisor's checks in
sessions.py run before and after training, the collusion tests run on every
session, and everything goes into data/market.db or data/finance.db: the market, the trained agents
and the test results. Markets already there are skipped, so you can stop at any
time with Ctrl+C and continue later. It works at low priority.
"""

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, wait
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from run_collusion_tests import measure

from collusion_lab import sessions as training
from collusion_lab.database import connect, pack
from collusion_lab.dealers import share_markets
from collusion_lab.fuel import PERTH_TERMINALS, calibrate, stream_for
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import loop_from, next_states

DATA = Path(__file__).resolve().parents[1] / "data"
KEPT = ("cut_push", "cut_before", "cut_after", "cut_simple", "cut_loses", "cut_length",
        "fixed_push", "fixed_before", "fixed_after", "fixed_simple", "rise_push", "rise_before",
        "rise_after", "rise_simple", "one_change", "full_plan", "best_reply", "loop")  # fmt: skip


def fuel_markets(database, outside_share, max_firms=3, coverage=0.8):
    """Yield (name, details, setting or None) for every Perth suburb and quarter, newest first.

    The firms are the suburb's brands. Each is represented by its station with
    the most prices. The brands with the most stations come first, and ties go
    by alphabet. Prices and costs are averaged over the days on which all the
    chosen stations have a price, so that they can be compared.

    Two brands can belong to one company; the data don't say.
    """
    marks = ",".join("?" * len(PERTH_TERMINALS))
    cost = pd.read_sql(
        f"SELECT day, AVG(cents) AS cost FROM wholesale WHERE product = 'ULP'"
        f" AND location IN ({marks}) GROUP BY day",
        database,
        params=PERTH_TERMINALS,
    )
    prices = pd.read_sql(
        "SELECT station, suburb, brand, day, cents FROM prices JOIN stations ON station = id"
        " WHERE product = 'ULP' AND region = 'Metro'",
        database,
    ).merge(cost, on="day")
    prices["quarter"] = pd.PeriodIndex(prices["day"], freq="Q").astype(str)
    days = prices.groupby("quarter")["day"].nunique()
    stations = (
        prices.groupby(["quarter", "suburb", "brand", "station"])
        .agg(days=("day", "nunique"))
        .reset_index()
    )
    stations = stations[stations["days"] >= coverage * stations["quarter"].map(days)]
    cost = cost.set_index("day")["cost"]
    daily = dict(list(prices.groupby(["quarter", "brand", "station"])[["day", "cents"]]))
    for quarter in sorted(stations["quarter"].unique(), reverse=True):
        for suburb, group in stations[stations["quarter"] == quarter].groupby("suburb"):
            size = group.groupby("brand")["station"].transform("size")
            group = group.assign(size=size).sort_values(
                ["size", "brand", "days", "station"], ascending=[False, True, False, True]
            )
            chosen = group.drop_duplicates("brand").head(max_firms)
            if len(chosen) < 2:
                continue
            firms = zip(chosen["brand"], chosen["station"])
            series = [daily[quarter, *firm].set_index("day")["cents"] for firm in firms]
            shared = pd.concat(series, axis=1, join="inner")
            if shared.empty:
                continue
            average = shared.mean().to_numpy()
            name = f"fuel/{quarter}/{suburb}/{outside_share}"
            details = {
                "suburb": suburb,
                "quarter": quarter,
                "firms": json.dumps(chosen["brand"].tolist()),
                "prices": json.dumps(average.round(3).tolist()),
                "cost": float(cost[shared.index].mean()),
                "outside_share": outside_share,
            }
            try:
                setting = calibrate(average, details["cost"], outside_share, stream_for(name))
            except ValueError as error:
                details["status"] = f"rejected: {error}"
                setting = None
            yield name, details, setting


def train_market(setting, count):
    """Train, check and test one market. Runs in a worker process."""
    start = time.perf_counter()
    training.tables.cache_clear()  # thousands of markets would fill the memory
    if problems := training.check_setting(setting):
        return "rejected: " + "; ".join(problems), None, [], time.perf_counter() - start
    rows = [training.train_any(setting, number) for number in range(count)]
    trained = training.Trained(*(np.array(column) for column in zip(*rows)))
    if problems := training.check_trained(setting, trained):
        return "failed: " + "; ".join(problems), None, [], time.perf_counter() - start
    market, _, prices, n_prices = training.tables_of(setting)
    gain = profit_gain(market, prices)
    results = []
    for number in range(count):
        cycle = loop_from(next_states(trained.best[number], n_prices), int(trained.state[number]))
        for row in measure((setting, number, trained.best[number], trained.state[number])):
            firm = row["firm"]
            results += [(number, firm, name, float(row[name])) for name in KEPT]
            results.append((number, firm, "gain", float(gain[cycle].mean())))
            results.append((number, firm, "price", float(prices[cycle, firm - 1].mean())))
    return "trained", pack(trained), results, time.perf_counter() - start


def save(database, name, details, setting, outcome, count):
    """Store one finished market in a single step, so a stop can't leave half of it."""
    status, agents, results, seconds = outcome
    columns = ("suburb", "quarter", "firms", "prices", "cost", "outside_share")
    with database:
        for table in ("agents", "results"):  # left over from an earlier version of this market
            database.execute(f"DELETE FROM {table} WHERE market = ?", (name,))
        database.execute(
            "INSERT OR REPLACE INTO markets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (name, training._code_version(), *(details[c] for c in columns),
             json.dumps(setting), status, datetime.now().isoformat(timespec="seconds"), seconds),
        )  # fmt: skip
        if agents is not None:
            database.execute("INSERT OR REPLACE INTO agents VALUES (?, ?, ?)", (name, count, agents))
            rows = [(name, *row) for row in results]
            database.executemany("INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?)", rows)


def run(database, markets, stop_at, count, workers):
    """Train markets until they run out or it is `stop_at`. Return how many finished."""
    code = training._code_version()
    done = set(database.execute("SELECT name, setting FROM markets WHERE code = ?", (code,)))
    # A market whose prices or costs changed has another setting, so it is trained again.
    markets = (market for market in markets if (market[0], json.dumps(market[2])) not in done)
    running, finished, more = {}, 0, True
    with training.background(workers) as pool:
        while more or running:
            more = more and datetime.now() < stop_at
            while more and len(running) < 2 * workers:
                market = next(markets, None)
                if market is None:
                    more = False
                elif market[2] is None:
                    save(database, *market, (market[1]["status"], None, [], 0.0), count)
                else:
                    running[pool.submit(train_market, market[2], count)] = market
            ready, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
            for future in ready:
                market, outcome = running.pop(future), future.result()
                save(database, *market, outcome, count)
                finished += 1
                if outcome[0] != "trained" or finished % 25 == 0:
                    now = datetime.now().strftime("%H:%M")
                    print(f"{now} {finished} markets done, last: {market[0]} {outcome[0]}", flush=True)
    return finished


def main():
    parser = argparse.ArgumentParser(description="Train agents in markets built from real prices.")
    parser.add_argument("industry", choices=["fuel", "finance"])
    parser.add_argument("--until", default="23:59", help="time today to stop, such as 23:59")
    parser.add_argument("--sessions", type=int, default=20, help="sessions per market")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--outside", type=float, nargs="+", default=[0.2, 0.1, 0.3])
    options = parser.parse_args()
    clock = datetime.strptime(options.until, "%H:%M").time()
    stop_at = datetime.combine(datetime.now().date(), clock)
    file, find = {"fuel": ("market.db", fuel_markets), "finance": ("finance.db", share_markets)}[options.industry]
    database = connect(DATA / file)
    markets = (market for share in options.outside for market in find(database, share))
    finished = run(database, markets, stop_at, options.sessions, options.workers)
    print(f"stopped at {datetime.now():%H:%M} after {finished} markets")


if __name__ == "__main__":
    main()
