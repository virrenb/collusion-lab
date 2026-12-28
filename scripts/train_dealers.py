"""Train agents that choose half-spreads, and run the collusion tests on them.

Run from the project folder: python scripts/train_dealers.py

The markets are made up and differ only in how much of the spread dealers lose
to informed traders (see dealer_sessions.py). Always read the profit gain next
to extra_cartel_profit: with a high loss there is little left to gain together.

Everything goes into data/dealers.db. Finished markets are skipped, and markets
that fail the checks are kept with the reason. It works at low priority.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from train_on_real_markets import train_market

from collusion_lab import sessions as training
from collusion_lab.database import connect
from collusion_lab.dealer_sessions import code_version, setting_for_loss

DATA = Path(__file__).resolve().parents[1] / "data"
LOSSES = (0, 0.25, 0.5, 0.75)  # chosen before any run
DEALERS = (2, 3)
TABLES = """
CREATE TABLE IF NOT EXISTS dealer_markets (
    name TEXT PRIMARY KEY, code TEXT, dealers INTEGER, loss REAL, setting TEXT,
    competitive REAL, cartel REAL, extra_cartel_profit REAL,
    sessions INTEGER, status TEXT, finished TEXT, seconds REAL);
"""


def dealer_markets():
    """Yield (name, loss, setting) for every market. Each has its own random numbers."""
    for n_firms in DEALERS:
        for loss in LOSSES:
            stream = 1000 * n_firms + round(100 * loss)
            yield f"dealers/{n_firms}/{loss}", loss, setting_for_loss(n_firms, loss, stream)


def benchmarks(setting):
    """Return the competitive and cartel half-spreads, and what a cartel adds to profits."""
    dealers = setting.tables()[0]
    competitive, cartel = dealers.nash_prices(), dealers.monopoly_prices()
    extra = dealers.profits(cartel).sum() / dealers.profits(competitive).sum() - 1
    return float(competitive[0]), float(cartel[0]), float(extra)


def save(database, name, loss, setting, outcome, count):
    """Store one finished market in a single step, so a stop can't leave half of it."""
    status, agents, results, seconds = outcome
    with database:
        for table in ("agents", "results"):  # left over from an earlier version of this market
            database.execute(f"DELETE FROM {table} WHERE market = ?", (name,))
        database.execute(
            "INSERT OR REPLACE INTO dealer_markets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (name, code_version(), setting.n_firms, loss, json.dumps(setting), *benchmarks(setting),
             count, status, datetime.now().isoformat(timespec="seconds"), seconds),
        )  # fmt: skip
        if agents is not None:
            database.execute("INSERT INTO agents VALUES (?, ?, ?)", (name, count, agents))
            rows = ((name, *row) for row in results)
            database.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?)", rows)


def run(database, markets, count, workers):
    """Train the markets that aren't done yet. Return {name: status} for those."""
    database.executescript(TABLES)
    query = "SELECT name, code, setting, sessions FROM dealer_markets"
    done = set(database.execute(query))
    todo = [m for m in markets if (m[0], code_version(), json.dumps(m[2]), count) not in done]
    statuses = {}
    with training.background(workers) as pool:
        jobs = [(market, pool.submit(train_market, market[2], count)) for market in todo]
        for (name, loss, setting), job in jobs:
            outcome = job.result()
            save(database, name, loss, setting, outcome, count)
            statuses[name] = outcome[0]
            print(f"{datetime.now():%H:%M} {name}: {outcome[0]} ({outcome[3]:.0f} s)", flush=True)
    return statuses


def main():
    parser = argparse.ArgumentParser(description="Train agents in made-up dealer markets.")
    parser.add_argument("--sessions", type=int, default=100, help="sessions per market")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    options = parser.parse_args()
    if min(options.sessions, options.workers) < 1:
        parser.error("need at least 1 session and 1 worker")
    statuses = run(connect(DATA / "dealers.db"), dealer_markets(), options.sessions, options.workers)
    print(f"{len(statuses)} markets finished in this run")


if __name__ == "__main__":
    main()
