"""Put the trading firms' reports in data/finance.db and test the model's market shares.

Run from the project folder, after fetch_trading_firms.py:
python scripts/build_finance_database.py

Files that are already in the database are skipped, unless their size changed.

Tables made here:
dealers        the reporter code and name of every firm
dealer_months  one row per firm, stock and month. Spreads are in basis points of
               the stock price. See src/collusion_lab/dealers.py for each column.
               share is the firm's part of the shares that all firms in this
               table filled. Citadel and Jane Street are not in it, so it is not
               a share of the whole market.
"""

from collections import Counter
from pathlib import Path

import pandas as pd

from collusion_lab.database import connect
from collusion_lab.dealers import COLUMNS, DEALERS, MIN_ORDERS, compare_shares, dealer_markets, read_report

DATA = Path(__file__).resolve().parents[1] / "data"
OUTSIDE_SHARE = 0.2  # the first value that train_on_real_markets.py uses
TABLES = """
CREATE TABLE IF NOT EXISTS dealers (code TEXT PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS dealer_months (
    dealer TEXT, month TEXT, symbol TEXT, orders INTEGER, shares REAL, own_shares REAL,
    stock_price REAL, price REAL, cost REAL, margin REAL, margin_15s REAL, share REAL,
    PRIMARY KEY (dealer, month, symbol)) WITHOUT ROWID;
"""


def load_file(database, path):
    """Add one report. Return how many stocks it had, or None if nothing changed."""
    size = path.stat().st_size
    if database.execute("SELECT 1 FROM loaded WHERE file = ? AND bytes = ?", (path.name, size)).fetchone():
        return None
    table = read_report(path)
    dealer, month = table.loc[0, ["dealer", "month"]]
    if dealer not in DEALERS:
        raise ValueError(f"{path.name} is from {dealer}, which is not in DEALERS")
    with database:  # all or nothing
        database.execute("DELETE FROM dealer_months WHERE dealer = ? AND month = ?", (dealer, month))
        database.executemany(
            f"INSERT INTO dealer_months ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
            table.itertuples(index=False, name=None),
        )
        database.execute("INSERT OR REPLACE INTO loaded VALUES (?, ?, ?)", (path.name, size, len(table)))
    return len(table)


def fill_shares(database):
    """Work out each firm's real share of every stock and month."""
    with database:
        database.execute(
            "UPDATE dealer_months SET share = dealer_months.shares / total.shares FROM"
            " (SELECT month, symbol, SUM(shares) AS shares FROM dealer_months GROUP BY month, symbol) AS total"
            " WHERE total.month = dealer_months.month AND total.symbol = dealer_months.symbol"
        )


def show_firms(database):
    """Print one row per firm and month, over the stocks with enough orders."""
    table = pd.read_sql("SELECT * FROM dealer_months", database)
    table["own"] = table["own_shares"] / table["shares"]
    columns = {"price": "price", "cost": "cost", "margin": "margin", "own": "filled_itself"}
    groups = table[table["orders"] >= MIN_ORDERS].groupby(["month", "dealer"])
    summary = groups[list(columns)].median().rename(columns=columns)
    summary.insert(0, "stocks", table.groupby(["month", "dealer"]).size())
    summary.insert(1, "enough_orders", groups.size())
    print(f"Median stock with {MIN_ORDERS:,} orders or more, spreads in basis points:")
    print(summary.round(2).to_string())


def show_fit(shares):
    """Print how close the model's market shares are to the real ones.

    The first correlation flatters the model: shares are larger in markets of 2
    firms than of 3, whatever the margins. The one within markets doesn't.
    """
    groups = shares.groupby("market")
    inside = shares[["predicted", "real"]] - groups[["predicted", "real"]].transform("mean")
    equal = 1 / groups["firm"].transform("size")
    order = groups["predicted"].rank(ascending=False) == groups["real"].rank(ascending=False)
    print(f"\nPredicted against real market shares, {groups.ngroups:,} markets:")
    print(f"correlation {shares['predicted'].corr(shares['real']):.3f}")
    print(f"correlation if we guessed equal shares {equal.corr(shares['real']):.3f}")
    print(f"correlation within markets {inside['predicted'].corr(inside['real']):.3f}")
    print(f"average error {(shares['predicted'] - shares['real']).abs().mean():.3f}")
    print(f"average error if we guessed equal shares {(equal - shares['real']).abs().mean():.3f}")
    print(f"markets with all firms in the right order {order.groupby(shares['market']).all().mean():.1%}")


def main():
    database = connect(DATA / "finance.db")
    database.executescript(TABLES)
    with database:
        database.executemany("INSERT OR REPLACE INTO dealers VALUES (?, ?)", DEALERS.items())
    files = sorted((DATA / "raw_finance").glob("*.zip"))
    if not files:
        raise SystemExit("no files in data/raw_finance/: run scripts/fetch_trading_firms.py first")
    added = [count for count in (load_file(database, path) for path in files) if count is not None]
    fill_shares(database)
    print(f"{len(added)} new or changed files\n")
    show_firms(database)
    markets = list(dealer_markets(database, OUTSIDE_SHARE))
    print(f"\n{len(markets):,} markets of 2 or 3 firms:")
    for status, count in Counter(details.get("status", "usable") for _, details, _ in markets).most_common():
        print(f"{count:6,} {status}")
    show_fit(compare_shares(database, markets))


if __name__ == "__main__":
    main()
