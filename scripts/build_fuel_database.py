"""Put the downloaded fuel prices in data/market.db and measure every price cycle.

Run from the project folder, after fetch_fuel_prices.py:
python scripts/build_fuel_database.py

Files that are already in the database are skipped, unless they have grown.

Tables made here:
stations     every fuel station
prices       its price for each fuel and day, with the brand it had that day
wholesale    what fuel cost at each terminal
cycles       every complete price cycle of regular petrol, per station
firm_cycles  the cycles of each firm (brand), per region and year
"""

from pathlib import Path

import pandas as pd

from collusion_lab.database import connect
from collusion_lab.fuel import JUMP, find_cycles, read_prices

DATA = Path(__file__).resolve().parents[1] / "data"
PRODUCTS = ("ULP", "PULP", "98 RON", "Diesel", "Brand Diesel")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_file(database, path):
    """Add one file. Return how many prices it had, or None if nothing changed."""
    size = path.stat().st_size
    if database.execute("SELECT 1 FROM loaded WHERE file = ? AND bytes = ?", (path.name, size)).fetchone():
        return None
    table = read_prices(path)
    day = table["day"].dt.strftime("%Y-%m-%d")
    if "Wholesale" in path.name:
        rows = zip(table["TERMINAL_GATE"], table["LOCATION"], table["PRODUCT"], day, table["cents"])
        database.executemany("INSERT OR REPLACE INTO wholesale VALUES (?, ?, ?, ?, ?)", rows)
    else:
        table = table[table["PRODUCT_DESCRIPTION"].isin(PRODUCTS)]
        table = table.fillna({"ADDRESS": "", "BRAND_DESCRIPTION": "Unknown"})
        key = ["TRADING_NAME", "ADDRESS"]
        places = table.drop_duplicates(key)[[*key, "LOCATION", "POSTCODE", "REGION_DESCRIPTION"]]
        database.executemany(
            "INSERT OR IGNORE INTO stations (name, address, suburb, postcode, region)"
            " VALUES (?, ?, ?, ?, ?)",
            places.itertuples(index=False, name=None),
        )
        ids = {(name, address): i for i, name, address in database.execute("SELECT id, name, address FROM stations")}
        station = [ids[pair] for pair in zip(table["TRADING_NAME"], table["ADDRESS"])]
        rows = zip(station, table["PRODUCT_DESCRIPTION"], table["day"].dt.strftime("%Y-%m-%d"),
                   table["cents"], table["BRAND_DESCRIPTION"])  # fmt: skip
        database.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?)", rows)
    database.execute("INSERT OR REPLACE INTO loaded VALUES (?, ?, ?)", (path.name, size, len(table)))
    database.commit()
    return len(table)


def measure_cycles(database):
    """Fill the `cycles` table for regular petrol. A cycle belongs to its first day's brand."""
    prices = pd.read_sql(
        "SELECT station, day, cents, brand, region FROM prices JOIN stations ON station = id"
        " WHERE product = 'ULP' ORDER BY station, day",
        database,
        parse_dates=["day"],
    )
    parts = []
    for station, table in prices.groupby("station"):
        table = table.set_index("day")
        found = find_cycles(table["cents"])
        if len(found):
            found.insert(0, "station", station)
            found.insert(1, "brand", table["brand"].loc[found["start"]].to_numpy())
            found.insert(2, "region", table["region"].iloc[0])
            parts.append(found)
    if not parts:
        raise ValueError("no station has a complete price cycle")
    cycles = pd.concat(parts, ignore_index=True)
    rows = cycles.assign(start=cycles["start"].dt.strftime("%Y-%m-%d")).itertuples(index=False, name=None)
    with database:
        database.execute("DELETE FROM cycles")
        database.executemany("INSERT INTO cycles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return prices, cycles


def summarize_firms(prices, cycles):
    """Return one row per firm, region and year.

    cycling: share of the firm's stations with at least 10 cycles that year
    jump_day: the weekday on which most of its jumps start, and jump_day_share
        how many of them do. Chance alone gives a bit over 1 in 7, and more for
        firms with few cycles (about 1 in 3 with 10 cycles).
    """
    prices = prices.assign(year=prices["day"].dt.year)
    keys = ["brand", "region", "year"]
    firms = prices.groupby(keys).agg(stations=("station", "nunique"), price=("cents", "mean"))
    cycles = cycles.assign(year=cycles["start"].dt.year, weekday=cycles["start"].dt.day_of_week)
    groups = cycles.groupby(keys)
    firms["cycles"] = groups.size()
    firms["days"] = groups["days"].median()
    firms["jump"] = groups["jump"].median()
    firms["fall"] = groups["fall"].median()
    counts = cycles.groupby([*keys, "weekday"]).size().unstack(fill_value=0)
    firms["jump_day"] = counts.idxmax(axis=1).map(lambda number: DAYS[number])
    firms["jump_day_share"] = counts.max(axis=1) / counts.sum(axis=1)
    busy = cycles.groupby([*keys, "station"]).size() >= 10
    firms["cycling"] = busy.groupby(keys).sum() / firms["stations"]
    return firms.fillna({"cycles": 0, "cycling": 0}).reset_index()


def main():
    database = connect(DATA / "market.db")
    files = sorted((DATA / "raw").glob("FuelWatch*.csv.gz"))
    if not files:
        raise SystemExit("no files in data/raw/: run scripts/fetch_fuel_prices.py first")
    added = [count for count in (load_file(database, path) for path in files) if count is not None]
    print(f"{len(added)} new or changed files, {sum(added):,} prices")
    prices, cycles = measure_cycles(database)
    summarize_firms(prices, cycles).to_sql("firm_cycles", database, if_exists="replace", index=False)
    print(
        f"{prices['station'].nunique()} stations of {prices['brand'].nunique()} firms,"
        f" {prices['day'].min():%Y-%m-%d} to {prices['day'].max():%Y-%m-%d}"
    )
    print(f"{len(cycles):,} complete cycles (a rise of {JUMP:g} cents or more in a day starts one)")


if __name__ == "__main__":
    main()
