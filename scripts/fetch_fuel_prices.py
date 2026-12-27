"""Download real fuel prices: every station in Western Australia, every day.

Run from the project folder: python scripts/fetch_fuel_prices.py --since 2022

By law, every fuel station in the state reports its price for the next day to
FuelWatch, a government service. It publishes them, with the daily wholesale
("terminal gate") prices, at https://www.fuelwatch.wa.gov.au under a Creative
Commons Attribution licence. Prices are in Australian cents per litre.

Files go to data/raw/, compressed. The current month and year are downloaded
again on every run, because they still grow. A past month or year is downloaded
again only if the copy here is from before it ended.
"""

import argparse
import gzip
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from http.client import HTTPException
from pathlib import Path

SOURCE = "https://warsydprdstafuelwatch.blob.core.windows.net/historical-reports"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def unfinished(name, end, today):
    """Say whether a file whose last day is `end` has to be downloaded (again)."""
    path = RAW / f"{name}.gz"
    if end >= today or not path.exists():
        return True
    # One day extra, because Western Australia is in another time zone.
    return date.fromtimestamp(path.stat().st_mtime) <= end + timedelta(days=1)


def files_since(year, today):
    """Return (name, wanted) for every file from January of `year`."""
    files = []
    for y in range(year, today.year + 1):
        files.append((f"FuelWatchWholesale-{y}.csv", date(y, 12, 31)))
        for month in range(1, 13 if y < today.year else today.month + 1):
            next_month = date(y + month // 12, month % 12 + 1, 1)
            files.append((f"FuelWatchRetail-{month:02d}-{y}.csv", next_month - timedelta(days=1)))
    return [(name, unfinished(name, end, today)) for name, end in files]


def fetch(job):
    """Download one file if it is wanted. Return what happened."""
    name, wanted = job
    path = RAW / f"{name}.gz"
    if path.exists() and not wanted:
        return "kept"
    try:
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=120) as reply:
            content = reply.read()
    except (OSError, HTTPException) as error:  # no connection, or it broke off
        return f"{name} failed: {error}"
    if not content[:12].upper().startswith(b"PUBLISH_DATE") or content.count(b"\n") < 2:
        return f"{name} failed: no prices in it"
    partial = path.with_suffix(".tmp")
    partial.write_bytes(gzip.compress(content, compresslevel=6))
    partial.replace(path)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description="Download fuel prices from FuelWatch.")
    parser.add_argument("--since", type=int, default=2022, help="first year, from 2002")
    options = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = files_since(options.since, date.today())
    with ThreadPoolExecutor(3) as pool:  # only a few at a time, to be polite
        outcomes = list(pool.map(fetch, jobs))
    for outcome in ("downloaded", "kept"):
        print(outcome, outcomes.count(outcome))
    failed = [outcome for outcome in outcomes if outcome not in ("downloaded", "kept")]
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
