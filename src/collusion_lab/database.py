"""One SQLite file that keeps the real prices, their cycles and every trained agent.

SQLite is part of Python and needs no server. Open data/market.db with any
SQLite viewer, or read a table with pandas:

    pd.read_sql("SELECT * FROM firm_cycles", connect("data/market.db"))
"""

import io
import sqlite3
from pathlib import Path

import numpy as np

from collusion_lab.sessions import Trained

TABLES = """
CREATE TABLE IF NOT EXISTS stations (
    id INTEGER PRIMARY KEY, name TEXT, address TEXT, suburb TEXT, postcode TEXT,
    region TEXT, UNIQUE (name, address));
CREATE TABLE IF NOT EXISTS prices (
    station INTEGER, product TEXT, day TEXT, cents REAL, brand TEXT,
    PRIMARY KEY (station, product, day)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS wholesale (
    terminal TEXT, location TEXT, product TEXT, day TEXT, cents REAL,
    PRIMARY KEY (terminal, product, day)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS loaded (file TEXT PRIMARY KEY, bytes INTEGER, prices INTEGER);
CREATE TABLE IF NOT EXISTS cycles (
    station INTEGER, brand TEXT, region TEXT, start TEXT, days INTEGER,
    jump REAL, fall REAL, peak REAL, last REAL, PRIMARY KEY (station, start)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS markets (
    name TEXT PRIMARY KEY, code TEXT, suburb TEXT, quarter TEXT, firms TEXT, prices TEXT,
    cost REAL, outside_share REAL, setting TEXT, status TEXT, finished TEXT, seconds REAL);
CREATE TABLE IF NOT EXISTS agents (market TEXT PRIMARY KEY, sessions INTEGER, saved BLOB);
CREATE TABLE IF NOT EXISTS results (
    market TEXT, session INTEGER, firm INTEGER, measure TEXT, value REAL,
    PRIMARY KEY (market, session, firm, measure)) WITHOUT ROWID;
"""


def connect(path):
    """Open the database, and create it and its tables if they aren't there."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path, timeout=60)
    database.execute("PRAGMA journal_mode = WAL")  # lets you read while training writes
    database.executescript(TABLES)
    return database


def pack(trained):
    """Turn trained agents into bytes for the `agents` table."""
    file = io.BytesIO()
    np.savez_compressed(file, **trained._asdict())
    return file.getvalue()


def load_agents(database, market):
    """Return the trained agents of one market."""
    row = database.execute("SELECT saved FROM agents WHERE market = ?", (market,)).fetchone()
    if row is None:
        raise KeyError(f"no agents were trained for {market}")
    with np.load(io.BytesIO(row[0])) as saved:
        return Trained(**saved)
