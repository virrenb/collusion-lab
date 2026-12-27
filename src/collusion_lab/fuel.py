"""Real fuel prices: measure their cycles, and turn suburbs into markets to train in.

The data are daily prices of every fuel station in Western Australia, from
FuelWatch (see scripts/fetch_fuel_prices.py). Prices and costs are in Australian
cents per litre.
"""

import gzip
import hashlib

import numpy as np
import pandas as pd

from collusion_lab.sessions import Setting

JUMP = 6.0  # a rise of at least this many cents in one day starts a new cycle
MAX_GAP = 28  # days without a jump after which the station is not cycling
PERTH_TERMINALS = ("KEWDALE", "KWINANA", "KWINANA BEACH", "FREMANTLE", "NORTH FREMANTLE")


def read_prices(path):
    """Read one FuelWatch file, retail or wholesale, compressed or not."""
    with gzip.open(path) if str(path).endswith(".gz") else open(path, "rb") as file:
        table = pd.read_csv(file, dtype=str, index_col=False)
    table.columns = table.columns.str.upper()  # some years use Publish_Date
    table["day"] = pd.to_datetime(table["PUBLISH_DATE"], format="%d/%m/%Y")
    table["cents"] = pd.to_numeric(table["PRODUCT_PRICE"], errors="coerce")
    return table[table["cents"].between(20, 1000)]  # drops blanks and typing errors


def find_cycles(prices):
    """Return the price cycles of one station, one row per complete cycle.

    prices: a Series of cents, indexed by day

    Fuel prices often jump on one day and then fall a little every day until the
    next jump. A cycle runs from one jump to the day before the next. Rises of
    JUMP or more on days in a row are one jump. A day with no price the day
    before can't be a jump.

    jump: cents from the price the day before the cycle to its highest price
    fall: cents from that highest price to the last price of the cycle
    """
    columns = ["start", "days", "jump", "fall", "peak", "last"]
    if len(prices) < 2:
        return pd.DataFrame(columns=columns)
    prices = prices.sort_index()
    daily = prices.reindex(pd.date_range(prices.index[0], prices.index[-1]))
    rising = (daily.diff() >= JUMP - 1e-6).to_numpy()  # 1e-6 for rounding
    starts = np.flatnonzero(rising & ~np.r_[False, rising[:-1]])
    cents = daily.to_numpy()
    rows = []
    for start, end in zip(starts, starts[1:]):
        inside = cents[start:end]
        if end - start > MAX_GAP or np.isnan(inside).any():
            continue
        peak = inside.max()
        rows.append(
            (daily.index[start], end - start, peak - cents[start - 1], peak - inside[-1], peak, inside[-1])
        )
    return pd.DataFrame(rows, columns=columns)


def calibrate(prices, cost, outside_share, stream=0):
    """Return the market in which these prices would be the competitive ones.

    prices: each firm's average price
    cost: what a unit costs, one number for all firms or one per firm. For fuel
        this is the wholesale price.
    outside_share: the share of buyers who buy from none of them

    At competitive prices a firm's margin is mu / (1 - its share). With margins
    known, the shares must add up to 1 - outside_share, which gives mu, then the
    shares, then the qualities a. Nobody publishes how much each station sells,
    so outside_share is an assumption.

    That the real prices are competitive is an assumption too, made to get
    realistic margins and differences between firms. It is not a finding, and
    it can't be used to say whether the real stations collude.
    """
    prices = np.asarray(prices, dtype=float)
    costs = np.array(np.broadcast_to(cost, prices.shape), dtype=float)
    margins = prices - costs
    if len(prices) < 2:
        raise ValueError("need at least two firms")
    if not np.all(margins > 0):  # also catches NaN
        raise ValueError("a firm sells below cost")
    if not 0 < outside_share < 1:
        raise ValueError("outside_share must be between 0 and 1")
    mu = (len(prices) - 1 + outside_share) / np.sum(1 / margins)
    shares = 1 - mu / margins
    if not np.all(shares > 0.01):
        raise ValueError("the margins are too different for this model")
    quality = prices + mu * np.log(shares / outside_share)
    return Setting(tuple(map(float, quality)), tuple(map(float, costs)), a0=0.0, mu=float(mu), stream=stream)


def stream_for(name):
    """Return the random numbers' label for a market, always the same for a name.

    It is far above the small numbers used by train_agents.py.
    """
    return int(hashlib.sha256(name.encode()).hexdigest()[:15], 16) + 10**6
