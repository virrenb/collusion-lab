"""Trading firms that fill small investors' stock orders, as markets to train in.

The data are the firms' monthly SEC Rule 605 reports (see
scripts/fetch_trading_firms.py). For each stock, everything is measured in basis
points (hundredths of a percent) of the stock's price:

price: the average effective spread. This is twice the distance between the
    price an order got and the middle of the market when the order came in. So
    it is what buying and then selling again would cost, not one of the two.
margin: the average realized spread. The same, but measured against the middle
    of the market a minute after the trade. It is what the firm still has once
    prices have moved.
cost: price minus margin, the part lost because prices moved against the firm.

The rule doubles both spreads itself (17 CFR 242.600(b)(8) and (13)), so nothing
is doubled here. The margin is before other costs. Some firms pay brokers for
their orders, and the reports don't show how much.
"""

import json
import zipfile

import numpy as np
import pandas as pd

from collusion_lab.fuel import calibrate, stream_for
from collusion_lab.market import demand
from collusion_lab.sessions import Setting

DEALERS = {  # reporter codes, from FINRA's list of Rule 605 reporters
    "CDRG": "Citadel Securities",
    "ETMM": "G1 Execution Services",
    "GTSM": "GTS Securities",
    "HRTF": "HRT Financial",
    "JNST": "Jane Street Capital",
    "NITE": "Virtu Americas",
    "SOHW": "Two Sigma Securities",
    "UBSS": "UBS Securities",
}

# Market orders and marketable limit orders: the buyer wants to trade now, and
# the firm sets the price. Left out: limit orders that wait, stop orders, and
# immediate-or-cancel orders, which mostly come from professional traders.
ORDER_TYPES = ("MXXNN", "LYNNN")

# Each size code is the lowest order value of its group, in dollars. Left out:
# 200000, the group of $200,000 and more. The SEC calls those block orders.
ORDER_SIZES = ("0", "250", "1000", "5000", "10000", "20000", "50000")

# One minute after the trade. The SEC found that after 15 seconds only half of
# the price move was visible in smaller stocks, and after a minute three
# quarters. For big stocks a minute was no worse than 15 seconds.
HORIZON = "1min"

# Chosen before looking at any result, and it turned out to be low. One order's
# margin is off by roughly 20 basis points, because prices move. If all orders
# were equal, the average of 1,000 would be off by about 0.6. But big orders count
# for more, so it is nearer 1.7, almost as much as the margin itself (about 2).
MIN_ORDERS = 1000

COLUMNS = ["dealer", "month", "symbol", "orders", "shares", "own_shares",
           "stock_price", "price", "cost", "margin", "margin_15s"]  # fmt: skip


def read_report(path):
    """Read one firm's report for one month. Return one row per stock.

    orders: ordinary orders received
    shares: how many shares of them were filled, by the firm or elsewhere
    own_shares: how many of those the firm filled itself
    """
    amounts = {
        "CvrdOrderCnt": "orders",
        "CvrdOrderExctdQty": "own_shares",
        "CvrdOrderExctdAwayQty": "away_shares",
        "ExctdOrderMidPtAvg": "stock_price",
        "AvgEffctvSprd": "price",
        f"AvgRealSprd{HORIZON}": "margin",
        "AvgRealSprd15sec": "margin_15s",
    }
    labels = ["RprtEntityCd", "RptDate", "Symbol", "OrderSize", "OrderType"]
    with zipfile.ZipFile(path) as archive:
        (name,) = [name for name in archive.namelist() if name.endswith(".txt")]
        with archive.open(name) as file:
            # Without keep_default_na=False, pandas reads the stock NA as a blank.
            rows = pd.read_csv(file, sep="|", dtype=str, usecols=[*labels, *amounts], keep_default_na=False)
    if len(rows[["RprtEntityCd", "RptDate"]].drop_duplicates()) != 1:
        raise ValueError(f"{path} should hold one firm and one month")
    dealer, month = rows.loc[0, ["RprtEntityCd", "RptDate"]]
    rows = rows[rows["OrderType"].isin(ORDER_TYPES) & rows["OrderSize"].isin(ORDER_SIZES)]
    rows = rows[["Symbol", *amounts]].rename(columns={"Symbol": "symbol", **amounts})
    for column in amounts.values():
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows["shares"] = rows["own_shares"].fillna(0) + rows["away_shares"].fillna(0)
    spreads = ["price", "margin", "margin_15s"]
    # A spread bigger than the stock price is a mistake in the report.
    sensible = rows[spreads].abs().le(rows["stock_price"], axis=0).all(axis=1)
    rows = rows[sensible & (rows["shares"] > 0)].copy()
    for column in ("stock_price", *spreads):  # dollars per share, so weight by shares
        rows[column] *= rows["shares"]
    table = rows.groupby("symbol", as_index=False).sum()
    for column in spreads:
        table[column] *= 10_000 / table["stock_price"]
    table["stock_price"] /= table["shares"]
    table["cost"] = table["price"] - table["margin"]
    table["dealer"], table["month"] = dealer, f"{month[:4]}-{month[4:]}"
    return table[COLUMNS]


def calibrate_shares(price, cost, shares, outside_share, stream=0):
    """Return the market whose competitive outcome has these market shares.

    price, cost: averages over the firms, one number each
    shares: how much each firm sells, in any unit
    outside_share: the share of buyers who buy from none of them (an assumption)

    At competitive prices a firm's margin is mu / (1 - its share). The shares are
    known here, so they decide how much the firms differ. The average margin,
    weighted by shares, only gives mu. All firms get the same cost.

    Price and cost only set the units: two markets with the same shares are the
    same game for the agents, however large the margins are. As in calibrate(),
    it is an assumption that the real outcome is competitive, not a finding.
    """
    weights = np.asarray(shares, dtype=float)
    if len(weights) < 2:
        raise ValueError("need at least two firms")
    if not np.all(weights > 0):  # also catches NaN
        raise ValueError("a firm sells nothing")
    if not price > cost:
        raise ValueError("the average margin is not above zero")
    if not 0 < outside_share < 1:
        raise ValueError("outside_share must be between 0 and 1")
    weights = weights / weights.sum()
    shares = (1 - outside_share) * weights
    mu = (price - cost) / np.sum(weights / (1 - shares))
    prices = cost + mu / (1 - shares)
    quality = prices + mu * np.log(shares / outside_share)
    return Setting(
        tuple(map(float, quality)), (float(cost),) * len(shares), a0=0.0, mu=float(mu), stream=stream
    )


def share_markets(database, outside_share, max_firms=3):
    """Yield the markets to train in: (name, details, setting), newest first.

    One for every stock and month. The firms are the ones with MIN_ORDERS orders
    or more that filled the most shares themselves, and those amounts are their
    market shares. Orders passed on to others don't count, because someone else
    set that price.

    The real margins are mostly noise and don't change the game, so every market
    has a cost of 1 and an average margin of 1. The trained agents' prices are in
    those units. The real spreads are only kept in `details`, in basis points.

    dealer_markets() works the shares out from the margins instead. It predicts
    the real shares worse than guessing that all firms are equal, so it is only
    used to report that. This function was written after seeing that result.
    """
    reports = pd.read_sql(
        "SELECT * FROM dealer_months WHERE orders >= ? AND own_shares > 0"
        " ORDER BY month DESC, symbol, own_shares DESC, dealer",
        database,
        params=(MIN_ORDERS,),
    )
    groups = {f"finance/{month}/{symbol}/{outside_share}": group
              for (month, symbol), group in reports.groupby(["month", "symbol"], sort=False)}  # fmt: skip
    # Newest month first, and its stocks in a random but fixed order. Then the
    # stocks trained by the time you stop aren't just the first of the alphabet.
    for name in sorted(groups, key=lambda name: (name.split("/")[1], stream_for(name)), reverse=True):
        chosen = groups[name].head(max_firms)
        if len(chosen) < 2:
            continue
        month, symbol = chosen.iloc[0][["month", "symbol"]]
        details = {
            "suburb": symbol,
            "quarter": month,
            "firms": json.dumps([DEALERS[code] for code in chosen["dealer"]]),
            "prices": json.dumps(chosen["price"].round(6).tolist()),
            "cost": float(np.average(chosen["cost"], weights=chosen["own_shares"])),
            "outside_share": outside_share,
        }
        yield name, details, calibrate_shares(2.0, 1.0, chosen["own_shares"], outside_share, stream_for(name))


def dealer_markets(database, outside_share, max_firms=3):
    """Yield (name, details, setting or None) for every stock and month, newest first.

    Only for testing the model against real shares. Train in share_markets().

    The firms are the ones that filled the most shares. As with fuel, the
    `details` call the place `suburb` and the time `quarter`: here they are the
    stock and the month. Each firm has its own cost, and `cost` in the details
    is their average.
    """
    reports = pd.read_sql(
        "SELECT * FROM dealer_months WHERE orders >= ? ORDER BY month DESC, symbol, share DESC, dealer",
        database,
        params=(MIN_ORDERS,),
    )
    for (month, symbol), group in reports.groupby(["month", "symbol"], sort=False):
        chosen = group.head(max_firms)
        if len(chosen) < 2:
            continue
        name = f"finance/{month}/{symbol}/{outside_share}"
        details = {
            "suburb": symbol,
            "quarter": month,
            "firms": json.dumps([DEALERS[code] for code in chosen["dealer"]]),
            "prices": json.dumps(chosen["price"].round(6).tolist()),
            "cost": float(chosen["cost"].mean()),
            "outside_share": outside_share,
        }
        try:
            if not (chosen["cost"] > 0).all():
                raise ValueError("a firm's cost is not above zero")
            setting = calibrate(chosen["price"], chosen["cost"], outside_share, stream_for(name))
        except ValueError as error:
            details["status"] = f"rejected: {error}"
            setting = None
        yield name, details, setting


def compare_shares(database, markets):
    """Return each firm's predicted and real share in every market that has a setting.

    calibrate() is never told who fills how many shares. It works the shares out
    from the margins, so this is a fair test of the model. Both shares are out of
    the chosen firms only. The assumed outside share still has some influence,
    because it changes mu.
    """
    real = {
        (month, symbol, DEALERS[code]): shares
        for month, symbol, code, shares in database.execute("SELECT month, symbol, dealer, shares FROM dealer_months")
    }
    rows = []
    for name, details, setting in markets:
        if setting is None:
            continue
        firms = json.loads(details["firms"])
        filled = np.array([real[details["quarter"], details["suburb"], firm] for firm in firms])
        shares = demand(json.loads(details["prices"]), setting.a, setting.a0, setting.mu)
        rows += zip([name] * len(firms), firms, shares / shares.sum(), filled / filled.sum())
    return pd.DataFrame(rows, columns=["market", "firm", "predicted", "real"])
