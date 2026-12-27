import json
import sqlite3
import zipfile

import numpy as np
import pytest
from build_finance_database import TABLES, fill_shares
from fetch_trading_firms import check_zip, find_reports

from collusion_lab.dealers import (
    COLUMNS,
    MIN_ORDERS,
    calibrate_shares,
    compare_shares,
    dealer_markets,
    read_report,
    share_markets,
)
from collusion_lab.market import LogitMarket

FIELDS = ["RprtEntityCd", "RptDate", "Symbol", "OrderSize", "OrderType", "CvrdOrderCnt", "CvrdOrderExctdQty",
          "CvrdOrderExctdAwayQty", "ExctdOrderMidPtAvg", "AvgEffctvSprd", "AvgRealSprd15sec", "AvgRealSprd1min"]  # fmt: skip


def report(tmp_path, *rows):
    """Write a report with these rows, each starting at the stock, and read it."""
    lines = ["|".join(FIELDS)] + ["|".join(["NITE", "202610", *map(str, row)]) for row in rows]
    path = tmp_path / "NITE202610.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("NITE202610.csv", "the summary, not needed")
        archive.writestr("NITE202610.txt", "\n".join(lines) + "\n")
    return read_report(path).set_index("symbol")


def database(*rows):
    """Return a database with rows of (dealer, symbol, orders, shares, price, cost)."""
    database = sqlite3.connect(":memory:")
    database.executescript(TABLES)
    for dealer, symbol, orders, shares, price, cost in rows:
        row = (dealer, "2026-10", symbol, orders, shares, shares, 50.0, price, cost, price - cost, price - cost)
        database.execute(f"INSERT INTO dealer_months ({', '.join(COLUMNS)}) VALUES ({','.join('?' * 11)})", row)
    fill_shares(database)
    return database


def test_spreads_are_weighted_by_shares_and_in_basis_points(tmp_path):
    """300 shares at 2 cents and 100 at 6 cents average 3 cents. On a $50 stock that is 6 points."""
    stock = report(
        tmp_path,
        ("F", 0, "MXXNN", 10, 300, 0, 50, 0.02, 0.01, 0.01),
        ("F", 1000, "LYNNN", 5, 60, 40, 50, 0.06, 0.03, 0.02),
    ).loc["F"]
    assert stock["price"] == pytest.approx(6)
    assert stock["margin"] == pytest.approx(2.5)  # (300 x 1 + 100 x 2) / 400 = 1.25 cents
    assert stock["margin_15s"] == pytest.approx(3)
    assert stock["cost"] == pytest.approx(3.5)
    assert (stock["orders"], stock["shares"], stock["own_shares"]) == (15, 400, 360)
    assert (stock["dealer"], stock["month"], stock["stock_price"]) == ("NITE", "2026-10", 50)


def test_only_ordinary_orders_count(tmp_path):
    good = ("F", 0, "MXXNN", 10, 300, 0, 50, 0.02, 0.01, 0.01)
    table = report(
        tmp_path,
        good,
        ("F", 200000, "MXXNN", 1, 9000, 0, 50, 0.5, 0.5, 0.5),  # a block
        ("F", 0, "LYNYN", 1, 9000, 0, 50, 0.5, 0.5, 0.5),  # immediate-or-cancel
        ("F", 0, "LNNNN", 1, 9000, 0, 50, "", 0.5, 0.5),  # a limit order that waits
        ("F", 250, "MXXNN", 1, 0, 0, "", "", "", ""),  # nothing filled
        ("F", 250, "LYNNN", 1, 9000, 0, 50, 51, 0.5, 0.5),  # a spread above the stock price
    )
    assert table.loc["F", "price"] == pytest.approx(4)
    assert table.loc["F", "orders"] == 10


def test_the_stock_called_na_is_kept(tmp_path):
    assert list(report(tmp_path, ("NA", 0, "MXXNN", 1, 1, "", 50, 0.02, 0.01, 0.01)).index) == ["NA"]


def test_real_shares_add_up_to_one():
    data = database(("NITE", "F", 1, 300, 5, 2), ("ETMM", "F", 1, 100, 5, 2), ("ETMM", "T", 1, 7, 5, 2))
    shares = data.execute("SELECT symbol, dealer, share FROM dealer_months ORDER BY symbol, dealer").fetchall()
    assert shares == [("F", "ETMM", 0.25), ("F", "NITE", 0.75), ("T", "ETMM", 1.0)]


def test_markets_use_the_biggest_firms_with_enough_orders():
    data = database(
        ("NITE", "F", MIN_ORDERS, 500, 5.0, 2.0),
        ("ETMM", "F", MIN_ORDERS, 300, 4.5, 1.8),
        ("HRTF", "F", MIN_ORDERS, 200, 5.5, 2.2),
        ("UBSS", "F", MIN_ORDERS, 100, 5.0, 2.0),  # fourth
        ("SOHW", "F", MIN_ORDERS - 1, 900, 5.0, 2.0),  # too few orders
        ("NITE", "T", MIN_ORDERS, 500, 5.0, 2.0),  # alone
    )
    ((name, details, setting),) = dealer_markets(data, 0.2)
    assert name == "finance/2026-10/F/0.2"
    assert json.loads(details["firms"]) == ["Virtu Americas", "G1 Execution Services", "HRT Financial"]
    assert set(details) == {"suburb", "quarter", "firms", "prices", "cost", "outside_share"}
    assert setting.costs == (2.0, 1.8, 2.2)
    market = LogitMarket(setting.a, setting.costs, setting.a0, setting.mu)
    assert market.nash_prices() == pytest.approx([5.0, 4.5, 5.5])


@pytest.mark.parametrize(
    "price, cost, reason",
    [(5.0, 0.0, "cost is not above zero"), (2.0, 3.0, "sells below cost"), (9.0, 1.0, "too different")],
)
def test_markets_that_do_not_fit_are_rejected(price, cost, reason):
    data = database(("NITE", "F", MIN_ORDERS, 500, price, cost), ("ETMM", "F", MIN_ORDERS, 300, 3.0, 2.0))
    ((_, details, setting),) = dealer_markets(data, 0.2)
    assert setting is None
    assert reason in details["status"]


def test_predicted_shares_come_from_margins_and_real_ones_from_the_reports():
    """Margins 3 and 4 with 20% outside give mu = 1.2 / (1/3 + 1/4), so shares 11/35 and 17/35."""
    data = database(("NITE", "F", MIN_ORDERS, 750, 5.0, 2.0), ("ETMM", "F", MIN_ORDERS, 250, 6.0, 2.0))
    shares = compare_shares(data, dealer_markets(data, 0.2))
    assert list(shares["firm"]) == ["Virtu Americas", "G1 Execution Services"]
    assert np.array(shares["predicted"]) == pytest.approx([11 / 28, 17 / 28])
    assert np.array(shares["real"]) == pytest.approx([0.75, 0.25])


def test_links_are_found_and_old_reports_are_not():
    page = '<a href="SOHW202609.zip">x</a> <a href="SOHS202609.zip">x</a> <a href="https://b.com/d/SOHW202607.zip">x</a>'
    assert find_reports("SOHW", page, "https://a.com/soho/") == {"SOHW202609.zip": "https://a.com/soho/SOHW202609.zip"}


def test_a_page_that_is_not_a_zip_is_noticed(tmp_path):
    path = tmp_path / "NITE202610.zip"
    path.write_text("<html>not found</html>")
    assert check_zip(path) == "is not a zip file"


@pytest.mark.parametrize("sold", [[1, 1], [9, 1], [500, 300, 200], [90, 7, 3], [4, 3, 2, 1]])
@pytest.mark.parametrize("outside", [0.1, 0.5])
def test_calibrated_markets_have_the_real_shares_and_the_average_margin(sold, outside):
    setting = calibrate_shares(5.0, 2.0, sold, outside)
    market = LogitMarket(setting.a, setting.costs, setting.a0, setting.mu)
    nash = market.nash_prices()
    weights = np.array(sold) / sum(sold)
    assert market.demand(nash) == pytest.approx((1 - outside) * weights)
    assert weights @ (nash - 2.0) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "price, cost, sold, outside, message",
    [
        (5, 2, [1], 0.2, "two firms"),
        (5, 2, [1, 0], 0.2, "sells nothing"),
        (5, 2, [1, np.nan], 0.2, "sells nothing"),
        (2, 2, [1, 1], 0.2, "margin"),
        (5, 2, [1, 1], 0.0, "outside_share"),
        (5, 2, [1, 1], 1.0, "outside_share"),
    ],
)
def test_impossible_shares_and_margins_are_refused(price, cost, sold, outside, message):
    with pytest.raises(ValueError, match=message):
        calibrate_shares(price, cost, sold, outside)


def test_training_markets_use_what_each_firm_filled_itself():
    data = database(
        ("NITE", "F", MIN_ORDERS, 300, 5.0, 2.0),
        ("ETMM", "F", MIN_ORDERS, 100, 9.0, 2.0),
        ("GTSM", "F", MIN_ORDERS, 900, 5.0, 2.0),  # passed everything on
        ("NITE", "T", MIN_ORDERS, 500, 5.0, 2.0),  # alone
        ("NITE", "X", MIN_ORDERS, 500, 5.0, 6.0),
        ("ETMM", "X", MIN_ORDERS, 500, 5.0, 6.0),
    )
    data.execute("UPDATE dealer_months SET own_shares = 0 WHERE dealer = 'GTSM'")
    found = {name: (details, setting) for name, details, setting in share_markets(data, 0.2)}
    assert set(found) == {"finance/2026-10/F/0.2", "finance/2026-10/X/0.2"}
    details, setting = found["finance/2026-10/F/0.2"]
    assert json.loads(details["firms"]) == ["Virtu Americas", "G1 Execution Services"]
    assert details["cost"] == 2.0
    market = LogitMarket(setting.a, setting.costs, setting.a0, setting.mu)
    nash = market.nash_prices()
    assert market.demand(nash) == pytest.approx([0.6, 0.2])
    assert np.array([0.75, 0.25]) @ nash == pytest.approx(2.0)  # cost 1 and an average margin of 1
    # A negative margin is noise and doesn't matter: only the shares count.
    assert found["finance/2026-10/X/0.2"][1] is not None


def test_training_starts_with_the_newest_month_and_not_with_the_alphabet():
    stocks = "ABCDEFGH"
    rows = [(firm, stock, MIN_ORDERS, 100, 5.0, 2.0) for stock in stocks for firm in ("NITE", "ETMM")]
    data = database(*rows)
    data.execute("INSERT INTO dealer_months SELECT dealer, '2026-09', symbol, orders, shares, own_shares,"
                 " stock_price, price, cost, margin, margin_15s, share FROM dealer_months")  # fmt: skip
    names = [name.split("/")[1:3] for name, _, _ in share_markets(data, 0.2)]
    assert [month for month, _ in names] == ["2026-10"] * 8 + ["2026-09"] * 8
    order = [stock for _, stock in names[:8]]
    assert sorted(order) == list(stocks) and order != list(stocks)
