import gzip
import io
import os
import urllib.error
from datetime import date, datetime

import fetch_fuel_prices as downloader
import numpy as np
import pandas as pd
import pytest

from collusion_lab.fuel import MAX_GAP, calibrate, find_cycles, read_prices, stream_for
from collusion_lab.market import LogitMarket


def series(cents, start="2024-01-01"):
    return pd.Series(cents, pd.date_range(start, periods=len(cents)), dtype=float)


# Jumps on 2, 9 and 16 January, falling a cent a day in between.
WEEK = [170, 169, 168, 167, 166, 165, 164]
WEEKLY = [150, *WEEK, 171, 169, 167, 165, 163, 161, 159, 175]


def test_a_weekly_cycle_is_measured_exactly():
    found = find_cycles(series(WEEKLY))
    assert found["start"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-09")]
    assert found["days"].tolist() == [7, 7]
    assert found["jump"].tolist() == [20, 7]
    assert found["fall"].tolist() == [6, 12]
    assert found["peak"].tolist() == [170, 171]
    assert found["last"].tolist() == [164, 159]


def test_the_order_of_the_prices_does_not_matter():
    prices = series(WEEKLY)
    shuffled = prices.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(find_cycles(shuffled), find_cycles(prices))


def test_rises_on_two_days_in_a_row_are_one_jump():
    found = find_cycles(series([150, 160, 170, 169, 180]))
    assert found[["days", "jump", "fall", "peak", "last"]].values.tolist() == [[3, 20, 1, 170, 169]]


def test_a_rise_below_six_cents_is_no_jump():
    assert len(find_cycles(series([150, 156, 155, 160.9, 160, 166]))) == 1


def test_a_rise_of_exactly_six_cents_is_a_jump_despite_rounding():
    assert 128.2 - 122.2 < 6  # the computer's rounding
    assert len(find_cycles(series([122.2, 128.2, 122.2, 128.2]))) == 1


def test_a_missing_day_drops_only_its_own_cycle():
    prices = series(WEEKLY).drop(pd.Timestamp("2024-01-05"))
    assert find_cycles(prices)["start"].tolist() == [pd.Timestamp("2024-01-09")]


def test_a_rise_after_a_missing_day_is_no_jump():
    prices = series([150, 160, 159, 158, 170, 169, 180, 179, 190]).drop(pd.Timestamp("2024-01-04"))
    found = find_cycles(prices)
    assert found["start"].tolist() == [pd.Timestamp("2024-01-07")]


@pytest.mark.parametrize("days, kept", [(MAX_GAP, 1), (MAX_GAP + 1, 0)])
def test_a_long_wait_for_the_next_jump_is_not_a_cycle(days, kept):
    assert len(find_cycles(series([150] + [170] * days + [180]))) == kept


@pytest.mark.parametrize("cents", [[], [150], [150, 150, 150], [150, 170, 169]])
def test_no_complete_cycle_gives_an_empty_table(cents):
    found = find_cycles(series(cents))
    assert len(found) == 0
    assert list(found.columns) == ["start", "days", "jump", "fall", "peak", "last"]


@pytest.mark.parametrize("prices", [[160, 165], [160, 165, 158], [160, 165, 158, 168]])
@pytest.mark.parametrize("one_cost", [True, False])
def test_calibrated_markets_have_the_real_prices_as_nash_prices(prices, one_cost):
    cost = 140 if one_cost else [140, 143, 139, 147][: len(prices)]
    setting = calibrate(prices, cost, 0.2, stream=7)
    market = LogitMarket(a=setting.a, costs=setting.costs, a0=setting.a0, mu=setting.mu)
    assert market.nash_prices() == pytest.approx(prices)
    assert market.demand(np.array(prices, float)).sum() == pytest.approx(0.8)
    assert setting.costs == tuple(np.broadcast_to(cost, len(prices)))
    assert setting.stream == 7


@pytest.mark.parametrize(
    "prices, cost, outside, message",
    [
        ([160], 140, 0.2, "two firms"),
        ([160, 139], 140, 0.2, "below cost"),
        ([160, 140], 140, 0.2, "below cost"),
        ([160, np.nan], 140, 0.2, "below cost"),
        ([160, 165], np.nan, 0.2, "below cost"),
        ([160, 165], 140, 0.0, "between 0 and 1"),
        ([160, 165], 140, 1.0, "between 0 and 1"),
        ([141, 190, 190], 140, 0.2, "too different"),
    ],
)
def test_prices_the_model_cannot_explain_are_refused(prices, cost, outside, message):
    with pytest.raises(ValueError, match=message):
        calibrate(prices, cost, outside)


def test_a_name_always_gets_the_same_stream():
    # A fixed number, because hash() would change from one run of Python to the next.
    assert stream_for("fuel/2024Q1/PERTH/0.2") == 626567633497359036
    assert stream_for("a") == stream_for("a") != stream_for("b")
    assert all(stream_for(str(n)) >= 10**6 for n in range(100))


RETAIL = """PUBLISH_DATE,TRADING_NAME,PRODUCT_PRICE,
03/04/2024,A,150.5,
04/04/2024,B,,
04/04/2024,C,closed,
04/04/2024,D,19.9,
04/04/2024,E,1000.1,
05/04/2024,F,20,
05/04/2024,G,1000,
"""


@pytest.mark.parametrize("name", ["plain.csv", "packed.csv.gz"])
@pytest.mark.parametrize("header", ["PUBLISH_DATE", "Publish_Date"])
def test_prices_are_read_and_typing_errors_dropped(tmp_path, name, header):
    content = RETAIL.replace("PUBLISH_DATE", header).encode()
    path = tmp_path / name
    path.write_bytes(gzip.compress(content) if name.endswith(".gz") else content)
    table = read_prices(path)
    assert table["TRADING_NAME"].tolist() == ["A", "F", "G"]
    assert table["cents"].tolist() == [150.5, 20, 1000]
    assert table["day"].iloc[0] == pd.Timestamp("2024-04-03")  # day before month


def test_a_comma_at_the_end_of_each_line_does_not_shift_the_columns(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("PUBLISH_DATE,TRADING_NAME,PRODUCT_PRICE\n03/04/2024,A,150.5,\n")
    table = read_prices(path)
    assert table[["TRADING_NAME", "cents"]].values.tolist() == [["A", 150.5]]


def test_files_are_wanted_until_a_copy_from_after_their_last_day_is_here(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "RAW", tmp_path)

    def wanted(today):
        return [name for name, wanted in downloader.files_since(2023, today) if wanted]

    everything = downloader.files_since(2023, date(2024, 2, 10))
    assert len(everything) == 2 + 12 + 2 and all(wanted for _, wanted in everything)
    for name, _ in everything:
        path = tmp_path / f"{name}.gz"
        path.touch()
        moment = datetime(2024, 2, 10, 12).timestamp()
        os.utime(path, (moment, moment))
    growing = ["FuelWatchWholesale-2024.csv", "FuelWatchRetail-02-2024.csv"]
    assert wanted(date(2024, 2, 10)) == growing
    # In March, February's copy from 10 February is still incomplete.
    assert wanted(date(2024, 3, 5)) == [*growing, "FuelWatchRetail-03-2024.csv"]


PAGE = b"PUBLISH_DATE,PRODUCT_PRICE\n01/01/2024,150\n"
NAME = "FuelWatchRetail-01-2024.csv"


@pytest.fixture
def web(tmp_path, monkeypatch):
    """Answer every download with `web.answer`, and save into tmp_path."""

    class Web:
        answer = PAGE
        asked = 0

        def open(self, url, timeout):
            self.asked += 1
            if isinstance(self.answer, Exception):
                raise self.answer
            return io.BytesIO(self.answer)

    fake = Web()
    monkeypatch.setattr(downloader, "RAW", tmp_path)
    monkeypatch.setattr(downloader.urllib.request, "urlopen", fake.open)
    return fake


def test_a_past_month_is_downloaded_once(web, tmp_path):
    assert downloader.fetch((NAME, False)) == "downloaded"
    assert gzip.decompress((tmp_path / f"{NAME}.gz").read_bytes()) == PAGE
    assert downloader.fetch((NAME, False)) == "kept"
    assert web.asked == 1


def test_a_growing_file_is_downloaded_again(web, tmp_path):
    downloader.fetch((NAME, True))
    web.answer = PAGE + b"02/01/2024,151\n"
    assert downloader.fetch((NAME, True)) == "downloaded"
    assert gzip.decompress((tmp_path / f"{NAME}.gz").read_bytes()) == web.answer


@pytest.mark.parametrize(
    "answer",
    [
        b"<html>not found</html>\nsorry\n",
        b"PUBLISH_DATE,PRODUCT_PRICE\n",
        urllib.error.URLError("no network"),
        TimeoutError("too slow"),
        ConnectionResetError("broken off"),
    ],
)
def test_a_bad_download_is_reported_and_changes_nothing(web, tmp_path, answer):
    web.answer = answer
    assert "failed" in downloader.fetch((NAME, False))
    assert list(tmp_path.iterdir()) == []
    old = tmp_path / f"{NAME}.gz"
    old.write_bytes(b"old")
    assert "failed" in downloader.fetch((NAME, True))
    assert old.read_bytes() == b"old"


def test_a_stopped_download_leaves_nothing_that_looks_finished(web, tmp_path, monkeypatch):
    def stopped(path, content):
        with open(path, "wb") as file:
            file.write(content[:5])
        raise KeyboardInterrupt

    monkeypatch.setattr(downloader.Path, "write_bytes", stopped)
    with pytest.raises(KeyboardInterrupt):
        downloader.fetch((NAME, False))
    assert not (tmp_path / f"{NAME}.gz").exists()
