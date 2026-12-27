import numpy as np
import pandas as pd
import pytest
from build_fuel_database import load_file, measure_cycles, summarize_firms

from collusion_lab.database import connect, load_agents, pack
from collusion_lab.sessions import Trained

RETAIL = (
    "PUBLISH_DATE,TRADING_NAME,BRAND_DESCRIPTION,PRODUCT_DESCRIPTION,PRODUCT_PRICE,"
    "ADDRESS,LOCATION,POSTCODE,AREA_DESCRIPTION,REGION_DESCRIPTION,\n"
)
FIRST = (
    "01/01/2024,Shop,BP,ULP,150,1 Road,PERTH,6000,x,Metro,\n"
    "01/01/2024,Shop,BP,Diesel,170,1 Road,PERTH,6000,x,Metro,\n"
    "01/01/2024,Shop,BP,LPG,90,1 Road,PERTH,6000,x,Metro,\n"
    "01/01/2024,Shop,,ULP,151,2 Road,PERTH,6000,x,Metro,\n"
)


@pytest.fixture
def database(tmp_path):
    return connect(tmp_path / "new folder" / "test.db")


def rows(database, query):
    return database.execute(query).fetchall()


def test_loading_a_file_twice_adds_nothing(database, tmp_path):
    path = tmp_path / "FuelWatchRetail-01-2024.csv"
    path.write_text(RETAIL + FIRST)
    assert load_file(database, path) == 3  # LPG is not kept
    assert load_file(database, path) is None
    assert rows(database, "SELECT COUNT(*) FROM prices") == [(3,)]
    assert rows(database, "SELECT address, suburb, region FROM stations ORDER BY address") == [
        ("1 Road", "PERTH", "Metro"),
        ("2 Road", "PERTH", "Metro"),
    ]
    query = "SELECT brand, day, cents FROM prices JOIN stations ON station = id WHERE address = '2 Road'"
    assert rows(database, query) == [("Unknown", "2024-01-01", 151)]


def test_a_file_that_grew_is_loaded_again(database, tmp_path):
    path = tmp_path / "FuelWatchRetail-01-2024.csv"
    path.write_text(RETAIL + FIRST)
    load_file(database, path)
    path.write_text(RETAIL + FIRST + "02/01/2024,Shop,BP,ULP,149,1 Road,PERTH,6000,x,Metro,\n")
    assert load_file(database, path) == 4
    assert rows(database, "SELECT COUNT(*) FROM prices") == [(4,)]
    assert rows(database, "SELECT COUNT(*) FROM stations") == [(2,)]
    assert rows(database, "SELECT bytes, prices FROM loaded") == [(path.stat().st_size, 4)]


def test_wholesale_files_are_loaded_and_kept_on_disk(database, tmp_path):
    path = tmp_path / "FuelWatchWholesale-2024.csv"
    path.write_text("Publish_Date,Terminal_Gate,Product,Product_Price,Location,\n"
                    "02/01/2024,BP Kewdale,ULP,160.5,KEWDALE,\n")  # fmt: skip
    assert load_file(database, path) == 1
    other = connect(tmp_path / "new folder" / "test.db")
    assert rows(other, "SELECT * FROM wholesale") == [("BP Kewdale", "KEWDALE", "ULP", "2024-01-02", 160.5)]


def test_cycles_belong_to_the_brand_of_their_first_day(database):
    database.execute("INSERT INTO stations VALUES (1, 'Shop', '1 Road', 'PERTH', '6000', 'Metro')")
    cents = [150, 170, 168, 166, 180, 178, 190]
    for day, price in enumerate(cents, 1):
        brand = "Old" if day <= 2 else "New"
        for product in ("ULP", "Diesel"):
            database.execute(
                "INSERT INTO prices VALUES (1, ?, ?, ?, ?)", (product, f"2024-01-{day:02d}", price, brand)
            )
    for _ in range(2):  # measuring again replaces the table
        prices, cycles = measure_cycles(database)
    assert len(prices) == len(cents)
    assert rows(database, "SELECT * FROM cycles") == [
        (1, "Old", "Metro", "2024-01-02", 3, 20, 4, 170, 166),
        (1, "New", "Metro", "2024-01-05", 2, 14, 2, 180, 178),
    ]


def test_firms_are_summarized_by_region_and_year():
    prices = pd.DataFrame(
        [(1, "2024-01-01", 150, "A"), (2, "2024-01-01", 160, "A"), (3, "2024-01-01", 140, "B"),
         (1, "2023-01-01", 100, "A")],
        columns=["station", "day", "cents", "brand"],
    ).assign(region="Metro")  # fmt: skip
    prices["day"] = pd.to_datetime(prices["day"])
    tuesdays = pd.date_range("2024-01-02", periods=10, freq="7D")
    starts = [*tuesdays[:7], *(tuesdays[7:] + pd.Timedelta("1D")), *tuesdays[:9]]
    cycles = pd.DataFrame({"station": [1] * 10 + [2] * 9, "start": starts}).assign(brand="A", region="Metro")
    cycles["days"] = [7] * 18 + [26]
    cycles["jump"] = [10] * 18 + [105]
    cycles["fall"] = [8] * 18 + [103]
    firms = summarize_firms(prices, cycles).set_index(["brand", "year"])
    row = firms.loc[("A", 2024)]
    assert (row["stations"], row["price"], row["cycles"]) == (2, 155, 19)
    assert (row["days"], row["jump"], row["fall"]) == (7, 10, 8)
    assert row["jump_day"] == "Tuesday"
    assert row["jump_day_share"] == pytest.approx(16 / 19)
    assert row["cycling"] == 0.5  # 10 cycles count, 9 don't
    for quiet in (("A", 2023), ("B", 2024)):
        assert (firms.loc[quiet, "cycles"], firms.loc[quiet, "cycling"]) == (0, 0)


def test_saved_agents_come_back_identical(database):
    trained = Trained(
        np.arange(2 * 2 * 9, dtype=np.uint8).reshape(2, 2, 9),
        np.array([3, 8]),
        np.array([100_000, 250_000]),
        np.array([True, False]),
    )
    database.execute("INSERT INTO agents VALUES ('here', 2, ?)", (pack(trained),))
    for saved, original in zip(load_agents(database, "here"), trained):
        assert saved.dtype == original.dtype
        assert np.array_equal(saved, original)
    with pytest.raises(KeyError, match="elsewhere"):
        load_agents(database, "elsewhere")
