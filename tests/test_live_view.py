"""The live view must replay the same strategies that Python trained."""

import numpy as np
import pytest
from make_live_view import TEMPLATE, page_data

from collusion_lab.grid import price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.qlearning import limit_cycle, run_until_stable


@pytest.fixture(scope="module")
def data():
    return page_data(n_sessions=1)


def test_strategies_are_those_of_the_replication_session(data):
    market = LogitMarket.symmetric(2)
    table = profit_table(market, price_grid(market))
    expected = run_until_stable(table, 15, seed=[2, 0])
    page = data["sessions"][0]
    np.testing.assert_array_equal(page["best"], expected.q.argmax(axis=2))
    assert page["periods"] == expected.periods
    assert page["start"] in limit_cycle(expected.q, expected.state)


def test_learning_chart_starts_random_and_ends_settled(data):
    learning = np.array(data["sessions"][0]["learning"])
    menu = data["menu"]
    # Early choices are nearly all random, so prices average the middle of the menu.
    np.testing.assert_allclose(learning[0], np.mean(menu), atol=0.02)
    # Session 0 settles on a constant price, so the last block is that price.
    start = data["sessions"][0]["start"]
    settled = [menu[start // 15], menu[start % 15]]
    np.testing.assert_allclose(learning[-1], settled, atol=0.01)


def test_page_has_one_slot_for_the_data():
    assert TEMPLATE.read_text(encoding="utf-8").count("__DATA__") == 1
