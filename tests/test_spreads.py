import numpy as np
import pytest

from collusion_lab.spreads import profit_per_order


def test_ten_orders_counted_by_hand():
    # 8 ordinary orders earn 5 each. 2 informed ones earn 5 and lose 15.
    total = 8 * 5 + 2 * (5 - 15)
    assert profit_per_order(5, informed=0.2, move=15) == pytest.approx(total / 10)


def test_without_informed_traders_the_dealer_keeps_the_half_spread():
    assert profit_per_order(5, informed=0, move=15) == pytest.approx(5)


def test_informed_orders_earn_the_half_spread_minus_the_move():
    assert profit_per_order(5, informed=1, move=15) == pytest.approx(-10)


def test_another_move_and_share():
    # 3 of 4 orders earn 4. The informed one earns 4 and loses 8.
    assert profit_per_order(4, informed=0.25, move=8) == pytest.approx((3 * 4 + (4 - 8)) / 4)


def test_a_small_half_spread_loses_money():
    assert profit_per_order(2, informed=0.2, move=15) < 0


def test_several_half_spreads_at_once():
    earned = profit_per_order(np.array([2.0, 3.0, 4.0]), informed=0.2, move=15)
    assert earned == pytest.approx([-1, 0, 1])
