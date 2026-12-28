from types import SimpleNamespace

import numpy as np
import pytest

from collusion_lab import dealer_sessions, sessions
from collusion_lab.dealer_market import DealerMarket
from collusion_lab.dealer_sessions import (
    DealerSetting,
    informed_order_share,
    loss_share,
    setting_for_loss,
)
from collusion_lab.market import demand
from collusion_lab.sessions import Setting
from collusion_lab.spreads import profit_per_order


def test_a_setting_describes_its_market():
    setting = DealerSetting(3, 9.0, 1.5, 0.1, 11.0, 0.8, stream=4)
    assert setting.tables()[0] == DealerMarket(3, 9.0, 1.5, 0.1, 11.0, 0.8)


def test_the_defaults_are_those_of_the_market():
    assert DealerMarket(*DealerSetting(2)[:-1]) == DealerMarket(2, informed=0.0)


def test_informed_share_of_orders_by_hand():
    # At a half-spread equal to value and move, each group splits evenly over
    # two dealers and staying away: 2/3 of both trade, so the shares don't change.
    dealers = DealerMarket(2, value=10, mu=2, informed=0.3, move=10, informed_mu=1)
    assert informed_order_share(dealers, 10) == pytest.approx(0.3)


@pytest.mark.parametrize("n_firms", [2, 3])
def test_orders_times_profit_per_order_is_the_profit_of_the_market(n_firms):
    dealers = DealerMarket(n_firms)
    same = np.ones(n_firms)
    for half_spread in (2.0, 6.0, 11.0):
        trades = (1 - dealers.informed) * demand(half_spread * same, dealers.value * same, 0.0, dealers.mu).sum()
        trades += dealers.informed * demand(half_spread * same, dealers.move * same, 0.0, dealers.informed_mu).sum()
        each = profit_per_order(half_spread, informed_order_share(dealers, half_spread), dealers.move)
        assert trades * each == pytest.approx(dealers.profits(half_spread * same).sum())


@pytest.mark.parametrize("n_firms", [2, 3])
@pytest.mark.parametrize("loss", [0, 0.25, 0.5, 0.75])
def test_each_level_is_reached_and_only_informed_changes(n_firms, loss):
    setting = setting_for_loss(n_firms, loss, stream=5)
    assert loss_share(setting.tables()[0]) == pytest.approx(loss, abs=5e-4)
    assert setting._replace(informed=0.0) == DealerSetting(n_firms, stream=5)


def test_levels_that_do_not_exist_are_refused():
    for loss in (-0.1, 1, np.nan):
        with pytest.raises(ValueError, match="at least 0"):
            setting_for_loss(2, loss)
    with pytest.raises(ValueError, match="never lose"):
        setting_for_loss(2, 0.95)


@pytest.mark.parametrize("n_firms", [2, 3])
def test_without_informed_traders_it_is_the_old_market_without_costs(n_firms):
    dealers = DealerSetting(n_firms, stream=3)
    firms = Setting((10.0,) * n_firms, (0.0,) * n_firms, mu=2.0, stream=3)
    for new, old in zip(dealers.tables()[1:], sessions.tables(firms)[1:]):
        assert new == pytest.approx(old, abs=1e-6)


@pytest.mark.parametrize("n_firms", [2, 3])
def test_the_same_profits_give_the_same_agents_as_the_old_training(n_firms, monkeypatch):
    # The two markets above differ by rounding (about 1e-8). That is enough to
    # change some sessions, so this gives both the very same numbers.
    dealers = DealerSetting(n_firms, stream=3)
    monkeypatch.setattr(sessions, "tables", lambda setting: dealers.tables())
    firms = Setting((10.0,) * n_firms, (0.0,) * n_firms, mu=2.0, stream=3)
    for new, old in zip(dealers.train(0), sessions.train_one((firms, 0))):
        assert np.array_equal(new, old)


def test_other_sessions_and_streams_use_other_random_numbers():
    first = DealerSetting(2).train(0)[0]
    assert np.array_equal(first, DealerSetting(2).train(0)[0])
    assert not np.array_equal(first, DealerSetting(2).train(1)[0])
    assert not np.array_equal(first, DealerSetting(2, stream=1).train(0)[0])


def test_code_version_follows_the_training_code(tmp_path, monkeypatch):
    before = dealer_sessions.code_version()
    changed = tmp_path / "changed.py"
    changed.write_text("# changed\n")
    for name in ("market", "dealer_market", "grid", "qlearning"):
        with monkeypatch.context() as patch:
            patch.setattr(dealer_sessions, name, SimpleNamespace(__file__=str(changed)))
            assert dealer_sessions.code_version() != before
