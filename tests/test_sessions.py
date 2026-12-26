import os
from types import SimpleNamespace

import numpy as np
import pytest
from train_agents import draw_market

from collusion_lab import sessions
from collusion_lab.qlearning import run_until_stable
from collusion_lab.sessions import (
    Setting,
    background,
    baseline_setting,
    check_setting,
    check_trained,
    saved_path,
    tables,
    trained_sessions,
)

BASE = baseline_setting(2)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("trained")


@pytest.fixture(scope="module")
def trained(folder):
    return trained_sessions(BASE, 3, folder)


def test_saved_sessions_are_the_trained_ones(folder, trained, monkeypatch):
    profits = tables(BASE)[1]
    for number in range(3):
        session = run_until_stable(profits, 15, seed=[2, number])
        assert np.array_equal(trained.best[number], session.q.argmax(axis=2))
        assert trained.state[number] == session.state
        assert trained.periods[number] == session.periods

    def no_training():
        raise AssertionError("trained again")

    monkeypatch.setattr(sessions, "ProcessPoolExecutor", no_training)
    again = trained_sessions(BASE, 3, folder)
    assert all(np.array_equal(a, b) for a, b in zip(trained, again))


def test_other_code_markets_and_counts_get_their_own_file(monkeypatch):
    paths = {saved_path(setting, 5, "") for setting in (BASE, *map(draw_market, range(20)))}
    paths |= {saved_path(BASE._replace(stream=1), 5, ""), saved_path(BASE, 6, "")}
    monkeypatch.setattr(sessions, "_code_version", lambda: "changed")
    paths |= {saved_path(BASE, 5, "")}
    assert len(paths) == 24


def test_other_streams_use_other_random_numbers():
    first = sessions.train_one((BASE, 0))
    other = sessions.train_one((BASE._replace(stream=1), 0))
    assert not np.array_equal(first[0], other[0])


def test_drawn_markets_are_usable_and_repeatable():
    for number in range(50):
        assert check_setting(draw_market(number)) == []
    assert draw_market(3) == draw_market(3) != draw_market(4)


@pytest.mark.parametrize(
    "setting",
    [
        BASE._replace(mu=-1.0),
        BASE._replace(mu=float("nan")),
        BASE._replace(costs=(1.0,)),
        Setting(a=(2.0,), costs=(1.0,)),
        BASE._replace(a=(-300.0, -300.0)),  # nobody buys, so collusion gains nothing
        BASE._replace(a0=1.5),  # a cartel would add only 0.1% to profits
    ],
)
def test_supervisor_rejects_unusable_markets(setting, tmp_path):
    assert check_setting(setting)
    with pytest.raises(ValueError, match="not trained"):
        trained_sessions(setting, 1, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_supervisor_finds_damaged_sessions(trained):
    assert check_trained(BASE, trained) == []
    best = trained.best.copy()
    best[1, 0, 100] = (best[1, 0, 100] + 1) % 15
    twice = trained.best.copy()
    twice[2] = twice[0]
    off_menu = trained.best.copy()
    off_menu[0, 0, 0] = 15
    damaged = {
        "gave another result": trained._replace(best=best),
        "not on the menu": trained._replace(best=off_menu),
        "never settled": trained._replace(converged=np.array([True, False, True])),
        "stopped before": trained._replace(periods=trained.periods * 0 + 5),
        "does not exist": trained._replace(state=trained.state + 225),
        "are identical": trained._replace(best=twice),
        "have shape": trained._replace(best=trained.best[:, :1]),
        "different numbers": trained._replace(state=trained.state[:2]),
    }
    for message, bad in damaged.items():
        assert any(message in problem for problem in check_trained(BASE, bad)), message


def test_sessions_that_fail_are_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "check_trained", lambda setting, trained: ["broken"])
    with pytest.raises(RuntimeError, match="not saved: broken"):
        trained_sessions(BASE, 1, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_damaged_files_are_not_used(folder, trained, tmp_path):
    good = saved_path(BASE, 3, folder).read_bytes()
    path = saved_path(BASE, 3, tmp_path)
    path.write_bytes(good[:100])
    with pytest.raises(RuntimeError, match="can't be read"):
        trained_sessions(BASE, 3, tmp_path)
    np.savez_compressed(path, **trained._replace(best=trained.best * 0)._asdict())
    with pytest.raises(RuntimeError, match="is damaged"):
        trained_sessions(BASE, 3, tmp_path)
    other = BASE._replace(mu=0.3)  # a file from another market under this name
    saved_path(other, 3, tmp_path).write_bytes(good)
    with pytest.raises(RuntimeError, match="is damaged"):
        trained_sessions(other, 3, tmp_path)


def _priority():
    if hasattr(os, "PRIO_DARWIN_BG"):
        return os.getpriority(os.PRIO_DARWIN_PROCESS, 0)
    return os.nice(0)


def test_background_training_steps_aside_and_changes_nothing(trained, tmp_path):
    with background(1) as pool:
        assert pool.submit(_priority).result() > _priority()
        slow = trained_sessions(BASE, 3, tmp_path, pool)
    assert all(np.array_equal(a, b) for a, b in zip(slow, trained))


def test_code_version_follows_the_training_code(tmp_path, monkeypatch):
    before = sessions._code_version()
    for name in ("market", "grid", "qlearning"):
        changed = tmp_path / f"{name}.py"
        changed.write_text("# changed\n")
        with monkeypatch.context() as patch:
            patch.setattr(sessions, name, SimpleNamespace(__file__=str(changed)))
            assert sessions._code_version() != before

    def train_one(job):
        return None

    monkeypatch.setattr(sessions, "train_one", train_one)
    assert sessions._code_version() != before


def test_a_stopped_save_leaves_nothing_behind_that_looks_finished(tmp_path, monkeypatch):
    def stopped(path, **parts):
        path.write_bytes(b"half")
        raise KeyboardInterrupt

    new = tmp_path / "not" / "there yet"
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", stopped)
        with pytest.raises(KeyboardInterrupt):
            trained_sessions(BASE, 1, new)
    assert not saved_path(BASE, 1, new).exists()
    assert len(trained_sessions(BASE, 1, new).best) == 1


def test_no_sessions_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        trained_sessions(BASE, 0, tmp_path)


def test_prices_are_in_firm_order():
    prices = tables(BASE)[2]
    assert prices[1, 1] > prices[1, 0]  # state 1: only the last firm moves up
