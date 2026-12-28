"""Train many sessions, check them, and save them so each is trained only once."""

import hashlib
import inspect
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from collusion_lab import grid, market, qlearning
from collusion_lab.metrics import profit_gain

MIN_CARTEL_GAIN = 0.05  # my choice, made before any market came near it


class Setting(NamedTuple):
    """One market to train in. Tuples have one entry per firm."""

    a: tuple  # product quality
    costs: tuple
    a0: float = 0.0
    mu: float = 0.25
    stream: int = 0  # another number gives other random numbers


class Trained(NamedTuple):
    """Finished sessions, one per entry on the first axis."""

    best: np.ndarray  # best[session, firm, state]: position on the price menu
    state: np.ndarray  # where each session ended
    periods: np.ndarray
    converged: np.ndarray


def baseline_setting(n_firms):
    """Return the baseline market of Calvano et al. (2020)."""
    firms = market.LogitMarket.symmetric(n_firms)
    return Setting(tuple(map(float, firms.a)), tuple(map(float, firms.costs)), firms.a0, firms.mu)


@cache  # once per worker process
def tables(setting):
    """Return the market, its profits and prices in every state, and the menu size."""
    firms = market.LogitMarket(a=setting.a, costs=setting.costs, a0=setting.a0, mu=setting.mu)
    menu = grid.price_grid(firms)
    n_firms, n_prices = menu.shape
    prices = menu[np.arange(n_firms), grid.all_choices(n_firms, n_prices)]
    return firms, grid.profit_table(firms, menu), prices, n_prices


def baseline(n_firms):
    return tables(baseline_setting(n_firms))


def train_one(job):
    """Train one session and return what the tests need from it."""
    setting, number = job
    _, profits, _, n_prices = tables(setting)
    # NumPy ignores zeros at the end of a seed, so stream 0 is [n_firms, number].
    seed = [len(setting.a), number, setting.stream]
    session = qlearning.run_until_stable(profits, n_prices, seed)
    best = session.q.argmax(axis=2).astype(np.uint8)
    return best, session.state, session.periods, session.converged


def tables_of(setting):
    """Return tables() for any kind of market.

    A DealerSetting brings its own. Setting doesn't, because a change to it would
    mark every agent trained so far as out of date.
    """
    return setting.tables() if hasattr(setting, "tables") else tables(setting)


def train_any(setting, number):
    """Train one session in any kind of market."""
    return setting.train(number) if hasattr(setting, "train") else train_one((setting, number))


def check_setting(setting):
    """Return a list of reasons not to train in this market. Empty means go."""
    try:
        firms, profits, prices, n_prices = tables_of(setting)
        profit_gain(firms, prices)  # raises if Nash and cartel profits coincide
    except ValueError as error:
        return [str(error)]
    problems = []
    if not np.all(np.isfinite(profits)):
        problems.append("some profits are not ordinary numbers")
    if not np.all(prices > getattr(firms, "costs", 0)):  # dealers have no fixed cost
        problems.append("the menu has prices at or below cost")
    if not np.all(firms.nash_prices() < firms.monopoly_prices()):
        problems.append("a firm's cartel price is not above its competitive price")
    nash, cartel = (firms.profits(p).mean() for p in (firms.nash_prices(), firms.monopoly_prices()))
    if cartel < (1 + MIN_CARTEL_GAIN) * nash:
        problems.append(f"a cartel would add less than {MIN_CARTEL_GAIN:.0%} to profits")
    if len(grid.grid_equilibria(profits, n_prices)) == 0:
        problems.append("the price menu has no competitive outcome")
    return problems


def check_trained(setting, trained):
    """Return a list of problems with finished sessions. Empty means none found.

    The last check trains 3 random sessions again. They must repeat exactly.
    """
    _, profits, _, n_prices = tables_of(setting)
    n_states, n_firms = profits.shape
    sessions = len(trained.best)
    if trained.best.shape != (sessions, n_firms, n_states):
        return [f"the strategies have shape {trained.best.shape}"]
    if any(np.shape(part) != (sessions,) for part in trained[1:]):
        return ["the parts have different numbers of sessions"]
    problems = []
    if trained.best.max() >= n_prices:
        problems.append("a strategy uses a price that is not on the menu")
    if trained.state.min() < 0 or trained.state.max() >= n_states:
        problems.append("a session ended in a state that does not exist")
    if not trained.converged.all():
        problems.append(f"{(~trained.converged).sum()} sessions never settled")
    if trained.periods.min() < 100_000:
        problems.append("a session stopped before the stopping rule allows")
    if len({strategies.tobytes() for strategies in trained.best}) < sessions:
        problems.append("some sessions are identical")
    for number in np.random.default_rng().choice(sessions, min(3, sessions), replace=False):
        again = train_any(setting, int(number))
        if not all(np.array_equal(new, old[number]) for new, old in zip(again, trained)):
            problems.append(f"training session {number} again gave another result")
    return problems


def _code_version():
    """Return a short code that changes whenever the training code changes."""
    parts = [Path(module.__file__).read_text() for module in (market, grid, qlearning)]
    # Only these parts of this file change what is trained. The checks don't.
    parts += [inspect.getsource(part) for part in (Setting, tables.__wrapped__, train_one)]
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:10]


def saved_path(setting, sessions, folder):
    n_firms = len(setting.a)
    name = f"trained-{n_firms}-firms-{sessions}-{_code_version()}"
    if setting != baseline_setting(n_firms):
        name += "-" + hashlib.sha256(repr(setting).encode()).hexdigest()[:10]
    return Path(folder) / f"{name}.npz"


def _step_aside():
    """Let everything else on the computer go first."""
    if hasattr(os, "PRIO_DARWIN_BG"):  # macOS: use the slower, power-saving cores
        os.setpriority(os.PRIO_DARWIN_PROCESS, 0, os.PRIO_DARWIN_BG)
    else:
        os.nice(19)


def background(workers):
    """Start a pool of processes that hardly slows other work, but takes longer."""
    return ProcessPoolExecutor(workers, initializer=_step_aside)


def trained_sessions(setting, sessions, folder, pool=None):
    """Return sessions 0, 1, ... in one market, from `folder` if they are there.

    Sessions are checked before they are saved and again when they are loaded.
    The file name contains the code version, so agents trained by older code are
    never reused. pool: for example from background(). Without one, this uses
    every processor core.
    """
    if sessions < 1:
        raise ValueError("need at least one session")
    path = saved_path(setting, sessions, folder)
    if path.exists():
        try:
            with np.load(path) as saved:
                result = Trained(**saved)
        except (zipfile.BadZipFile, EOFError, OSError, TypeError, ValueError) as error:
            raise RuntimeError(f"{path} can't be read. Delete it to train again.") from error
        if problems := check_trained(setting, result):
            raise RuntimeError(f"{path} is damaged: {'; '.join(problems)}")
        return result
    if problems := check_setting(setting):
        raise ValueError(f"not trained: {'; '.join(problems)}")
    jobs = [(setting, number) for number in range(sessions)]
    if pool is None:
        with ProcessPoolExecutor() as own_pool:
            rows = list(own_pool.map(train_one, jobs))
    else:
        rows = list(pool.map(train_one, jobs))
    result = Trained(*(np.array(column) for column in zip(*rows)))
    if problems := check_trained(setting, result):
        raise RuntimeError(f"trained, but not saved: {'; '.join(problems)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(unfinished, **result._asdict())
    unfinished.replace(path)  # so that a stopped run can't leave half a file
    return result
