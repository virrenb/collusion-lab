"""Run the published collusion tests on trained Q-learning agents.

Run from the project folder: python scripts/run_collusion_tests.py

This reports measurements, not verdicts. How often each test is right can only
be judged on agents whose behaviour is known, which is the next step.

TARGETS are from Calvano et al. (2020), online appendix, table A5. The rule for
agreement was written before the first run: our average must be within 3
standard errors of the difference. The paper used 1,000 sessions, and the rule
assumes that they vary as much as ours.

Saves one row per session and firm in results/collusion_tests.csv.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from collusion_lab.deviation import (
    best_repliers,
    force_price,
    full_plan_gain,
    one_change_gain,
    static_best_reply,
)
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import loop_from, next_states
from collusion_lab.sessions import baseline, baseline_setting, tables_of, trained_sessions

SESSIONS = 1000
STANDARD_ERRORS = 3
STEPS = 2  # size of the fixed cut, in positions on the price menu
TARGETS = {
    2: {"rival_change": -0.127, "cut_loses": 0.936, "length": 5.705, "equilibrium": 0.505},
    3: {"rival_change": -0.078, "cut_loses": 0.882, "length": 11.686, "equilibrium": 0.184},
    4: {"rival_change": -0.080, "cut_loses": 0.899, "length": 18.379, "equilibrium": 0.717},
}


@lru_cache(4)  # once per market in each worker process
def best_replier_moves(setting):
    """Return the state that follows each state if every firm is a best replier."""
    _, profits, _, n_prices = tables_of(setting)
    return next_states(best_repliers(profits, n_prices), n_prices)


def measure(job):
    """Run every deviation test on one session, in any market. Return one row per firm."""
    setting, number, best, state = job
    market, profits, prices, n_prices = tables_of(setting)
    n_firms = market.n_firms
    best = best.astype(np.int64)
    follow = next_states(best, n_prices)
    cycle = loop_from(follow, int(state))
    usual = follow[cycle]
    moves = best_replier_moves(setting)
    cartel_prices = market.monopoly_prices()
    rows = []
    for firm in range(n_firms):
        # The menu position closest to the cartel price, for the forced rise.
        menu = np.unique(prices[:, firm])
        cartel = np.abs(menu - cartel_prices[firm]).argmin()
        own = best[firm, cycle]
        reply = static_best_reply(profits, n_prices, usual, firm)
        tests = {
            "cut": reply,
            # The public copy of the authors' code looks up the reply in states
            # 0, 1, ... instead of the states of the loop. Kept for comparison.
            "code": static_best_reply(profits, n_prices, follow[: len(cycle)], firm),
            # Firms at a competitive price already charge their best reply, so the
            # published test pushes them nowhere. A cut of a fixed size does.
            "fixed": np.maximum(own - STEPS, 0),
            "rise": np.maximum(own, cartel),  # firms above it already stay put
        }
        row = {"n_firms": n_firms, "session": number, "firm": firm + 1, "loop": len(cycle)}
        rivals = [i for i in range(n_firms) if i != firm]
        for name, choices in tests.items():
            result = force_price(best, profits, prices, n_prices, cycle, firm, choices)
            # What best repliers would do in the same place: their prices after
            # the forced price, minus their prices without it.
            simple = prices[moves[result.forced]] - prices[moves[usual]]
            row |= {
                f"{name}_push": result.push.mean(),
                f"{name}_before": result.rival_before.mean(),
                f"{name}_after": result.rival_after.mean(),
                f"{name}_simple": simple[:, rivals].mean(),
                f"{name}_loses": (result.gain < 0).mean(),
                f"{name}_gain": result.gain.mean(),
                f"{name}_length": result.length.mean(),
                f"{name}_returned": result.returned.mean(),
            }
        row["is_cut"] = (reply < own).mean()
        one = one_change_gain(best, profits, n_prices, cycle, firm)
        row["one_change"] = one.mean()
        row["best_reply"] = bool(np.all(one < 1e-12))  # smaller is only rounding
        row["full_plan"] = full_plan_gain(best, profits, n_prices, cycle, firm).mean()
        rows.append(row)
    return rows


def reaction(rows, name):
    """Return the rivals' price change per unit of the forced change.

    The first number is for the trained rivals and the second for best repliers
    who face the same prices. 0.3 means they move 30 cents in the same direction
    for every dollar. After a cut, more than the best repliers is a punishment.
    After a rise, a negative number means that the rivals undercut. Both are
    averages over all sessions, and NaN if no price was changed.
    """
    pushed = rows[f"{name}_push"].sum()
    if pushed == 0:
        return np.nan, np.nan
    change = rows[f"{name}_after"] - rows[f"{name}_before"]
    return change.sum() / pushed, rows[f"{name}_simple"].sum() / pushed


def meet_strangers(n_firms, trained):
    """Return the profit gain of each session before and after changing partners.

    Firm 1 of session k meets firm 2 of session k + 1, and so on. Every agent
    keeps its place, because it reads states in firm order. Nobody learns. Each
    firm starts from the price it charged last.
    """
    market, _, prices, n_prices = baseline(n_firms)
    gain = profit_gain(market, prices)
    n_sessions = len(trained.best)
    if n_sessions < n_firms:
        raise ValueError("need at least one session per firm")
    steps = n_prices ** np.arange(n_firms)[::-1]
    last = trained.state[:, None] // steps % n_prices  # every firm's last choice
    before, after = [], []
    for k in range(n_sessions):
        own = next_states(trained.best[k], n_prices)
        before.append(gain[loop_from(own, int(trained.state[k]))].mean())
        source = (k + np.arange(n_firms)) % n_sessions
        mixed = next_states(trained.best[source, np.arange(n_firms)], n_prices)
        start = int(last[source, np.arange(n_firms)] @ steps)
        after.append(gain[loop_from(mixed, start)].mean())
    return np.array(before), np.array(after)


def summarize(rows, name="cut"):
    """Return the four published statistics as {name: (average, standard error)}."""
    by_session = rows.groupby("session").mean(numeric_only=True)
    before, after = by_session[f"{name}_before"], by_session[f"{name}_after"]
    ratio = after.mean() / before.mean()  # as for figure 7 in the public code
    changes = pd.DataFrame(
        {
            "rival_change": ratio - 1 + (after - ratio * before) / before.mean(),
            "cut_loses": by_session[f"{name}_loses"],
            "length": by_session[f"{name}_length"],
            "equilibrium": rows.groupby("session")["best_reply"].all().astype(float),
        }
    )
    return {key: (changes[key].mean(), changes[key].sem()) for key in changes}


def file_name(sessions):
    """Trial runs get their own file, so they can't overwrite the full results."""
    return "collusion_tests.csv" if sessions == SESSIONS else f"collusion_tests-{sessions}.csv"


def main():
    parser = argparse.ArgumentParser(description="Run published collusion tests on Q-learners.")
    parser.add_argument("--sessions", type=int, default=SESSIONS, help="sessions per experiment")
    sessions = parser.parse_args().sessions
    if sessions < max(TARGETS):
        parser.error(f"--sessions must be at least {max(TARGETS)}")
    results = Path(__file__).resolve().parents[1] / "results"

    everything = []
    for n_firms, targets in TARGETS.items():
        trained = trained_sessions(baseline_setting(n_firms), sessions, results)
        jobs = [(baseline_setting(n_firms), k, trained.best[k], trained.state[k]) for k in range(sessions)]
        with ProcessPoolExecutor() as pool:
            parts = pool.map(measure, jobs, chunksize=10)
            rows = pd.DataFrame(row for part in parts for row in part)
        everything.append(rows)

        print(f"\n{n_firms} firms, {sessions} sessions")
        for name, label in (("cut", "as the paper describes"), ("code", "as in the public code")):
            print(f"  Forced cut, {label}")
            for key, (average, error) in summarize(rows, name).items():
                verdict = "can't tell, every session is the same"
                if error > 0:
                    apart = (average - targets[key]) / (error * np.sqrt(1 + sessions / SESSIONS))
                    verdict = "agrees" if abs(apart) <= STANDARD_ERRORS else "DIFFERS"
                    verdict = f"{apart:+5.1f} standard errors  {verdict}"
                print(f"    {key:13}{average:8.3f}  published{targets[key]:8.3f}  {verdict}")
        print("  Rivals' price change per unit of the forced change: trained agents, best repliers")
        for name, label in (("cut", "best-reply cut"), ("fixed", "fixed cut"), ("rise", "rise")):
            trained_change, simple_change = reaction(rows, name)
            print(f"    {label:15}{trained_change:6.2f}{simple_change:6.2f}")
        print(
            f"  Most a firm could gain: one change {rows['one_change'].mean():.2%},"
            f" whole new strategy {rows['full_plan'].mean():.2%}"
        )
        before, after = meet_strangers(n_firms, trained)
        print(f"  Profit gain with own partner {before.mean():.3f}, with strangers {after.mean():.3f}")
    pd.concat(everything, ignore_index=True).to_csv(results / file_name(sessions), index=False)


if __name__ == "__main__":
    main()
