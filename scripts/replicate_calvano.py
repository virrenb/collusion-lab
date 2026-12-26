"""Replicate the profit gains of Calvano et al. (2020) for 2, 3 and 4 firms.

Run from the project folder: python scripts/replicate_calvano.py

Targets: online appendix, table A5. Each experiment is 1,000 sessions at
alpha = 0.15 and beta = 4e-6. A session ends once strategies have been stable
for 100,000 periods. Its profit gain is the average over the price cycle that
the final strategies settle into. Sessions that hit the period limit count too,
as in the authors' own code. Session lengths include the 100,000 stable periods.

TOLERANCE was chosen before the full run, though small pilot runs had already
come out close. It must not be changed to make a result pass. The paper reports
a standard deviation of 0.112 across two-firm sessions. The difference between
two independent averages of 1,000 sessions then has a standard error of
0.112 * sqrt(2 / 1000) = 0.005. The tolerance is three of those. The paper gives no standard deviation for 3 and 4 firms. The
same tolerance is used there, and it is looser if those sessions vary less.
"Within tolerance" means consistent with the paper to about 0.015, not equal.

Saves one row per session in results/replication.csv. A run with another number
of sessions gets its own file, such as results/replication-20-sessions.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import loop_from, next_states
from collusion_lab.sessions import baseline, baseline_setting, trained_sessions

TARGETS = {2: 0.849, 3: 0.643, 4: 0.559}
TOLERANCE = 0.015
SESSIONS = 1000


def measure(n_firms, trained):
    """Return one row per session."""
    market, _, prices, n_prices = baseline(n_firms)
    gain = profit_gain(market, prices)
    cycles = [
        loop_from(next_states(best, n_prices), int(state))
        for best, state in zip(trained.best, trained.state)
    ]
    return pd.DataFrame(
        {
            "n_firms": n_firms,
            "session": range(len(cycles)),
            "profit_gain": [gain[cycle].mean() for cycle in cycles],
            "cycle_length": [len(cycle) for cycle in cycles],
            "periods": trained.periods,
            "converged": trained.converged,
        }
    )


def file_name(sessions):
    """Trial runs get their own file, so they can't overwrite the full results."""
    return "replication.csv" if sessions == SESSIONS else f"replication-{sessions}-sessions.csv"


def main():
    parser = argparse.ArgumentParser(description="Replicate Calvano et al. (2020), table A5.")
    parser.add_argument("--sessions", type=int, default=SESSIONS, help="sessions per experiment")
    sessions = parser.parse_args().sessions
    if sessions < 2:
        parser.error("--sessions must be at least 2")

    results = Path(__file__).resolve().parents[1] / "results"
    tables = [measure(n, trained_sessions(baseline_setting(n), sessions, results)) for n in TARGETS]
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(results / file_name(sessions), index=False)

    print(f"{sessions} sessions per experiment, tolerance {TOLERANCE}")
    if sessions != SESSIONS:
        print(f"The tolerance assumes {SESSIONS} sessions, so this is only a trial run.")
    for n_firms, target in TARGETS.items():
        runs = data[data["n_firms"] == n_firms]
        gain = runs["profit_gain"]
        gap = gain.mean() - target
        verdict = "within" if abs(gap) <= TOLERANCE else "OUTSIDE"
        # The published average is uncertain too. Assume its sessions vary as much as ours.
        errors = gap / (gain.sem() * np.sqrt(2))
        print(
            f"{n_firms} firms: gain {gain.mean():.4f}, published {target}, {verdict} tolerance"
            f" ({errors:+.1f} standard errors apart, sd {gain.std():.3f},"
            f" {runs['converged'].sum()}/{len(runs)} settled,"
            f" {runs['periods'].mean() / 1e6:.2f}m periods on average)"
        )


if __name__ == "__main__":
    main()
