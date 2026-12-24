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
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from collusion_lab.grid import all_choices, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import limit_cycle, run_until_stable

TARGETS = {2: 0.849, 3: 0.643, 4: 0.559}
TOLERANCE = 0.015
SESSIONS = 1000


@cache  # once per worker process
def tables(n_firms):
    """Return the profits and the profit gain in every state."""
    market = LogitMarket.symmetric(n_firms)
    grid = price_grid(market)
    n_prices = grid.shape[1]
    prices = grid[np.arange(n_firms), all_choices(n_firms, n_prices)]
    return profit_table(market, grid), profit_gain(market, prices), n_prices


def run_session(job):
    n_firms, number = job
    profits, gain, n_prices = tables(n_firms)
    # Both numbers go into the seed, so no two sessions share random numbers.
    session = run_until_stable(profits, n_prices, seed=[n_firms, number])
    cycle = limit_cycle(session.q, session.state)
    return {
        "n_firms": n_firms,
        "session": number,
        "profit_gain": gain[cycle].mean(),
        "cycle_length": len(cycle),
        "periods": session.periods,
        "converged": session.converged,
    }


def file_name(sessions):
    """Trial runs get their own file, so they can't overwrite the full results."""
    return "replication.csv" if sessions == SESSIONS else f"replication-{sessions}-sessions.csv"


def main():
    parser = argparse.ArgumentParser(description="Replicate Calvano et al. (2020), table A5.")
    parser.add_argument("--sessions", type=int, default=SESSIONS, help="sessions per experiment")
    sessions = parser.parse_args().sessions
    if sessions < 2:
        parser.error("--sessions must be at least 2")

    jobs = [(n_firms, number) for n_firms in TARGETS for number in range(sessions)]
    with ProcessPoolExecutor() as pool:
        data = pd.DataFrame(pool.map(run_session, jobs))
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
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
