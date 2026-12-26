"""Train pricing agents in many different markets, ready for the collusion tests.

Run from the project folder: python scripts/train_agents.py --markets 20

The trainer draws markets and trains agents in them. The supervisor, which is
check_setting() and check_trained() in sessions.py, decides what may be used:
markets that fail are never trained in, and sessions that fail are never saved.
Finished markets are kept, so a stopped run continues where it left off.

It runs in the background, so other work on the computer goes first. results/training_log.csv lists what happened.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from collusion_lab.sessions import Setting, background, check_setting, saved_path, trained_sessions


def draw_market(number, n_firms=2):
    """Return market `number`. The same number always gives the same market.

    Firms differ in quality and cost. A small mu means that buyers switch
    easily. The ranges are my choice, around the baseline of Calvano et al.
    (2020): quality 2, cost 1 and mu 0.25.
    """
    rng = np.random.default_rng([2026, n_firms, number])
    costs = rng.uniform(0.8, 1.2, n_firms)
    quality = costs + rng.uniform(0.8, 1.2, n_firms)
    mu = rng.uniform(0.15, 0.40)
    rounded = (tuple(float(x) for x in np.round(part, 3)) for part in (quality, costs))
    return Setting(*rounded, a0=0.0, mu=float(round(mu, 3)), stream=number + 1)


def main():
    cores = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description="Train agents in many markets.")
    parser.add_argument("--markets", type=int, default=20)
    parser.add_argument("--sessions", type=int, default=20, help="sessions per market")
    parser.add_argument("--firms", type=int, default=2)
    parser.add_argument("--workers", type=int, default=max(1, cores // 2))
    options = parser.parse_args()
    if min(options.markets, options.sessions, options.workers) < 1 or options.firms < 2:
        parser.error("need at least 1 market, session and worker, and 2 firms")
    results = Path(__file__).resolve().parents[1] / "results"

    log = []
    with background(options.workers) as pool:  # one pool, because starting one takes seconds
        for number in range(options.markets):
            setting = draw_market(number, options.firms)
            path = saved_path(setting, options.sessions, results)
            status, start = "already trained" if path.exists() else "trained", time.perf_counter()
            if problems := check_setting(setting):
                status = "market rejected: " + "; ".join(problems)
            else:
                try:
                    trained_sessions(setting, options.sessions, results, pool)
                except RuntimeError as error:
                    status = str(error)
            seconds = time.perf_counter() - start
            log.append({"market": number, **setting._asdict(), "status": status, "file": path.name})
            print(f"market {number}: {status} ({seconds:.1f} s)", flush=True)
            pd.DataFrame(log).to_csv(results / "training_log.csv", index=False)
    good = sum(row["status"] in ("trained", "already trained") for row in log)
    print(f"{good} of {len(log)} markets are ready")
    if good < len(log):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
