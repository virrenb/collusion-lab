"""Simulate two Q-learning firms and save the data as CSV files in results/.

Run from the project folder: python scripts/make_datasets.py

price_grid.csv    the price menu of each firm
profit_table.csv  both firms' prices and profits for all 225 combinations
q_learning.csv    average prices and profit gain per block of periods

Each session runs for a fixed number of periods. Calvano et al. (2020) instead
stop once strategies have been stable for 100,000 periods, so the profit gains
here are not a replication of theirs.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from collusion_lab.grid import all_choices, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import run_q_learners

SEEDS = range(20)
PERIODS = 4_000_000
BLOCK = 20_000  # every row of q_learning.csv averages this many periods


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
    market = LogitMarket.symmetric(2)
    grid = price_grid(market)
    n_firms, n_prices = grid.shape
    table = profit_table(market, grid)
    firms = np.arange(n_firms)

    menu = pd.DataFrame(grid.T, columns=["price_firm_1", "price_firm_2"])
    menu.to_csv(results / "price_grid.csv", index_label="choice")

    state_prices = grid[firms, all_choices(n_firms, n_prices)]
    state_gain = profit_gain(market, state_prices)
    pd.DataFrame(
        np.column_stack([state_prices, table, state_gain]),
        columns=["price_firm_1", "price_firm_2", "profit_firm_1", "profit_firm_2", "profit_gain"],
    ).to_csv(results / "profit_table.csv", index_label="state")

    sessions = []
    for seed in SEEDS:
        history, _ = run_q_learners(table, n_prices, PERIODS, seed)
        states = history[:, 0].astype(int) * n_prices + history[:, 1]
        prices = state_prices[states].reshape(-1, BLOCK, n_firms).mean(axis=1)
        sessions.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "last_period": np.arange(1, len(prices) + 1) * BLOCK,
                    "price_firm_1": prices[:, 0],
                    "price_firm_2": prices[:, 1],
                    "profit_gain": state_gain[states].reshape(-1, BLOCK).mean(axis=1),
                }
            )
        )
    data = pd.concat(sessions, ignore_index=True)
    data.to_csv(results / "q_learning.csv", index=False)

    first = data[data["last_period"] == BLOCK]["profit_gain"]
    last = data[data["last_period"] == PERIODS]["profit_gain"]
    print(f"Saved 3 files in {results}")
    print(f"Profit gain, first {BLOCK:,} periods: mean {first.mean():.3f}")
    print(f"Profit gain, last {BLOCK:,} periods:  mean {last.mean():.3f}, sd {last.std():.3f}")


if __name__ == "__main__":
    main()
