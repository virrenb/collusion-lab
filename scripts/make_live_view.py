"""Build a web page that shows two trained pricing agents competing.

Run from the project folder: python scripts/make_live_view.py
Then open results/live_view.html in a browser. It needs no internet.

Python does all the learning here. The page only looks up each firm's best
choice in its finished strategy, as limit_cycle() does, so learning and random
exploration are off. The sessions are the first ones of the two-firm
replication in replicate_calvano.py, with the same seeds.
"""

import json
from pathlib import Path

import numpy as np

from collusion_lab.grid import all_choices, price_grid, profit_table
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain
from collusion_lab.qlearning import limit_cycle, run_q_learners, run_until_stable

SESSIONS = 8
POINTS = 200  # points in the chart of the learning phase
TEMPLATE = Path(__file__).with_name("live_view.html")


def session_data(number, table, prices):
    """Train one session and return what the page needs to replay it."""
    n_prices = round(len(table) ** 0.5)
    seed = [2, number]
    session = run_until_stable(table, n_prices, seed)
    # run_until_stable() doesn't keep prices. The same seed gives the same session.
    history, q = run_q_learners(table, n_prices, session.periods, seed)
    if not np.array_equal(q, session.q):
        raise RuntimeError("the replayed session differs from the original")
    states = history[:, 0].astype(int) * n_prices + history[:, 1]
    blocks = np.array_split(prices[states], POINTS)
    return {
        "number": number,
        "periods": session.periods,
        "start": int(limit_cycle(session.q, session.state)[0]),
        "best": session.q.argmax(axis=2).tolist(),  # best[firm][state] is a menu position
        "learning": [block.mean(axis=0).round(4).tolist() for block in blocks],
    }


def page_data(n_sessions=SESSIONS):
    market = LogitMarket.symmetric(2)
    grid = price_grid(market)
    table = profit_table(market, grid)
    prices = grid[np.arange(2), all_choices(2, grid.shape[1])]
    return {
        "menu": grid[0].tolist(),  # identical firms, so both have this menu
        "nash": float(market.nash_prices()[0]),
        "cartel": float(market.monopoly_prices()[0]),
        "gain": profit_gain(market, prices).tolist(),  # one value per state
        "sessions": [session_data(number, table, prices) for number in range(n_sessions)],
    }


def main():
    output = Path(__file__).resolve().parents[1] / "results" / "live_view.html"
    output.parent.mkdir(exist_ok=True)
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(page_data()))
    output.write_text(page, encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
