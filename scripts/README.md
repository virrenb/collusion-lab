# Scripts

These are the programs you run. Each uses the toolkit in `src/collusion_lab` and saves its output in `results/`, which is created on your computer and is not on GitHub. Run them from the main project folder.

| File | What it does | What it saves |
|---|---|---|
| `replicate_calvano.py` | Trains 1,000 sessions each with 2, 3 and 4 firms, and compares the average profit gains with those published by Calvano et al. (2020). | `replication.csv` |
| `run_collusion_tests.py` | Runs the collusion tests on those trained agents: forced price cuts and rises, the best possible deviation, and new opponents. It compares four results with the paper and prints which ones differ. | `collusion_tests.csv` |
| `train_agents.py` | Trains agents in many markets with different costs, qualities and degrees of competition. It runs in the background, so other work goes first, and continues where it stopped. | one file per market, and `training_log.csv` |
| `make_datasets.py` | Simulates 20 short sessions and saves the data, for looking at in a spreadsheet. | `price_grid.csv`, `profit_table.csv`, `q_learning.csv` |
| `make_live_view.py` | Trains a few pairs of agents and builds a web page where you can watch them set prices and force one to change its price. | `live_view.html` |
| `live_view.html` | The empty template for that page. Opening it directly shows no data; run `make_live_view.py` first. | |

The first two can take a while the first time, because they train all the agents. After that they reuse the saved ones. Add `--sessions 20` for a quick trial. Trial results go in their own file, so they can't replace the full ones.
