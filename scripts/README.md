# Scripts

These are the programs you run. Each uses the toolkit in `src/collusion_lab` and saves its output in `results/`, or in `data/` for the real markets. Both are created on your computer and are not on GitHub. Run them from the main project folder.

| File | What it does | What it saves |
|---|---|---|
| `replicate_calvano.py` | Trains 1,000 sessions each with 2, 3 and 4 firms, and compares the average profit gains with those published by Calvano et al. (2020). | `replication.csv` |
| `run_collusion_tests.py` | Runs the collusion tests on those trained agents: forced price cuts and rises, the best possible deviation, and new opponents. It compares four results with the paper and prints which ones differ. | `collusion_tests.csv` |
| `train_agents.py` | Trains agents in many markets with different costs, qualities and degrees of competition. It runs in the background, so other work goes first, and continues where it stopped. | one file per market, and `training_log.csv` |
| `make_datasets.py` | Simulates 20 short sessions and saves the data, for looking at in a spreadsheet. | `price_grid.csv`, `profit_table.csv`, `q_learning.csv` |
| `make_live_view.py` | Trains a few pairs of agents and builds a web page where you can watch them set prices and force one to change its price. | `live_view.html` |
| `live_view.html` | The empty template for that page. Opening it directly shows no data; run `make_live_view.py` first. | |

For markets built from real data, run these in order, for fuel, stock trading or both:

| File | What it does | What it saves |
|---|---|---|
| `fetch_fuel_prices.py` | Downloads the daily price of every fuel station in Western Australia, and the wholesale prices. | files in `data/raw/` |
| `fetch_trading_firms.py` | Downloads the monthly reports of firms that fill small investors' stock orders. | files in `data/raw_finance/` |
| `build_fuel_database.py` | Puts the fuel prices in a database and measures every price cycle. | `data/market.db` |
| `build_finance_database.py` | Puts the reports in a database, and tests how well the model explains each firm's market share. | `data/finance.db` |
| `train_on_real_markets.py` | Builds a market from each suburb or stock, trains agents in it until a set time, and runs the collusion tests on them. It continues where it stopped. | the agents and results, in the same databases |
| `make_market_view.py` | Builds a web page with a 3D map of every price combination, the trained agents and the real data they were set up with. Press F for a full-screen show. | `market_view/index.html` |
| `market_view.html` | The empty template for that page. | |

For the made-up dealer markets, no real data are needed:

| File | What it does | What it saves |
|---|---|---|
| `train_dealers.py` | Trains agents that choose half-spreads in eight dealer markets and runs the collusion tests on them. Markets that fail the checks are kept with the reason. | `data/dealers.db` |

`replicate_calvano.py` and `run_collusion_tests.py` can take a while the first time, because they train all the agents. After that they reuse the saved ones. Add `--sessions 20` for a quick trial. Trial results go in their own file, so they can't replace the full ones.
