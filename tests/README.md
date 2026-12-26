# Tests

These files check that the code gives the right answers. Run them all with `pytest` from the main project folder. GitHub also runs them after every push.

| File | What it checks |
|---|---|
| `test_market.py` | Market shares, profits, buyers' benefit, and the competitive and cartel prices. It compares them with formulas worked out by hand, with a separate solver and with the paper. |
| `reference_solver.py` | Not a test, but that separate solver. It is slow, works with 60 digits, and shares no code with the toolkit. |
| `test_metrics.py` | The profit gain is 0 at competitive prices and 1 at cartel prices, and unclear cases are refused. |
| `test_published.py` | Numbers printed in three research papers. If one fails, the code is wrong, not the number. |
| `test_grid.py` | The price menu, the numbering of states, and the competitive outcomes on the menu. |
| `test_qlearning.py` | The learning rule against hand calculations, that the fast and slow versions give identical prices, and that sessions stop exactly when they should. |
| `test_simulate.py` | Replaying trained agents, forcing a price for one period, and hiding past prices. |
| `test_sessions.py` | Saved agents are exactly the trained ones, and damaged files and unusable markets are refused. |
| `test_deviation.py` | The collusion tests, on small games solved by hand and against playing every period out. |
| `test_run_collusion_tests.py` | The averages and comparisons in the script. For example, simple competitive agents must never count as punishing. |
| `test_replicate.py` | A trial run can't overwrite the full replication results. |
| `test_live_view.py` | The web page replays the same strategies that were trained. |
