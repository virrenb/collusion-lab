# collusion-lab

When a test says that pricing algorithms are colluding, how often is it wrong?

This Python toolkit is being built to answer that. The plan is to run published collusion tests on pricing agents whose behaviour is known in advance, and to report each test's false alarms and misses.

**Status:** early development. The market model, Q-learning agents and five published collusion tests work, and the main profit gains of Calvano et al. (2020) are replicated. How often each test is wrong has not been measured yet.

## What's in this folder

Each folder has its own page that explains every file in it.

| Name | What it is |
|---|---|
| [`src/collusion_lab`](src/collusion_lab) | The toolkit: the market, the learning agents and the collusion tests |
| [`scripts`](scripts) | The programs you run to train agents, repeat the published results and run the tests |
| [`tests`](tests) | Checks that the code gives the right answers |
| `.github/workflows/tests.yml` | Tells GitHub to run those checks after every push |
| `requirements.txt` | The exact version of every Python package used |
| `pyproject.toml` | The project's name, Python version and settings, so that `pip` can install it |
| `.gitignore` | Files that stay off GitHub, such as `results/` |
| `LICENSE` | The MIT license: anyone may use this code if they keep the notice |

## Installation

Requires Python 3.13.

```bash
git clone https://github.com/virrenb/collusion-lab.git
cd collusion-lab
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Example

```python
from collusion_lab.market import LogitMarket
from collusion_lab.metrics import profit_gain

# Two identical firms with the baseline parameters of Calvano et al. (2020)
market = LogitMarket.symmetric(2)

print(market.nash_prices())      # [1.47292666 1.47292666]
print(market.monopoly_prices())  # [1.92498092 1.92498092]

# One row per period, one column per firm
price_history = [[1.5, 1.5], [1.7, 1.7], [1.9, 1.9]]
print(profit_gain(market, price_history))  # [0.09801181 0.70932724 0.99605279]
```

Higher prices also affect buyers and individual firms:

```python
from collusion_lab.metrics import profit_change

nash, cartel = market.nash_prices(), market.monopoly_prices()

# What cartel prices cost each potential buyer, in price units
print(market.consumer_surplus(nash) - market.consumer_surplus(cartel))  # 0.38801966340715904

# Each firm's profit compared with Nash: here the first firm loses
print(profit_change(market, [1.925, 1.6]))  # [-0.05195062  0.18401072]
```

Firms can also differ in quality and cost:

```python
market = LogitMarket(a=[2.0, 2.3, 1.8], costs=[1.0, 1.1, 0.9], a0=0.0, mu=0.25)
```

Two Q-learning agents can compete in that market:

```python
from collusion_lab.grid import price_grid, profit_table
from collusion_lab.qlearning import run_q_learners

market = LogitMarket.symmetric(2)
grid = price_grid(market)  # 15 prices per firm
history, q = run_q_learners(profit_table(market, grid), n_prices=15, periods=100_000, seed=0)
print(history.shape)  # (100000, 2): each firm's position on its price menu
```

`collusion_lab.simulate.play` runs any mix of agents, including your own. It is slower, and a test checks that both give identical prices for Q-learners with the same seed.

The same module has `FixedStrategy` to replay a trained agent without further learning, `ForcedOnce` to force its price for one period, and `NoMemory` to hide past prices from it.

To watch two trained agents, and force one to change its price, build a web page and open `results/live_view.html`:

```bash
python scripts/make_live_view.py
```

To simulate 20 sessions and save them as CSV files in `results/`:

```bash
python scripts/make_datasets.py
```

## Replication of Calvano et al. (2020)

Average profit gain over 1,000 sessions per row, with learning rate 0.15 and exploration decay 4e-6. A session ends once no firm's best choice has changed for 100,000 periods.

| Firms | This code | Published (table A5) | Difference | In standard errors | Standard deviation across sessions | Random play |
|---|---|---|---|---|---|---|
| 2 | 0.845 | 0.849 | -0.004 | -0.8 | 0.117 | 0.497 |
| 3 | 0.643 | 0.643 | -0.000 | -0.1 | 0.046 | 0.399 |
| 4 | 0.560 | 0.559 | +0.001 | +0.3 | 0.052 | 0.337 |

The standard errors assume that the published sessions vary as much as these do. "Random play" is the average gain, calculated with this code, when every firm picks its price at random.

All 3,000 sessions settled. The tolerance of 0.015 was chosen before the full run, from the standard deviation of 0.112 that the paper reports for two firms. The paper gives none for 3 and 4 firms, where sessions vary less, so the same tolerance is a looser check there: about 7 and 6 standard errors, against 3 for two firms. Small pilot runs had already come out close to the targets.

To repeat it (about 10 minutes on a 10-core laptop, longer on others):

```bash
python scripts/replicate_calvano.py
```

Add `--sessions 20` for a quick trial, which is saved in a separate file.

## Collusion tests

`collusion_lab.deviation` pushes trained agents off their usual path, with learning switched off, and measures what happens:

| Test | Question | Source |
|---|---|---|
| Price level | How far are profits above the competitive level? | Calvano et al. (2020) |
| Forced cut | If one firm cuts its price for one period, do its rivals cut too, and does the cut lose money? | Calvano et al. (2020) |
| Forced rise | How do rivals react to a higher price? | a variant of the forced cut |
| Best deviation | How much could a firm gain by changing one choice (`one_change_gain`), or its whole strategy (`full_plan_gain`)? | Calvano et al. (2020); Lopes de Moraes and De-Losso (2026) |
| New opponents | Do high prices survive when agents meet partners they never trained with? | Calvano et al. (2020); Lopes de Moraes and De-Losso (2026) |

The published forced cut goes to the price that earns most in that one period. Firms that already compete charge that price, so it leaves them where they are. The script therefore also forces a cut of two steps on the price menu, and compares the rivals with best repliers facing the same prices, a comparison also used by Tran and Yu (2026).

Results for the trained agents of the replication, 1,000 sessions per column:

| | 2 firms | 3 firms | 4 firms |
|---|---|---|---|
| Rivals' price change after a forced cut (published) | -0.128 (-0.127) | **-0.095 (-0.078)** | **-0.103 (-0.080)** |
| Cuts that lose money (published) | 0.941 (0.936) | 0.891 (0.882) | **0.918 (0.899)** |
| Periods until play settles again (published) | 5.8 (5.7) | 11.9 (11.7) | 19.1 (18.4) |
| Sessions where no single change pays (published) | 0.490 (0.505) | 0.177 (0.184) | 0.730 (0.717) |
| Rivals' change per unit of a two-step cut: trained / best repliers | 2.90 / 0.42 | 1.73 / 0.22 | 1.72 / 0.20 |
| Rivals' change per unit of a rise: trained / best repliers | -1.15 / 0.35 | -0.63 / 0.14 | -0.56 / 0.04 |
| Most a firm could gain: one change / whole strategy | 0.2% / 16.5% | 0.4% / 25.7% | 0.1% / 17.0% |
| Profit gain: usual partners / new partners | 0.845 / 0.156 | 0.643 / 0.207 | 0.560 / 0.139 |

**Bold numbers do not match the paper.** The rule, written before the first run, allows 3 standard errors of the difference. With 3 and 4 firms, rivals react more strongly here than in table A5, and the reason is not known. The paper's own graph for 3 firms (figure A14) shows a drop of about 10%, which is closer to the result here than to the 7.8% in its table. There is no such graph for 4 firms. Everything else in the first four rows agrees.

These are measurements, not verdicts. Trained agents have no known correct answer, so they can't show how often a test is wrong.

To repeat them:

```bash
python scripts/run_collusion_tests.py
```

`scripts/train_agents.py` trains agents in markets with other costs, qualities and degrees of competition. It checks every market before training and every result before saving it, and runs in the background so that other work goes first.

## Model

Buyers choose one of the N products or buy nothing. Firm i's market share is

```
s_i = exp((a_i - p_i) / mu) / (sum_j exp((a_j - p_j) / mu) + exp(a0 / mu))
```

| Symbol | Meaning |
|---|---|
| `p_i` | price |
| `a_i` | product quality |
| `a0` | value of buying nothing |
| `mu` | product differentiation; a small value means close substitutes |

The profit gain index is

```
gain = (profit - nash_profit) / (cartel_profit - nash_profit)
```

where each profit is the average per firm. It is 0 at Nash prices and 1 at cartel prices.

The exact Nash price is not on the baseline price grid, so agents that compete fully do not score exactly 0. With two firms, the grid has two competitive outcomes, with gains of -0.024 and +0.117. With 3 and 4 firms it has one, with gains of -0.022 and -0.021. `collusion_lab.grid.grid_equilibria` finds them.

## Limitations

- This is a controlled test environment, not a forecast of real market prices.
- A high profit gain does not prove collusion. Two firms choosing at random from the price grid of Calvano et al. (2020) already average about 0.50 (den Boer et al., 2022).
- `scripts/make_datasets.py` runs sessions for a fixed number of periods, not until strategies are stable, so its profit gains are not the replication.
- Matching the average profit gain does not prove that every setting is right. For two firms, 1,000 sessions with the exploration decay doubled (0.849), or with a price grid that stops at the Nash and cartel prices (0.858), also land within the tolerance. A learning rate of 0.10 instead of 0.15 does not (0.867).
- Only the average profit gains for 2, 3 and 4 identical firms are replicated, at one learning rate and one exploration rate.
- The reaction to a forced cut matches the paper for 2 firms, but not for 3 and 4 (see above).
- "No single change pays" is weaker than a best response: it assumes the firm goes back to its old strategy afterwards. Changing the whole strategy would pay in almost every session.
- New opponents are tested with learning switched off. In the paper's version they keep learning.
- Each firm sells one product and has unlimited capacity.
- `profit_gain` raises a `ValueError` when Nash and cartel profits are almost equal, because the index would be rounding noise.

## Tests

```bash
pytest
```

The tests check both solvers against numerical optimization and compare results with numbers printed in Calvano et al. (2020), Johnson et al. (2021) and den Boer et al. (2022).

## Roadmap

- [x] Logit market with Nash and cartel benchmarks
- [x] Profit gain, profit change per firm and consumer surplus
- [x] Q-learning agents
- [x] One interface for plugging in other agents
- [x] Replication of the average profit gains in Calvano et al. (2020)
- [x] Published collusion tests: price level, forced price cuts and rises, best deviation, new opponents
- [ ] False-alarm and miss rates on agents with known behaviour

## How this was built

Built with AI assistance for code, tests and research.

## Related projects

- [otawfik/collusion-lab](https://github.com/otawfik/collusion-lab), a separate project with the same name: a replication of Calvano et al. (2020) with extensions, including a price-based detector and how often it wrongly flags competitive firms
- [kmfrick/price_simulator](https://github.com/kmfrick/price_simulator): a simulator for pricing algorithms

## References

- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial Intelligence, Algorithmic Pricing, and Collusion. *American Economic Review*, 110(10), 3267–3297. https://doi.org/10.1257/aer.20190623
- den Boer, A. V., Meylahn, J. M., & Schinkel, M. P. (2022). Artificial Collusion: Examining Supracompetitive Pricing by Q-learning Algorithms. Tinbergen Institute Discussion Paper 2022-067. https://papers.tinbergen.nl/22067.pdf
- Johnson, J. P., Rhodes, A., & Wildenbeest, M. (2021). Platform Design When Sellers Use Pricing Algorithms. TSE Working Paper 1146, July 2021 version. Later published in *Econometrica*, 91(5), 1841–1879 (2023). https://doi.org/10.3982/ECTA19978

Related work on testing for algorithmic collusion:

- Lopes de Moraes, K., & De-Losso, R. (2026). Algorithmic Collusion Without Deterrence. https://arxiv.org/abs/2610.21867
- Tran, H., & Yu, H. (2026). Is Anyone Enforcing the Cartel? https://arxiv.org/abs/2610.28787
- Tailor, O. (2025). Audit the Whisper: Detecting Steganographic Collusion in Multi-Agent LLMs. https://arxiv.org/abs/2510.04303
