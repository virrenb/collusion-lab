# collusion-lab

**When a test says that pricing algorithms are colluding, how often is it wrong?**

Many shops, hotels and petrol stations let software set their prices. In simulations, such programs can learn to keep prices high together, even though nobody told them to and they never exchange a message. Researchers have proposed tests to catch this. But a test can also accuse programs that compete honestly, or miss ones that don't.

This project builds a small simulated market, trains pricing programs in it, and runs the published tests on them. The last step, still to come, is to run the tests on programs whose behaviour is known in advance and count the mistakes.

You don't need any economics or programming to follow [the theory](#the-theory-step-by-step). It starts from zero, and there is a [glossary](#glossary) at the end.

## The main idea in one picture

![Two agents charge about 1.82 and 1.85. Firm 1 is forced down to 1.54 for one period. Firm 2 answers by dropping to 1.62, and four periods after the cut both are back at their old prices.](docs/forced-cut.png)

Two trained programs (the blue and orange lines) sell competing products. Nobody told them which prices to charge. They settled on prices close to what a cartel would charge, far above the competitive price.

In the grey period, the blue one is forced to cut its price. One period later the orange one cuts too, and the blue one goes even lower. Within four periods both are back at their old high prices, but the blue one has earned less than if it had never cut. That looks like punishment followed by forgiveness, which is how a human cartel keeps its members in line.

This is one pair, chosen because its prices are easy to read. The averages over 1,000 pairs are [below](#collusion-tests).

## What it has found so far

- **The programs do learn high prices.** Two of them end up 84% of the way from competitive to cartel profits, on average over 1,000 runs. The published figure is 85%. With three and four firms the results also match the paper (Calvano et al., 2020).
- **High profits alone prove little.** Two firms that pick prices completely at random already score about 50% on the same scale.
- **They react to price cuts.** When one of two firms is forced to cut its price, the other cuts too, and the cut loses money in 94% of cases. With three and four firms the reaction is stronger here than in the paper, and the reason isn't known yet.
- **The high prices depend on the partner.** Paired with a program it never trained with, the score falls from 84% to 16%.

**Not known yet:** how often each test is wrong. That is the question this project is named after, and it needs programs whose behaviour is known in advance.

## The theory, step by step

### 1. Why competitors would like to keep prices high, and why it is hard

Imagine two firms selling similar products. Each unit costs 1.00 to make. The table shows what each firm earns per potential buyer in this project's standard market:

| Situation | Firm 1's price | Firm 2's price | Firm 1 earns | Firm 2 earns |
|---|---|---|---|---|
| Both compete | 1.47 | 1.47 | 0.223 | 0.223 |
| Both keep prices high | 1.92 | 1.92 | 0.337 | 0.337 |
| Firm 1 cheats | 1.66 | 1.92 | **0.412** | 0.201 |

Together they earn the most when both charge 1.92. But then each is tempted to undercut the other: firm 1 would earn 22% more by dropping to 1.66, while firm 2 loses 40%. If both think that way, prices fall until nobody gains from another change, at 1.47.

This is the *prisoner's dilemma*. Each firm does what is best for itself, and both end up with less than they could have had. Buyers benefit, which is why competition is good for them.

### 2. The two reference prices

Everything in this project is measured between those two points:

- **The competitive price** (1.47), also called the *Nash equilibrium*. Each firm charges what is best for it, given what the others charge, so no firm wants to move on its own. It is still above the cost of 1.00, because the products differ and not every buyer switches to the cheapest.
- **The cartel price** (1.92), also called the *monopoly price*. The firms act like one company and choose the prices that earn the most in total.

### 3. How buyers choose

Every buyer picks one product or buys nothing. A cheaper or better product attracts more buyers, but not all of them, because people have their own tastes. Economists call this *logit demand*. When both firms charge 1.47, each gets 47% of the buyers and 6% buy nothing. At 1.92 each gets 36%, and 27% buy nothing.

So high prices hurt twice: those who buy pay more, and some no longer buy at all. The exact formula is under [the model](#the-model-in-formulas).

### 4. One number for "how collusive"

Prices from different markets are hard to compare, so researchers use the *profit gain*:

```
profit gain = (actual profit - competitive profit) / (cartel profit - competitive profit)
```

0 means the firms earn what competitors would earn. 1 means they earn as much as a perfect cartel. A gain of 0.84 is 84% of the way.

### 5. How the programs learn

The programs, called *agents*, use **Q-learning**, a simple form of learning by trial and error. An agent is never told about costs, buyers or economics. It has a menu of 15 prices and a big table of scores. As in the paper, each score starts at what that price would earn on average against rivals who pick at random.

- **What it sees:** the prices all firms charged last period. With two firms and 15 prices each, there are 15 × 15 = 225 possible situations.
- **What it remembers:** for every situation and every price, one score: how much profit it expects from now on if it picks that price. That makes 225 × 15 = 3,375 scores.
- **What it does:** it usually picks the price with the best score, and sometimes a random one, to find out whether something else works better.
- **How it learns:** after every period it moves one score a little towards what just happened.

That last step is a single formula:

```
new score = 0.85 × old score + 0.15 × (profit now + 0.95 × best score in the new situation)
```

For example, say the old score is 5.00, the agent earns 0.30, and the best score in the new situation is 5.20. It has just learned that the choice was worth 0.30 + 0.95 × 5.20 = 5.24. The new score is 0.85 × 5.00 + 0.15 × 5.24 = 5.036, a small step up.

The two numbers in the formula have names:

- **Learning rate, 0.15:** how much a new experience counts against older ones.
- **Discount factor, 0.95:** how much the agent cares about the future. Profit next period counts 95% as much as profit now. An agent that ignored the future would have no reason to fear punishment.

At the start every choice is random. The random share shrinks steadily: 37% after 250,000 periods, 2% after a million. Learning counts as finished when no agent's favourite price has changed, in any situation, for 100,000 periods in a row. With two firms that takes about 1.9 million periods on average.

### 6. How programs can "collude" without talking

In step 1, cheating paid off because the story ended there. When firms meet again and again, there is a tomorrow, and cheating can be punished.

With the numbers from step 1, cheating once earns an extra 0.074. If the other firm then answers by competing for good, the cheater loses 0.115 in every later period. Cheating would only pay for a firm that values next period's profit at less than about 39% of today's. The agents here use 95%.

The agents can discover this by accident. Each one sees last period's prices, so it can learn "if my rival was cheap, I go cheap too". Once both have learned that, a one-time price cut usually loses money, and high prices can last. Nobody agreed to anything. Because laws against price fixing are mostly about *agreements* between companies, this is hard to deal with legally.

### 7. How tests look for it, and how they go wrong

High prices are only a hint. They can also come from high costs, few competitors or programs that learned badly. So the better tests ask *why* prices stay high: does something bad happen to a firm that cuts its price?

The basic test forces one agent to cut its price for a single period and watches the others. There is a trap here, too. A firm that competes honestly may also lower its price after a rival's cut, simply because that is now its best choice. So this project compares every reaction with that of a *best replier*: a firm that only thinks about its profit in the current period and never punishes anyone. Only a cut beyond that looks like punishment. This compares how far prices move, not how low they end up: a trained agent starts from a higher price, so it can fall further and still charge more than a best replier would.

A test can be wrong in two ways:

| | The agents really compete | The agents really collude |
|---|---|---|
| **Test says "colluding"** | false alarm: an honest firm is accused | correct |
| **Test says "competing"** | correct | miss: a cartel gets away |

To count these mistakes you must know the truth beforehand. You rarely know it for real companies, and you don't know it for agents that taught themselves. That is why the last step uses agents with simple written rules, such as "always charge the competitive price" or "copy the rival's last price". Each gets two labels before any test runs: are its prices above the competitive level, and does it punish a price cut by more than a best replier would?

## Replication of Calvano et al. (2020)

Before trusting new results, the code has to reproduce known ones. This table repeats the main experiment of Calvano et al. (2020), whose market and agents this project uses.

Average profit gain over 1,000 sessions per row. A session is one complete run, from untrained agents to agents that have settled. The settings are those of the paper, with learning rate 0.15 and exploration decay 4e-6. A session ends once no firm's best choice has changed for 100,000 periods.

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

Results for the trained agents of the replication, 1,000 sessions per column. A change of -0.128 means that the rivals lower their prices by 0.128 on average.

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

How to read the rows on rivals: when a firm in a two-firm market is forced to cut its price by about 0.08 (two steps on the menu), a trained rival cuts by about 0.22 on average, while a best replier would cut by about 0.03. Larger cuts don't get proportionally larger reactions. Trained agents also react to a price *rise* by going lower, where best repliers would go up a little.

These are measurements, not verdicts. Trained agents have no known correct answer, so they can't show how often a test is wrong.

To repeat them:

```bash
python scripts/run_collusion_tests.py
```

`scripts/train_agents.py` trains agents in markets with other costs, qualities and degrees of competition. It checks every market before training and every result before saving it, and runs in the background so that other work goes first.

## Real markets

The standard market is made up. To see what agents do in more realistic ones, a newer part of the project builds markets from public data and trains agents in each:

| | Fuel | Stock trading |
|---|---|---|
| Source | FuelWatch, Government of Western Australia: every station's daily price since 2022 | Monthly SEC Rule 605 reports of six firms that fill small investors' stock orders, from August 2026 |
| One market | Two or three brands in one Perth suburb, in one quarter, with one station each | The two or three firms that filled the most shares of one stock, in one month |
| What the real data decide | Each brand's average price, and one wholesale cost for all | How the filled shares split between the firms |

**What the real data do and don't do.** They only set up the market: how many firms there are (at most three) and how much they differ. The agents then learn by playing against each other. They never see the daily prices, because a list of past prices can't answer "what would have happened if I had charged less?"

So this **can't predict fuel or share prices, and says nothing about whether the real companies collude**. Setting up a market this way even assumes that the real averages are competitive.

Two things learned while building it:

- About a third of the suburb markets don't fit the model, mostly because the brands' margins are too different, or because a station sold below the wholesale price on average. They are left out, and the reason is saved.
- Working out trading firms' market shares from their profit margins failed. It could be tried in 1,498 of 10,634 cases (one stock in one month). There the average error was 0.181. Guessing that all firms are equally big gives 0.059. The stock markets therefore use the real shares, a choice made after seeing that result.

First results, from 3,303 markets with 20 sessions each. In all of them, 20% of buyers are assumed to buy from none of the firms:

| | Fuel, 2 firms | Fuel, 3 firms | Stocks, 2 firms | Stocks, 3 firms |
|---|---|---|---|---|
| Markets | 846 | 541 | 456 | 1,460 |
| Average profit gain | 0.78 | 0.71 | 0.84 | 0.72 |
| Rivals' change per unit of a two-step cut: trained / best repliers | 2.51 / 0.24 | 1.68 / 0.10 | 2.78 / 0.24 | 1.77 / 0.11 |

Agents learn high prices in these markets too, and react to cuts far more strongly than best repliers would. Profit gains are lowest, down to 0.26, in two-firm fuel markets where one firm is much bigger than the other. The stock markets all come from October 2026. The fuel markets come from only 104 suburbs, repeated over several quarters, so they are not independent of each other.

For 466 fuel markets, the assumption was also changed from 20% to 10% of buyers. The profit gain moved by 0.04 on average, up with two firms and down with three.

## Try it yourself

Requires Python 3.13.

```bash
git clone https://github.com/virrenb/collusion-lab.git
cd collusion-lab
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The best place to start is the page behind the picture at the top. This trains a few pairs of agents and builds a web page where you can force one to change its price:

```bash
python scripts/make_live_view.py
```

Then open `results/live_view.html` in a browser.

| To do this | Run |
|---|---|
| Repeat the comparison with the paper (about 10 minutes on a 10-core laptop) | `python scripts/replicate_calvano.py` |
| Repeat the collusion tests | `python scripts/run_collusion_tests.py` |
| Save 20 short sessions as CSV files for a spreadsheet | `python scripts/make_datasets.py` |
| Check that the code gives the right answers | `pytest` |

Add `--sessions 20` to either of the first two for a quick trial.

For the real markets, download the data, build a database, train until a set time, and build the page that shows the agents next to the real data. For fuel:

```bash
python scripts/fetch_fuel_prices.py
python scripts/build_fuel_database.py
python scripts/train_on_real_markets.py fuel --until 23:59
python scripts/make_market_view.py
```

For stock trading, use `fetch_trading_firms.py`, `build_finance_database.py` and `train_on_real_markets.py finance` instead. The page is `results/market_view/index.html`.

### Using the code

<details>
<summary>Python examples: prices, profits and learning agents</summary>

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

</details>

## The model in formulas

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
- The real markets rest on assumptions: that real averages are competitive, and that a fixed share of buyers (20%, or 10% in some of the fuel markets) buys from none of the firms.
- Each firm sells one product and has unlimited capacity.
- `profit_gain` raises a `ValueError` when Nash and cartel profits are almost equal, because the index would be rounding noise.

## How the code is checked

More than 300 automatic tests run after every push to GitHub. They check both price solvers against numerical optimization, compare results with numbers printed in Calvano et al. (2020), Johnson et al. (2021) and den Boer et al. (2022), and make sure that the fast and the slow version of the learning code give identical prices.

## What's in this folder

Each folder has its own page that explains every file in it.

| Name | What it is |
|---|---|
| [`src/collusion_lab`](src/collusion_lab) | The toolkit: the market, the learning agents and the collusion tests |
| [`scripts`](scripts) | The programs you run to train agents, repeat the published results and run the tests |
| [`tests`](tests) | Checks that the code gives the right answers |
| `docs` | The picture on this page |
| `.github/workflows/tests.yml` | Tells GitHub to run those checks after every push |
| `requirements.txt` | The exact version of every Python package used |
| `pyproject.toml` | The project's name, Python version and settings, so that `pip` can install it |
| `.gitignore` | Files that stay off GitHub, such as `results/` and the downloaded `data/` |
| `LICENSE` | The MIT license: anyone may use this code if they keep the notice |

## Roadmap

- [x] Logit market with Nash and cartel benchmarks
- [x] Profit gain, profit change per firm and consumer surplus
- [x] Q-learning agents
- [x] One interface for plugging in other agents
- [x] Replication of the average profit gains in Calvano et al. (2020)
- [x] Published collusion tests: price level, forced price cuts and rises, best deviation, new opponents
- [x] Markets built from real fuel prices and stock-order reports
- [x] First results for those real markets
- [ ] False-alarm and miss rates on agents with known behaviour

## Glossary

| Word | Meaning |
|---|---|
| Agent | A program that sets one firm's price |
| Best replier | A firm that picks the most profitable price for the current period only, and never punishes |
| Cartel | Firms that act together to keep prices high |
| Cartel price | The price at which the firms together earn the most |
| Collusion | Keeping prices high together, held in place by the threat of punishment |
| Competitive price, Nash price | The price at which no firm gains by changing only its own |
| False alarm | A test says "colluding" about agents that compete |
| Forced cut | Making an agent charge less for one period, to see how the others react |
| Margin | Price minus cost |
| Miss | A test says "competing" about agents that collude |
| Period | One round: every firm sets a price, buyers choose, and the agents learn |
| Profit gain | 0 for competitive profits, 1 for cartel profits |
| Q-learning | Learning by trial and error with a table of scores |
| Replication | Repeating a published experiment to see whether the result comes out the same |
| Session | One complete run, from untrained agents to agents that have settled |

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
