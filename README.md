# collusion-lab

When a test says that pricing algorithms are colluding, how often is it wrong?

This Python toolkit is being built to answer that. The plan is to run published collusion tests on pricing agents whose behaviour is known in advance, and to report each test's false alarms and misses.

**Status:** early development. The market model, its benchmarks and the outcome measures work. The pricing agents and the collusion tests are not included yet.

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

## Limitations

- This is a controlled test environment, not a forecast of real market prices.
- A high profit gain does not prove collusion. Two firms choosing at random from the price grid of Calvano et al. (2020) already average about 0.50 (den Boer et al., 2022).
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
- [ ] Q-learning agents and a replication of Calvano et al. (2020)
- [ ] One interface for plugging in other agents
- [ ] Published collusion tests: price level, forced price cuts and rises, new opponents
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
