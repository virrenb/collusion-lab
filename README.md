# collusion-lab

A Python toolkit for studying how pricing algorithms can end up charging more than competitive prices.

It models firms that sell competing products and computes two reference points: the prices they would charge when competing (Nash) and the prices a cartel would set. The profit gain index then shows where any set of prices falls between the two.

**Status:** early development. The market model, both price benchmarks and the profit gain index work. Learning agents are not included yet.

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

- A high profit gain does not prove collusion. Limited capacity or outdated cost data can raise it too.
- Each firm sells one product and has unlimited capacity.
- `profit_gain` raises a `ValueError` when Nash and cartel profits are almost equal, because the index would be rounding noise.

## Tests

```bash
pytest
```

The tests compare the Nash solver with the market shares published in Table 4 of Calvano et al. (2020), and check both solvers against numerical optimization.

## Roadmap

- [x] Logit market with Nash and cartel benchmarks
- [x] Profit gain index
- [ ] Q-learning agents and a replication of Calvano et al. (2020)
- [ ] Faster simulation with Numba and parallel runs
- [ ] Test of how rivals respond when one firm changes its price
- [ ] Parameter sweeps and an interactive demo

## Related projects

- [otawfik/collusion-lab](https://github.com/otawfik/collusion-lab), a separate project with the same name: a replication of Calvano et al. (2020) with several extensions
- [kmfrick/price_simulator](https://github.com/kmfrick/price_simulator): a simulator for pricing algorithms

## Reference

Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial Intelligence, Algorithmic Pricing, and Collusion. *American Economic Review*, 110(10), 3267–3297. https://doi.org/10.1257/aer.20190623
