# The toolkit

This folder is the core of the project: a simulated market, agents that learn to set prices in it, and tests that look for collusion. The files build on each other in this order.

| File | What it does |
|---|---|
| `market.py` | The market itself. Given every firm's price, it works out how many buyers each firm gets and what it earns. It also finds two benchmark prices: the competitive (Nash) price, where no firm wants to move on its own, and the cartel price, where the firms together earn the most. |
| `metrics.py` | Turns prices into scores. `profit_gain` is 0 when firms earn competitive profits and 1 when they earn cartel profits. `profit_change` shows how much each firm gains or loses. |
| `grid.py` | The price menu. Agents pick from a short list of prices, 15 in the main experiment. This file builds the list, works out what every combination of prices earns, and finds the combinations that are competitive on the menu. |
| `qlearning.py` | The learning agents. Each keeps a table of how good every price has been in every situation, and updates it after every period. The loop is compiled with Numba, because one session takes about two million periods. It also decides when learning has settled. |
| `simulate.py` | A slower loop in plain Python that can run any mix of agents, including your own. It can also replay a trained agent, force its price for one period, or hide past prices from it. |
| `sessions.py` | Trains many sessions at once and saves them. It rejects unusable markets, checks every result, and repeats a few sessions to make sure they come out the same. |
| `deviation.py` | The collusion tests. It forces one firm to change its price and measures how the rivals react, whether the change paid off, and how long prices take to settle. It also works out the most a firm could gain by changing its strategy. |
| `fuel.py` | Reads real fuel prices, measures their cycles, and finds the market in which the real average prices would be the competitive ones. |
| `dealers.py` | Reads trading firms' monthly reports, and finds the market in which their real market shares would be the competitive ones. |
| `spreads.py` | What a stock dealer earns on an average order, when some traders know more than it does. |
| `dealer_market.py` | A made-up market where stock dealers choose a half-spread instead of a price. Informed traders cost them money, so competitive half-spreads can be wide without any collusion. |
| `dealer_sessions.py` | Trains agents in dealer markets that differ only in how much of the half-spread is lost to informed traders. |
| `database.py` | Opens the databases for the real markets, and saves and loads the agents trained in them. |
| `__init__.py` | Empty. It tells Python that this folder can be imported as `collusion_lab`. |

## Three words used everywhere

- **Choice:** a position on the price menu. 0 is the cheapest price.
- **State:** one number for what all firms chose last period. It is all that an agent remembers.
- **Session:** one complete run, from agents that know nothing to agents that have settled.
