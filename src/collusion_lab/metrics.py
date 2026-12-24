"""Standardized measures of how collusive a market outcome is."""


def profit_gain(market, prices):
    """Return the profit gain index from Calvano et al. (2020).

        gain = (profit - nash_profit) / (cartel_profit - nash_profit)

    using the average profit per firm. 0 means Nash prices, 1 means a perfect
    cartel, and below 0 means firms earn less than at Nash. Agents that pick
    from a price grid can be fully competitive without scoring exactly 0,
    because the grid may not contain the Nash price: see grid_equilibria().

    prices: one price per firm on the last axis. Any axes before it are kept,
        so shape (n_firms,) gives a single number and (periods, n_firms)
        gives one number per period.

    The benchmarks are solved once per call, so pass a whole price history
    together instead of calling this once per period.
    """
    if market.n_firms < 2:
        raise ValueError("profit gain needs at least 2 firms")
    profit = market.profits(prices).mean(axis=-1)
    nash_profit = market.profits(market.nash_prices()).mean()
    cartel_profit = market.profits(market.monopoly_prices()).mean()
    # If collusion gains almost nothing, the index is close to 0/0 and the
    # result would be rounding noise.
    if not cartel_profit - nash_profit > 1e-9 * nash_profit:
        raise ValueError("Nash and cartel profits are too close to measure a profit gain")
    return (profit - nash_profit) / (cartel_profit - nash_profit)


def profit_change(market, prices):
    """Return how much more each firm earns than at Nash prices.

    profit_gain averages over firms, so it can be positive while one of them
    earns less than it would by competing. This shows every firm separately.

    prices: one price per firm on the last axis, as in profit_gain.
    """
    return market.profits(prices) - market.profits(market.nash_prices())
