"""Stock dealers: what a dealer earns when some traders know more than it does.

A dealer buys shares a little below the middle price and sells them a little
above it. The distance from the middle to its price is the half-spread, so
every order starts with a gain of one half-spread.

Two kinds of people send orders:
- ordinary customers, who trade for their own reasons. Afterwards the price
  doesn't move on average, so the dealer keeps the half-spread.
- informed traders, who know where the price is going. They buy just before it
  rises and sell just before it falls. The dealer still gets the half-spread,
  but loses that move.
"""


def profit_per_order(half_spread, informed, move):
    """Return what a dealer earns on an average order.

    half_spread: what the dealer gains on every order at first, in cents
    informed: the share of orders from informed traders, from 0 to 1
    move: how far the price moves against the dealer after an informed order,
        in cents
    """
    return half_spread - informed * move
