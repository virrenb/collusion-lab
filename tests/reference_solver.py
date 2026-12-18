"""Slow but very precise solver, used only to check the real one.

It shares no code with the toolkit. It works with 60 digits and
finds each price by bisection: keep halving an interval that contains the
answer. The condition solved is markup * (1 - share) = mu.
"""

from decimal import Decimal, getcontext

getcontext().prec = 60


def _best_markup(own_weight, other_weight, mu):
    """own_weight, other_weight: exp(value / mu) of the products priced at cost."""

    def gap(markup):
        own = own_weight * (-markup / mu).exp()
        return markup * other_weight / (own + other_weight) - mu

    low, high = mu, 2 * mu
    while gap(high) <= 0:
        high *= 2
    for _ in range(110):
        middle = (low + high) / 2
        if gap(middle) <= 0:
            low = middle
        else:
            high = middle
    return low


def solve(a, costs, a0, mu):
    """Return (Nash prices, cartel prices) as lists of floats."""
    a, costs = [Decimal(x) for x in a], [Decimal(x) for x in costs]
    a0, mu = Decimal(a0), Decimal(mu)
    weights = [((quality - cost) / mu).exp() for quality, cost in zip(a, costs)]
    outside = (a0 / mu).exp()

    cartel = _best_markup(sum(weights), outside, mu)

    nash = [mu] * len(a)
    moved = mu
    while moved > mu * Decimal("1e-25"):
        previous = list(nash)
        for i in range(len(a)):
            rivals = sum(w * (-m / mu).exp()
                         for j, (w, m) in enumerate(zip(weights, nash)) if j != i)
            nash[i] = _best_markup(weights[i], rivals + outside, mu)
        moved = max(abs(new - old) for new, old in zip(nash, previous))

    return [float(c + m) for c, m in zip(costs, nash)], [float(c + cartel) for c in costs]
