"""Order patterns for `decide` and `on_fill`: compiled functions that write orders."""

import numpy as np
from numba import njit

ENTRY, STOP, TAKE = 1, 2, 3


@njit
def age(book, i):
    """How long the position has been open, in ns: `age(book, i) > 20 * qx.DAY`."""
    return book.now() - book.opened[i] if book.qty[i] != 0 else 0


@njit
def enter(orders, i, qty, stop=np.nan, take=np.nan):
    """
    Trade to position `qty` at the market, with a stop and a take that end with the position (NaN: none).
    It replaces whatever was resting.
    """
    orders.cancel_all(i)
    orders.target(i, qty, ENTRY)
    if not np.isnan(stop):
        orders.stop(i, -qty, stop, STOP)
    if not np.isnan(take):
        orders.limit(i, -qty, take, TAKE, True)


@njit
def close(orders, i, tag=0):
    orders.cancel_all(i)
    orders.target(i, 0.0, tag)


@njit
def ladder(orders, i, price, notional, levels, sizes, tag, first=0):
    """
    Resting orders from rung `first` on. Rung `n` is at `price * (1 + levels[n])`, worth `notional * sizes[n]` and
    tagged `tag + n`. A negative notional sells.
    """
    if len(levels) != len(sizes):
        raise ValueError("a ladder needs as many sizes as levels")
    for n in range(first, len(levels)):
        rung = price * (1 + levels[n])
        orders.limit(i, notional * sizes[n] / rung, rung, tag + n)


@njit
def rebalance(orders, book, weights, band, most=None):
    """
    Trade to `weights`, fractions of the total equity. A position within `band` of its weight, a fraction too, is left
    alone (NaN: none is); one number is for all. A weight of zero or NaN closes.

    `most`: the money that one decision may trade in each instrument, such as a share of its usual volume. The rest
    waits for the next decision; NaN trades nothing.
    """
    band = np.zeros(len(weights)) + band  # one for all, or one each
    if len(weights) != len(book.qty) or (most is not None and len(most) != len(weights)):
        raise ValueError("weights and most need one value per instrument")
    for i in range(len(weights)):
        out = np.isnan(weights[i]) or weights[i] == 0
        unit = book.total() / book.mark[i]
        target = 0.0 if out else weights[i] * unit
        change = target - book.qty[i]
        if change == 0 or (not out and abs(change) <= band[i] * unit):
            continue
        if most is not None and not abs(change) * book.mark[i] <= most[i]:
            if most[i] > 0:
                orders.target(i, book.qty[i] + np.sign(change) * most[i] / book.mark[i])
        elif out:
            close(orders, i)
        else:
            orders.target(i, target)
