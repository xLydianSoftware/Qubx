"""When an open position is closed: conditions, its age, and prices compared with the one it was opened at."""

from functools import reduce
from typing import NamedTuple

import numpy as np
from numba import njit

from qx.chains.position import level
from qx.chains.reading import Reading
from qx.chains.steps import Exits
from qx.chains.values import spread
from qx.panel import Panel
from qx.strategy import Bools, Floats


class Ends(NamedTuple):
    """
    For one side. `closes`: a condition holds. The others: it closes if the price it was opened at, or its average
    price, is at most this or at least this.
    """

    closes: Bools
    open_most: Floats
    open_least: Floats
    avg_most: Floats
    avg_least: Floats


@njit
def ended(x, i, opened, avg):
    return (
        x.closes[i]
        or opened <= x.open_most[i]
        or opened >= x.open_least[i]
        or avg <= x.avg_most[i]
        or avg >= x.avg_least[i]
    )


@njit
def seconds(session, now, bar):
    """The time that ages are measured on; `bar` is 0 where sessions are counted instead."""
    return session if bar == 0 else now / 1e9


def ends(r: Reading, exits: Exits, side: int, over: Panel) -> Ends:
    closes = over.like(np.zeros(over.shape, bool))
    closes = reduce(lambda a, x: a | spread(r(x), over), exits.conditions(side), closes)
    never = over.like(np.broadcast_to(np.nan, over.shape))
    bounds = {(price, k): never for price in ("open_price", "avg_price") for k in (0, 1)}
    for condition, of in exits.levels():
        if of not in (0, side):
            continue
        line, compare = level(condition)
        times, plus = (spread(r(x), over).at(over.end) for x in (line.times, line.plus))
        for k, value in enumerate(_bounds(times, plus, compare)):
            key = line.price.name, k
            both = np.fmin if k else np.fmax
            bounds[key] = over.like(both(bounds[key].values, value.values))
    return Ends(closes, *bounds.values())


def _bounds(times: Panel, plus: Panel, compare: str) -> tuple[Panel, Panel]:
    """`times * price + plus` compares so with 0 if the price is at most the first or at least the second."""
    up = compare[0] == ">"
    with np.errstate(divide="ignore", invalid="ignore"):
        at = -plus.values / times.values
    rising = (times.values > 0) == up
    strict = len(compare) == 1
    most = np.where(rising, np.nan, np.nextafter(at, -np.inf) if strict else at)
    least = np.where(rising, np.nextafter(at, np.inf) if strict else at, np.nan)
    return times.like(most), times.like(least)
