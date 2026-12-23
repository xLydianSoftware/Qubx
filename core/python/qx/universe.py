"""Who can be traded when, as boolean Panels. A row uses only what its own row and earlier ones know."""

from collections.abc import Collection

import numba
import numpy as np
import pandas as pd

from qx.market import Market
from qx.ops import cs
from qx.panel import Panel
from qx.schedule import Schedule, moment, schedule


def top(value: Panel, n: int, every: str | Schedule | None = None, keep: int = 0) -> Panel:
    """
    The `n` largest, e.g. `top(ts.mean(px.quote_volume, "30D"), 50, every="7D", keep=10)`.

    `every`: when members are chosen, between which they stay; None chooses at each row.
    `keep`: a member stays while it is among the first `n + keep`, so that few change.
    """
    return value.like(_choose(cs.place(value).floats(), _due(value.end, every), n, keep))


def quoted_in(d: Market, quote: str, without: Collection[str] = ()) -> np.ndarray:
    """True for each instrument priced in `quote`, such as "USDT", but for those of the coins `without`."""
    if unsaid := [i.name for i in d.instruments if not (i.base and i.quote)]:
        raise ValueError(f"no base or quote is known of {', '.join(unsaid)}: say Instrument(..., base=..., quote=...)")
    return np.array([i.quote == quote and i.base not in without for i in d.instruments])


def known_for(value: Panel, span: str) -> Panel:
    """True once the first value is `span` old."""
    known = value.known()[:]
    first = np.where(known.any(axis=0), value.end[known.argmax(axis=0)], np.iinfo(np.int64).max)
    return value.like(value.end[:, None] - pd.Timedelta(span).value >= first)


def _due(end: np.ndarray, every: str | Schedule | None) -> np.ndarray:
    """The first row at or after each time of the schedule."""
    if every is None or not len(end):
        return np.ones(len(end), bool)
    times = schedule(every).times(moment(end[0] - 1), moment(end[-1]))
    return np.diff(np.searchsorted(times, end, side="right"), prepend=0) > 0


@numba.njit(cache=True)
def _choose(place, due, n, keep):
    """`place`: 1 for the largest. Without members the next row chooses, due or not."""
    out = np.zeros(place.shape, np.bool_)
    member = np.zeros(place.shape[1], np.bool_)
    for k in range(len(place)):
        if due[k] or not member.any():
            stays = member & (place[k] <= n + keep)
            free = n - stays.sum()
            member = stays
            for i in np.argsort(place[k]):
                if free <= 0 or not place[k, i] >= 1:
                    break
                if not stays[i]:
                    member[i] = True
                    free -= 1
        for i in range(len(member)):  # `out[k] = member` takes numba twice as long to compile
            out[k, i] = member[i]
    return out
