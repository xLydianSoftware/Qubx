"""The coarser bar as it stood at each finer row."""

import numpy as np
import pandas as pd
from numba import njit, prange

RULES = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
DAY = pd.Timedelta("1D").value


def bar_of(end: np.ndarray, every: str) -> np.ndarray:
    """The end of the bar, a day (UTC) or a whole part of one, that holds each row."""
    width = pd.Timedelta(every).value
    if DAY % width or len(end) > 1 and width % np.diff(end).min():
        raise ValueError(f"{every!r} is not a day or a part of it that holds a whole number of rows")
    return ((end - 1) // width + 1) * width


@njit(parallel=True, cache=True)
def within(values, bar, rule, threads, out):
    """Into `out`: `rule` over the rows of the bar up to each row. A row without a value stays so."""
    width = values.shape[1]
    for t in prange(threads):
        now, so_far = np.zeros(width, np.int64), np.full(width, np.nan)
        for k in range(len(values)):
            for i in range(t * width // threads, (t + 1) * width // threads):
                x = values[k, i]
                if np.isnan(x):
                    out[k, i] = np.nan
                    continue
                if bar[k] != now[i] or np.isnan(so_far[i]) or rule == "last":
                    now[i], so_far[i] = bar[k], x
                elif rule == "sum":
                    so_far[i] += x
                elif rule == "max":
                    so_far[i] = max(so_far[i], x)
                elif rule == "min":
                    so_far[i] = min(so_far[i], x)
                out[k, i] = so_far[i]
