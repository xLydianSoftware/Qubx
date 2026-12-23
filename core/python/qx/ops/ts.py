"""Operations along time, each instrument on its own.

A window is the last `window` rows including this one: a number of rows, or a duration such as "7d". The result is NaN
when less than the share `known` of the window is known.
"""

import numpy as np
import pandas as pd
from numba import get_num_threads

from qx.ops import windows
from qx.panel import Panel


def rows(x: Panel, window: int | str) -> int:
    """The number of rows of `x` in a duration."""
    if x.forming:
        raise ValueError("this panel shows a coarser bar so far, and rows are not bars: use qx.ta")
    if isinstance(window, str):
        steps = np.diff(x.end)
        if len(steps) == 0 or (steps != steps[0]).any():
            raise ValueError(f"rows are not equally far apart, so {window!r} is no number of them: give the number")
        text, (window, rest) = window, divmod(pd.Timedelta(window).value, int(steps[0]))
        if rest:
            raise ValueError(f"{text!r} is not a whole number of {pd.Timedelta(steps[0])} rows")
    if window < 0:
        raise ValueError(f"a window of {window} rows reads the future")
    return window


def shift(x: Panel, window: int | str = 1) -> Panel:
    return x.shift(rows(x, window))


def change(x: Panel, window: int | str = 1) -> Panel:
    return x - shift(x, window)


def growth(x: Panel, window: int | str = 1) -> Panel:
    """Relative change, 0.1 for +10%."""
    return x / shift(x, window) - 1


def ffill(x: Panel, limit: int | str | None = None) -> Panel:
    """Unknown cells take the last known value, if it is at most `limit` old."""
    return _forward(x, windows.ffill, len(x.end) if limit is None else rows(x, limit))


def sum(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.total, x, x, window, known)


def mean(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.mean, x, x, window, known)


def std(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.std, x, x, window, known)


def skew(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.skew, x, x, window, known)


def min(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.low, x, x, window, known)


def max(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return _rolling(windows.high, x, x, window, known)


def zscore(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    """Distance from the window's mean in standard deviations, to 9 decimals: beyond them is only rounding."""
    spread = std(x, window, known)
    score = (x - mean(x, window, known)) / spread.where(spread > 0)
    return score.like(np.round(score.values, 9))


def corr(x: Panel, y: Panel, window: int | str, known: float = 0.5) -> Panel:
    """Over the rows where both are known."""
    return _rolling(windows.corr, x, y, window, known)


def beta(x: Panel, to: Panel, window: int | str, known: float = 0.5) -> Panel:
    """Slope of the regression of `x` on `to`, for example of returns on the market's."""
    return _rolling(windows.slope, x, to, window, known)


def quantile(x: Panel, window: int | str, q: float, known: float = 0.5) -> Panel:
    n = rows(x, window)
    return _forward(x, windows.quantile, n, _needed(n, known), q)


def median(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    return quantile(x, window, 0.5, known)


def rank(x: Panel, window: int | str, known: float = 0.5) -> Panel:
    """Where the current value stands in its window, above 0 and up to 1. Ties share their average rank."""
    n = rows(x, window)
    return _forward(x, windows.rank, n, _needed(n, known))


def ewm(x: Panel, halflife: int | str, known: float = 0.0) -> Panel:
    """Exponentially weighted mean. `known` is the share of a half-life that must have been seen."""
    return _ewm(x, halflife, known)[0]


def ewm_std(x: Panel, halflife: int | str, known: float = 0.0) -> Panel:
    return _ewm(x, halflife, known)[1]


def _ewm(x: Panel, halflife: int | str, known: float) -> tuple[Panel, Panel]:
    n, mean, std = rows(x, halflife), np.empty(x.shape), np.empty(x.shape)
    windows.ewm(x.floats(), n, _needed(n, known), get_num_threads(), mean, std)
    return x.like(mean), x.like(std)


def _forward(x: Panel, loop, *args) -> Panel:
    return x.through(loop, *args, get_num_threads())


def _needed(window: int, known: float) -> int:
    if window < 1:
        raise ValueError("a window has one row at least")
    return int(np.maximum(1, np.floor(window * known + 1e-9)))


def _rolling(kernel, x: Panel, y: Panel, window: int | str, known: float) -> Panel:
    n, widest = rows(x, window), x.widest(y)
    x, y = (widest.like(np.broadcast_to(p.values, widest.shape)) for p in (x, y))
    return _forward(x, kernel, y.floats(), n, _needed(n, known))
