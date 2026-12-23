"""Technical indicators over panels, instruments in parallel.

An instrument's missing rows are skipped, so an average of 20 covers its last 20 rows with a value. The result is NaN on
those rows and until there is enough history. Every indicator reads the past only.

On `x.so_far("1D")` an indicator counts days, the last being today so far. Nobody writes that case: an indicator is a
start and one step,

    @indicator(0, 0.0)
    def _mean(state, x, gone):
        n, total = state[0] + 1, state[1] + x
        return (n, total), total / n

A finished bar keeps the state that the step returns. A forming one steps from the last finished state each time, and
only its last row's state is kept.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, nan, pi, sqrt
from statistics import NormalDist
from typing import Any

import numpy as np
from numba import get_num_threads, njit, prange

from qx.compiled import prepare
from qx.panel import Panel, Table


@njit(parallel=True)
def _run(walk, values, bar, out, window, params, threads):
    """All threads go through time together, each with some of the columns: the rows may be more than fit in memory."""
    width = values.shape[1]
    for t in prange(threads):
        mine = slice(t * width // threads, (t + 1) * width // threads)
        walk(values[:, mine], bar, out[:, :, mine], window, params)


def _on_panel(walk, x: Panel, outputs: int, window: int, params: tuple):
    values = np.empty((outputs, *x.shape))
    args = walk, x.floats(), x.bar, values, window, params, get_num_threads()
    prepare(_run, args)
    _run(*args)
    return x.like(values[0]) if outputs == 1 else [x.like(v) for v in values]


@dataclass(frozen=True)
class Indicator:
    start: tuple
    step: Callable[..., tuple]
    walk: Callable
    outputs: int

    def __call__(self, x: Panel, *params: float, window: int = 0) -> Any:
        """A Panel, or a list of one for each output."""
        if window < 0:
            raise ValueError(f"a window of {window} bars reads the future")
        return _on_panel(self.walk, x, self.outputs, window, params)


def indicator(*start: float, outputs: int = 1) -> Callable[[Callable], Indicator]:
    """
    Turns `step(state, x, gone, *params) -> (state, value)`, with as many values as `outputs`, into a function of a
    panel, `f(x, *params, window=0)`. `gone` is the value of `window` bars ago, which leaves the window; NaN before.
    The state is a tuple of numbers, `start` at first.
    """

    def wrap(step: Callable[..., tuple]) -> Indicator:
        step = njit(step)

        @njit
        def walk(x, bar, out, window, params):
            width = x.shape[1]
            finished, tried = [start] * width, [start] * width
            now, n = np.zeros(width, np.int64), np.full(width, -1)
            last = np.empty((width, window + 1))  # the last value of each bar in the window, and of this one
            for k in range(len(x)):
                for i in range(width):
                    if not np.isfinite(x[k, i]):
                        out[:, k, i] = nan
                        continue
                    if n[i] < 0 or bar[k] != now[i]:
                        finished[i], now[i] = tried[i], bar[k]
                        n[i] += 1
                    gone = nan
                    if window:
                        last[i, n[i] % (window + 1)] = x[k, i]
                        if n[i] >= window:
                            gone = last[i, (n[i] + 1) % (window + 1)]
                    result = step(finished[i], x[k, i], gone, *params)
                    tried[i], values = result[0], result[1:]
                    for o in range(len(out)):
                        out[o, k, i] = values[o]

        return Indicator(start, step, walk, outputs)

    return wrap


@indicator(0, 0.0, 0.0)
def _total(state, x, gone, period):
    n, total, lost = state
    n += 1
    for change in (x, -gone if n > period else 0.0):  # compensated, or a long series drifts
        change -= lost
        new = total + change
        lost = (new - total) - change
        total = new
    return (n, total, lost), total if n >= period else nan


@indicator(nan)
def _previous(state, x, gone):
    return (x,), state[0]


@indicator(0, 0.0, 0.0)
def _std(state, x, gone, period, ddof):
    n, mean, squares = state
    n, before = n + 1, mean
    if n <= period:
        mean += (x - mean) / n
        squares += (x - before) * (x - mean)
    else:
        mean += (x - gone) / period
        squares += (x - gone) * (x - mean + gone - before)
    return (n, mean, squares), sqrt(max(squares, 0.0) / (period - ddof)) if n >= period else nan


@indicator(0, 0.0)
def _smooth(state, x, gone, period, alpha):
    n, y = state
    n += 1
    if n < period:
        return (n, y + x), nan
    y = (y + x) / period if n == period else y + alpha * (x - y)
    return (n, y), y


@indicator(0, 0.0, 0.0, 0.0, 0.0)
def _ewm_std(state, x, gone, period):
    n, mean, squares, weights, weights_squared = state
    decay = 1.0 - 2.0 / (period + 1)
    weights = decay * weights + 1.0
    weights_squared = decay * decay * weights_squared + 1.0
    step = x - mean
    mean += step / weights
    squares = decay * squares + step * (x - mean)
    value = sqrt(squares / (weights - weights_squared / weights)) if n + 1 >= period else nan
    return (n + 1, mean, squares, weights, weights_squared), value


@indicator(0, 0.0, 0.0, 0.0, outputs=2)
def _pewma(state, x, gone, alpha, beta, warmup):
    n, mean, square, std = state
    z = (x - mean) / std if std > 0.0 else 0.0
    likely = exp(-z * z / 2) / sqrt(2 * pi)
    keep = alpha * (1.0 - beta * likely) if n + 1 >= warmup else n / (n + 1)
    mean = keep * mean + (1.0 - keep) * x
    square = keep * square + (1.0 - keep) * x**2
    std = sqrt(max(square - mean**2, 0.0))
    return (n + 1, mean, square, std), mean, std


@njit
def _walk_highest(x, bar, out, window, params):
    """No step: its state is the finished bars that can still become the highest, their values falling."""
    width = x.shape[1]
    values, number = np.empty((width, window)), np.empty((width, window), np.int64)
    first, last = np.zeros(width, np.int64), np.zeros(width, np.int64)  # of those bars, counted on and on
    now, n, before = np.zeros(width, np.int64), np.full(width, -1), np.empty(width)
    for k in range(len(x)):
        for i in range(width):
            value = x[k, i]
            out[0, k, i] = nan
            if not np.isfinite(value):
                continue
            if n[i] < 0 or bar[k] != now[i]:
                if n[i] >= 0:
                    while last[i] > first[i] and values[i, (last[i] - 1) % window] <= before[i]:
                        last[i] -= 1
                    values[i, last[i] % window], number[i, last[i] % window] = before[i], n[i]
                    last[i] += 1
                now[i] = bar[k]
                n[i] += 1
                if last[i] > first[i] and number[i, first[i] % window] <= n[i] - window:
                    first[i] += 1
            before[i] = value
            if n[i] >= window - 1:
                out[0, k, i] = max(value, values[i, first[i] % window]) if last[i] > first[i] else value


def _some(period: int) -> int:
    if period < 1:
        raise ValueError(f"a period is one bar at least, not {period}")
    return period


def total(x: Panel, period: int) -> Panel:
    return _total(x, _some(period), window=period)


def sma(x: Panel, period: int) -> Panel:
    return total(x, period) / period


def std(x: Panel, period: int, ddof: int = 0) -> Panel:
    return _std(x, _some(period), ddof, window=period)


def ema(x: Panel, period: int) -> Panel:
    """Starts from the mean of the first `period` values."""
    return _smooth(x, _some(period), 2.0 / (period + 1))


def rma(x: Panel, period: int) -> Panel:
    """Wilder's average: an ema with weight `1 / period`."""
    return _smooth(x, _some(period), 1.0 / period)


def highest(x: Panel, period: int) -> Panel:
    return _on_panel(_walk_highest, x, 1, _some(period), ())


def lowest(x: Panel, period: int) -> Panel:
    return -highest(-x, period)


def ewm_std(x: Panel, period: int) -> Panel:
    """As pandas' `ewm(span=period).std()`."""
    return _ewm_std(x, _some(period))


def previous(x: Panel) -> Panel:
    """The instrument's value before this one, however long ago."""
    return _previous(x)


def true_range(px: Table) -> Panel:
    before = previous(px.close)
    return np.maximum(px.high - px.low, np.maximum(abs(px.high - before), abs(px.low - before)))


def atr(px: Table, period: int = 14, average: Callable = sma) -> Panel:
    return average(true_range(px), period)


def rsi(x: Panel, period: int = 14, average: Callable = ema) -> Panel:
    """0 to 100; 50 where nothing moved."""
    move = x - previous(x)
    up, down = average(np.maximum(move, 0.0), period), average(np.maximum(-move, 0.0), period)
    still = np.asarray(up + down) == 0
    return x.like(np.where(still, 50.0, 100 * up[:] / np.where(still, 1.0, up + down)))


def bollinger(x: Panel, period: int = 20, width: float = 2.0, average: Callable = sma) -> tuple[Panel, Panel, Panel]:
    """The average, and the bands `width` sample deviations under and over it."""
    middle, reach = average(x, period), width * std(x, period, ddof=1)
    return middle, middle - reach, middle + reach


def pewma(x: Panel, alpha: float, beta: float, warmup: int = 30, outlier: float = 0.05) -> tuple[Panel, Panel, Panel]:
    """
    Probabilistic ewma (Carter and Streilein, 2012), which likely values move more than unlikely ones; and the
    bands that a normal value leaves with probability `outlier`.
    """
    mean, deviation = _pewma(x, alpha, beta, warmup)
    reach = NormalDist().inv_cdf(1 - outlier / 2) * deviation
    return mean, mean - reach, mean + reach
