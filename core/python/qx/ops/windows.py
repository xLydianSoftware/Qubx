"""
The compiled loops behind `qx.ops.ts`: from arrays of (times, instruments) into `out`, some instruments per thread. They
go forward in time together, as the rows may be more than fit in memory.
"""

from math import inf, isfinite, nan, sqrt

import numpy as np
from numba import njit, prange


@njit(inline="always")
def _mine(thread, threads, width):
    """The columns of a thread. Their number comes from outside: numba keeps no code on disk that asks for it."""
    return thread * width // threads, (thread + 1) * width // threads


@njit(inline="always")
def _rolling(one, merge, value, x, y, window, needed, threads, out):
    """A rolling statistic from a summary that merges: `one` cell's, two neighbours', and what a summary says.

    A window is the tail of one block of rows and the head of the next, so nothing is subtracted and nothing drifts.
    A summary is a tuple of floats that starts with the number of known cells.
    """
    for thread in prange(threads):
        first, end = _mine(thread, threads, x.shape[1])
        nothing = one(nan, nan)
        tails = [[nothing] * (window + 1) for _ in range(first, end)]
        for start in range(0, len(x), window):
            stop = min(start + window, len(x))
            for i in range(first, end):
                tail, head = tails[i - first], nothing
                for t in range(start, stop):
                    head = merge(head, one(x[t, i], y[t, i]))
                    whole = merge(tail[t - start + 1], head)
                    out[t, i] = value(whole) if whole[0] >= needed else nan
                behind = nothing
                for t in range(stop - 1, start - 1, -1):
                    behind = merge(one(x[t, i], y[t, i]), behind)
                    tail[t - start] = behind


@njit
def _one_sum(x, _):
    """Count, sum, and what rounding took from the sum: windows of equal totals must tie when they are ranked."""
    return (1.0, x, 0.0) if isfinite(x) else (0.0, 0.0, 0.0)


@njit
def _add(a, b):
    total = a[1] + b[1]
    kept = total - a[1]
    lost = (a[1] - (total - kept)) + (b[1] - kept)
    return a[0] + b[0], total, a[2] + b[2] + lost


@njit
def _sum(a):
    return a[1] + a[2]


@njit
def _mean(a):
    return (a[1] + a[2]) / a[0]


@njit
def _one_low(x, _):
    return (1.0, x) if isfinite(x) else (0.0, inf)


@njit
def _lower(a, b):
    return a[0] + b[0], min(a[1], b[1])


@njit
def _one_high(x, _):
    return (1.0, x) if isfinite(x) else (0.0, -inf)


@njit
def _higher(a, b):
    return a[0] + b[0], max(a[1], b[1])


@njit
def _second(a):
    return a[1]


@njit
def _one_moments(x, _):
    """Count, mean, and the sums of squared and cubed distances from the mean."""
    return (1.0, x, 0.0, 0.0) if isfinite(x) else (0.0, 0.0, 0.0, 0.0)


@njit
def _merge_moments(a, b):
    if a[0] == 0:
        return b
    if b[0] == 0:
        return a
    n = a[0] + b[0]
    d = b[1] - a[1]
    share = b[0] / n
    squares = d * d * a[0] * share
    cubes = squares * d * (a[0] - b[0]) / n + 3 * d * (a[0] * b[2] - b[0] * a[2]) / n
    return n, a[1] + d * share, a[2] + b[2] + squares, a[3] + b[3] + cubes


@njit
def _std(a):
    return sqrt(a[2] / (a[0] - 1)) if a[0] > 1 else nan


@njit
def _skew(a):
    n, _, squares, cubes = a
    if n < 3 or squares <= 0:
        return nan
    return n * sqrt(n - 1) / (n - 2) * cubes / squares**1.5


@njit
def _one_pair(x, y):
    """Count, both means, and the sums of xx, xy and yy around them."""
    return (1.0, x, y, 0.0, 0.0, 0.0) if isfinite(x) and isfinite(y) else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@njit
def _merge_pairs(a, b):
    if a[0] == 0:
        return b
    if b[0] == 0:
        return a
    n = a[0] + b[0]
    dx, dy = b[1] - a[1], b[2] - a[2]
    share = b[0] / n
    w = a[0] * share
    xx, xy, yy = a[3] + b[3] + dx * dx * w, a[4] + b[4] + dx * dy * w, a[5] + b[5] + dy * dy * w
    return n, a[1] + dx * share, a[2] + dy * share, xx, xy, yy


@njit
def _corr(a):
    xx, xy, yy = a[3:]
    return xy / sqrt(xx * yy) if xx > 0 and yy > 0 else nan


@njit
def _slope(a):
    """Of x on y."""
    return a[4] / a[5] if a[5] > 0 else nan


# one named function per statistic, because numba cannot keep a function that takes functions on disk
@njit(parallel=True, cache=True)
def total(x, y, window, needed, threads, out):
    _rolling(_one_sum, _add, _sum, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def low(x, y, window, needed, threads, out):
    _rolling(_one_low, _lower, _second, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def high(x, y, window, needed, threads, out):
    _rolling(_one_high, _higher, _second, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def mean(x, y, window, needed, threads, out):
    _rolling(_one_sum, _add, _mean, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def std(x, y, window, needed, threads, out):
    _rolling(_one_moments, _merge_moments, _std, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def skew(x, y, window, needed, threads, out):
    _rolling(_one_moments, _merge_moments, _skew, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def corr(x, y, window, needed, threads, out):
    _rolling(_one_pair, _merge_pairs, _corr, x, y, window, needed, threads, out)


@njit(parallel=True, cache=True)
def slope(x, y, window, needed, threads, out):
    _rolling(_one_pair, _merge_pairs, _slope, x, y, window, needed, threads, out)


@njit(inline="always")
def _ordered(value, x, window, needed, parameter, threads, out):
    """A rolling statistic of the window's sorted cells: `value(cells, current, parameter)`."""
    for thread in prange(threads):
        first, end = _mine(thread, threads, x.shape[1])
        sorted_cells, count = np.empty((end - first, window + 1)), np.zeros(end - first, np.int64)
        for t in range(len(x)):
            for i in range(first, end):
                cells, n, new = sorted_cells[i - first], count[i - first], x[t, i]
                if isfinite(new):
                    at = np.searchsorted(cells[:n], new)
                    for j in range(n, at, -1):
                        cells[j] = cells[j - 1]
                    cells[at] = new
                    n += 1
                old = x[t - window, i] if t >= window else nan
                if isfinite(old):
                    n -= 1
                    for j in range(np.searchsorted(cells[: n + 1], old), n):
                        cells[j] = cells[j + 1]
                out[t, i] = value(cells[:n], new, parameter) if n >= needed else nan
                count[i - first] = n


@njit
def _at_share(cells, _, q):
    position = q * (len(cells) - 1)
    k = min(int(position), len(cells) - 2)
    return cells[k] + (cells[k + 1] - cells[k]) * (position - k) if k >= 0 else cells[0]


@njit
def _standing(cells, current, _):
    if not isfinite(current):
        return nan
    below, upto = np.searchsorted(cells, current), np.searchsorted(cells, current, side="right")
    return (below + upto + 1) / 2 / len(cells)


@njit(parallel=True, cache=True)
def quantile(x, window, needed, q, threads, out):
    _ordered(_at_share, x, window, needed, q, threads, out)


@njit(parallel=True, cache=True)
def rank(x, window, needed, threads, out):
    _ordered(_standing, x, window, needed, 0.0, threads, out)


@njit(parallel=True, cache=True)
def ewm(x, halflife, needed, threads, mean, std):
    """Mean and standard deviation, weighted by `0.5 ** (age / halflife)`; an unknown cell still ages the others."""
    decay = 0.5 ** (1.0 / halflife)
    for thread in prange(threads):
        first, end = _mine(thread, threads, x.shape[1])
        state = [(0, 0.0, 0.0, 0.0, 0.0)] * (end - first)
        for t in range(len(x)):
            for i in range(first, end):
                n, m, spread, weight, squares = state[i - first]
                weight, squares, spread = weight * decay, squares * decay * decay, spread * decay
                if isfinite(x[t, i]):
                    n += 1
                    weight, squares = weight + 1.0, squares + 1.0
                    d = x[t, i] - m
                    m += d / weight
                    spread += d * (x[t, i] - m)
                mean[t, i] = m if n >= needed else nan
                std[t, i] = sqrt(spread / (weight - squares / weight)) if n >= needed and n > 1 else nan
                state[i - first] = n, m, spread, weight, squares


@njit(parallel=True, cache=True)
def ffill(x, limit, threads, out):
    for thread in prange(threads):
        first, end = _mine(thread, threads, x.shape[1])
        last, seen = np.full(end - first, nan), np.full(end - first, -1)
        for t in range(len(x)):
            for i in range(first, end):
                k = i - first
                if isfinite(x[t, i]):
                    last[k], seen[k] = x[t, i], t
                out[t, i] = last[k] if seen[k] >= 0 and t - seen[k] <= limit else nan
