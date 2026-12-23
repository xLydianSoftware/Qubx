"""Puts rows of (symbol, time, value) on a time x instrument grid, aggregating the rows that fall in one bar."""

import numba
import numpy as np

RULES = {"only": 0, "first": 1, "last": 2, "sum": 3, "min": 4, "max": 5, "avg": 6, "count": 7}
BAND = 256


@numba.njit(nogil=True, cache=True)
def locate(time, offsets, runs, step, edges):
    """The bar `edges[i] .. edges[i + 1]` that each time of some runs, plus `step`, ends in: after its start, up to its
    end. -1 outside of them. The other runs' cells are left as they are."""
    rows = np.empty(len(time), np.int32)
    for r in runs:
        a, b = offsets[r], offsets[r + 1]
        i = np.searchsorted(edges, time[a] + step) - 1 if b > a else 0
        for k in range(a, b):
            t = time[k] + step
            while i + 1 < len(edges) and edges[i + 1] < t:
                i += 1
            rows[k] = i if i + 1 < len(edges) else -1
    return rows


@numba.njit(nogil=True, cache=True)
def place(rows, values, offsets, runs, columns, rule, out, bar, count):
    """
    Values `offsets[r] .. offsets[r + 1]`, in time order, go to `out[rows[k], column]` for each run r and its column.
    A row outside the panel is dropped. `bar` and `count` hold each column's current bar and the values in it, for a
    bar that goes on in the next call. NaNs count for nothing, so `last` is the last known value. False if rule "only"
    finds two rows.
    """
    at = offsets[runs]
    # some bars of all columns at a time: a panel larger than memory is then written once, from top to bottom
    for top in range(BAND, len(out) + BAND, BAND):
        for n in range(len(runs)):
            j, k, stop = columns[n], at[n], offsets[runs[n] + 1]
            while k < stop and rows[k] < top:
                i, v = rows[k], values[k]
                k += 1
                if i < 0:
                    continue
                if i != bar[j]:
                    bar[j], count[j] = i, 0
                elif rule == 0:
                    return False
                if rule > 0 and np.isnan(v):
                    continue
                known = count[j]
                count[j] = known + 1
                if rule == 7:
                    out[i, j] = known + 1
                elif known == 0 or rule == 2:
                    out[i, j] = v
                elif rule == 3:
                    out[i, j] += v
                elif rule == 4:
                    out[i, j] = min(out[i, j], v)
                elif rule == 5:
                    out[i, j] = max(out[i, j], v)
                elif rule == 6:
                    out[i, j] += (v - out[i, j]) / (known + 1)
            at[n] = k
    return True


@numba.njit(nogil=True, cache=True)
def gather(time, values, offsets, runs, instruments, first, last, width):
    """The rows of some runs with a time in `first .. last`, ordered by `(time - first) // width`, which has at most
    65536 values: time, instrument, value."""
    place = np.zeros(65537, np.int64)
    for r in runs:
        for t in time[offsets[r] : offsets[r + 1]]:
            if first <= t <= last:
                place[(t - first) // width + 1] += 1
    place = np.cumsum(place)
    n = place[-1]
    out_time, out_instrument, out_value = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n)
    for n in range(len(runs)):
        r, i = runs[n], instruments[n]
        for k in range(offsets[r], offsets[r + 1]):
            t = time[k]
            if first <= t <= last:
                bucket = (t - first) // width
                p = place[bucket]
                place[bucket] = p + 1
                out_time[p], out_instrument[p], out_value[p] = t, i, values[k]
    return out_time, out_instrument, out_value
