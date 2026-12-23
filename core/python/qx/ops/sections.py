"""The compiled loops behind `qx.ops.cs`: one row of instruments at a time, rows in parallel. Results as large as the
panel go into `out`."""

from math import isfinite, nan

import numpy as np
from numba import njit, prange


@njit
def known_order(row):
    """Columns of the known cells, smallest value first, equal values in column order."""
    columns = np.flatnonzero(np.isfinite(row))
    return columns[np.argsort(row[columns], kind="mergesort")]


@njit
def tie_end(row, order, first):
    """One past the last place that holds the same value as place `first`."""
    end = first + 1
    while end < len(order) and row[order[end]] == row[order[first]]:
        end += 1
    return end


# what equal cells get: the mean, the least or the most of their places, places in column order, or one place together
TIES = ("average", "min", "max", "first", "dense")


@njit(parallel=True, cache=True)
def rank(x, ties, share, out):
    """1 for the smallest known cell; with `share` divided by their number. `ties`: a place in TIES."""
    for t in prange(len(x)):
        out[t] = nan
        order = known_order(x[t])
        first = groups = 0
        while first < len(order):
            end = tie_end(x[t], order, first)
            groups += 1
            for k in range(first, end):
                place = ((first + 1 + end) / 2, first + 1.0, float(end), k + 1.0, float(groups))[ties]
                out[t, order[k]] = place / len(order) if share else place
            first = end


@njit(parallel=True, cache=True)
def place(x, out):
    """1 for the largest known cell, 2 for the next; equal values in column order."""
    for t in prange(len(x)):
        out[t] = nan
        for at, i in enumerate(known_order(-x[t])):
            out[t, i] = at + 1


@njit(parallel=True, cache=True)
def quantile(x, shares):
    out = np.full((len(x), len(shares)), nan)
    for t in prange(len(x)):
        cells = np.sort(x[t][np.isfinite(x[t])])
        for j, q in enumerate(shares):
            if len(cells):
                position = q * (len(cells) - 1)
                k = max(min(int(position), len(cells) - 2), 0)
                above = cells[min(k + 1, len(cells) - 1)]
                out[t, j] = cells[k] + (above - cells[k]) * (position - k)
    return out


@njit(parallel=True, cache=True)
def bins(x, count, out):
    """
    Bin edges lie at the shares 0, 1/count, .. 1 of the sorted cells. A cell's bin is the number of distinct edges
    below it, less one. Places are compared as whole numbers, so rounding never moves a cell to another bin.
    """
    for t in prange(len(x)):
        out[t] = nan
        order = known_order(x[t])
        last = len(order) - 1
        if last < 1 or x[t, order[0]] == x[t, order[last]]:
            continue
        first = edge = below = 0
        while first <= last:
            end = tie_end(x[t], order, first)
            while edge <= count and edge * last < first * count:  # between the previous value and this one
                below, edge = below + 1, edge + 1
            out[t, order[first:end]] = max(below - 1, 0)
            on_value = edge
            while edge <= count and edge * last <= (end - 1) * count:
                edge += 1
            below += edge > on_value
            first = end


@njit
def center(cells):
    """The mean, measured from the first cell so that equal cells are at no distance from it."""
    return cells[0] + (cells - cells[0]).mean()


@njit(parallel=True, cache=True)
def moments(x):
    """Mean and population standard deviation of each row."""
    mean, std = np.full((len(x), 1), nan), np.full((len(x), 1), nan)
    for t in prange(len(x)):
        cells = x[t][np.isfinite(x[t])]
        if len(cells):
            mean[t, 0] = center(cells)
            std[t, 0] = np.sqrt(((cells - mean[t, 0]) ** 2).mean())
    return mean, std


@njit(parallel=True, cache=True)
def slope(y, x):
    """Intercept and slope of each row's regression of `y` on `x`, and their correlation."""
    out = np.full((3, len(x), 1), nan)
    for t in prange(len(x)):
        both = np.isfinite(x[t]) & np.isfinite(y[t])
        a, b = x[t][both], y[t][both]
        if len(a) < 2:
            continue
        da, db = a - center(a), b - center(b)
        aa, ab, bb = (da * da).sum(), (da * db).sum(), (db * db).sum()
        if aa > 0:
            out[1, t, 0] = ab / aa
            out[0, t, 0] = center(b) - ab / aa * center(a)
            if bb > 0:
                out[2, t, 0] = ab / np.sqrt(aa * bb)
    return out


@njit(parallel=True, cache=True)
def group_mean(x, group, groups, out):
    for t in prange(len(x)):
        out[t] = nan
        total, count = np.zeros(groups), np.zeros(groups)
        for i in range(x.shape[1]):
            if isfinite(x[t, i]) and group[i] >= 0:
                total[group[i]] += x[t, i]
                count[group[i]] += 1
        for i in range(x.shape[1]):
            if group[i] >= 0 and count[group[i]]:
                out[t, i] = total[group[i]] / count[group[i]]
