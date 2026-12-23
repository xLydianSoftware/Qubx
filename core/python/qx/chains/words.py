"""What the words of an expression compute, by `qx.ops`."""

from collections.abc import Callable

import numpy as np

from qx.chains.lengths import rows
from qx.chains.values import Value, over_time, together
from qx.ops import cs, ts
from qx.panel import Panel


def truths(x: np.ndarray | float | bool) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype != bool:
        raise TypeError("& | ~ and iff() take what is true or false, such as x > 0, not numbers")
    return a


def lag(x: Value, length: str) -> Value:
    panel = over_time(x, "lag")
    return ts.shift(panel, rows(panel, length))


def ret(x: Value, length: str) -> Value:
    panel = over_time(x, "ret")
    return ts.growth(panel, rows(panel, length))


def diff(x: Value, length: str) -> Value:
    panel = over_time(x, "diff")
    return ts.change(panel, rows(panel, length))


def ffill(x: Value) -> Value:
    return ts.ffill(over_time(x, "ffill"))


def _along(how: Callable[..., Panel], x: Value, over: str, least: int, *more: float) -> Value:
    panel = over_time(x, "a window")
    window = rows(panel, over)
    if window < 1:
        raise ValueError(f"{over!r} is less than a bar")
    return how(panel, window, *more, known=least / window)


def _count(x: Panel, window: int, known: float) -> Panel:
    return ts.sum(x.known(), window, known)


ALONG: dict[str, Callable[..., Value]] = {
    name: lambda x, over, least, *more, how=how: _along(how, x, over, least, *more)
    for name, how in {
        "sum": ts.sum, "mean": ts.mean, "max": ts.max, "min": ts.min, "std": ts.std, "median": ts.median,
        "count": _count, "quantile": ts.quantile,
    }.items()
}  # fmt: skip


def corr(x: Value, y: Value, over: str, least: int | None) -> Value:
    a, b = together((x, y))
    a = over_time(a, "corr")
    window = rows(a, over)
    return ts.corr(a, over_time(b, "corr"), window, known=(least or window) / window)


def _std(x: Panel) -> Panel:
    n = cs.count(x)
    return cs.std(x) * np.sqrt(n / (n - 1).where(n > 1))


ACROSS: dict[str, Callable[..., Value]] = {
    "sum": cs.sum, "mean": cs.mean, "max": lambda x: cs.quantile(x, 1.0), "min": lambda x: cs.quantile(x, 0.0),
    "std": _std, "median": lambda x: cs.quantile(x, 0.5), "count": cs.count, "quantile": cs.quantile,
}  # fmt: skip


def corr_across(x: Value, y: Value) -> Value:
    a, b = together((x, y))
    return cs.corr(over_time(a, "corr"), over_time(b, "corr"))


def rank(x: Value, desc: bool, method: str, pct: bool) -> Value:
    x = over_time(x, "rank")
    place = cs.order(x.like(-x.floats()) if desc else x, method)
    if not pct:
        return place
    # as pandas has it: of dense places, the last one is 1
    return place / (cs.quantile(place, 1.0) if method == "dense" else cs.count(x))
