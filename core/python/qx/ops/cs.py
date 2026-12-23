"""Operations across instruments, each time on its own. Only the known cells of a row take part.

`mean`, `std`, `sum`, `count`, `quantile` and `corr` give one number per time, as a Panel of one column.
"""

from collections.abc import Mapping

import numpy as np

from qx.ops import sections
from qx.panel import Panel


def column(x: Panel, cells: np.ndarray, name: str) -> Panel:
    return Panel(cells.reshape(-1, 1), x.end, (name,))


def rank(x: Panel) -> Panel:
    """Above 0 and up to 1 for the largest. Ties share their average rank."""
    return x.through(sections.rank, 0, True)


def order(x: Panel, ties: str = "average") -> Panel:
    """1 for the smallest, 2 for the next. `ties`: "average", "min", "max", "first" (column order) or "dense"."""
    return x.through(sections.rank, sections.TIES.index(ties), False)


def place(x: Panel) -> Panel:
    """1 for the largest, 2 for the next. Ties go in column order."""
    return x.through(sections.place)


def top(x: Panel, n: int) -> Panel:
    """True for the `n` largest."""
    return place(x) <= n


def bins(x: Panel, count: int) -> Panel:
    """Quantile bins 0 .. count - 1. Rows of one value are NaN, and bins that ties leave empty are not numbered."""
    return x.through(sections.bins, count)


def mean(x: Panel) -> Panel:
    return column(x, sections.moments(x.floats())[0], "mean")


def std(x: Panel) -> Panel:
    """Of the whole population: divided by the count, not by one less."""
    return column(x, sections.moments(x.floats())[1], "std")


def sum(x: Panel) -> Panel:
    return column(x, np.nansum(x.floats(), axis=1), "sum")


def count(x: Panel) -> Panel:
    return column(x, np.isfinite(x.floats()).sum(axis=1), "count")


def quantile(x: Panel, q: float) -> Panel:
    return column(x, sections.quantile(x.floats(), np.array([q])), f"quantile {q}")


def demean(x: Panel) -> Panel:
    return x - mean(x)


def zscore(x: Panel) -> Panel:
    spread = std(x)
    return (x - mean(x)) / spread.where(spread > 0)


def winsorize(x: Panel, q: float = 0.01) -> Panel:
    """Clips each row to its `q` and `1 - q` quantiles."""
    return x.clip(quantile(x, q), quantile(x, 1 - q))


def scale(x: Panel, gross: float = 1.0) -> Panel:
    """Each row times a number that makes its absolute values add up to `gross`."""
    total = sum(abs(x))
    return x * gross / total.where(total > 0)


def corr(x: Panel, y: Panel) -> Panel:
    return column(x, _regression(y, x)[2], "corr")


def residual(y: Panel, x: Panel) -> Panel:
    """What the regression of `y` on `x` leaves, for example of a signal on size."""
    intercept, slope, _ = _regression(y, x)
    return y - (intercept + slope * x)


def neutralize(x: Panel, groups: Mapping[str, str]) -> Panel:
    """Less the mean of its group, given as instrument -> group. An instrument without a group becomes NaN."""
    names = sorted(set(groups.values()))
    place = {name: g for g, name in enumerate(names)}
    group = np.array([place[groups[i]] if i in groups else -1 for i in x.instruments])
    return x - x.through(sections.group_mean, group, len(names))


def _regression(y: Panel, x: Panel) -> np.ndarray:
    if not x.aligned(y):
        raise ValueError("panels have different times or instruments; align them with at() and over()")
    return sections.slope(y.floats(), x.floats())
