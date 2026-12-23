"""Time x instrument arrays. A row is stamped with its END: row `t` holds what was known once `t` had passed."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd
from numba import get_num_threads
from numpy.lib.mixins import NDArrayOperatorsMixin

from qx.forming import RULES, bar_of, within


class Panel(NDArrayOperatorsMixin):
    """
    `values[k, i]` is instrument `i` over the interval that ended at `end[k]`. Behaves like its numpy array.
    A panel of one column, such as the market's return, combines with any other of the same times.

    `bar[k]` is the end of the bar that row `k` belongs to: its own, unless the panel shows a coarser bar `so_far`.
    """

    __slots__ = ("bar", "end", "instruments", "values")

    def __init__(
        self, values: np.ndarray, end: np.ndarray, instruments: tuple[str, ...], bar: np.ndarray | None = None
    ):
        self.values = np.asarray(values)
        self.end = np.asarray(end, dtype=np.int64)
        self.bar = self.end if bar is None else bar
        self.instruments = tuple(instruments)
        if self.values.shape != (len(self.end), len(self.instruments)):
            raise ValueError(f"{self.values.shape} values for {len(self.end)} times x {len(self.instruments)} columns")

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    def like(self, values: np.ndarray) -> Self:
        """Other values at the same times; one value a time is the same for every instrument."""
        if np.ndim(values) == 1:
            values = np.repeat(values[:, None], len(self.instruments), axis=1)
        return type(self)(values, self.end, self.instruments, None if self.bar is self.end else self.bar)

    def through(self, loop: Callable, *args) -> Self:
        """What a compiled `loop(values, *args, out)` writes into `out`, which numpy makes so that it can be a file."""
        out = np.empty(self.shape)
        loop(self.floats(), *args, out)
        return self.like(out)

    @property
    def forming(self) -> bool:
        return self.bar is not self.end

    def so_far(self, every: str, how: str = "last") -> Self:
        """
        The coarser bar as it stood at each row: `how` ("first", "last", "max", "min", "sum") over its rows until then.
        `qx.ta` then counts these bars, not rows: `ta.ema(x.so_far("1D"), 20)` is the average of 19 days and today.
        Together with a panel of plain rows it is one of plain rows again.
        """
        if how not in RULES.values():
            raise ValueError(f"how is one of {sorted(RULES.values())}, not {how!r}")
        bar = bar_of(self.end, every)
        return type(self)(self.through(within, bar, how, get_num_threads()).values, self.end, self.instruments, bar)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        widest = self.widest(*inputs)
        with np.errstate(divide="ignore", invalid="ignore"):  # unknown cells are ordinary
            result = getattr(ufunc, method)(*(x.values if isinstance(x, Panel) else x for x in inputs), **kwargs)
        return widest.like(result) if np.shape(result) == widest.shape else result

    def widest(self, *others) -> Self:
        """Checks that panels can be combined: the same times, and the same instruments or one column for them all."""
        widest = self
        for x in others:
            if isinstance(x, Panel):
                widest, narrow = (x, widest) if x.shape[1] > widest.shape[1] else (widest, x)
                if not x.same_times(widest) or narrow.shape[1] > 1 and narrow.instruments != widest.instruments:
                    raise ValueError("panels have different times or instruments; align them with at() and over()")
        if any(isinstance(x, Panel) and not x.same_bars(widest) for x in (self, *others)):
            return type(self)(widest.values, widest.end, widest.instruments)
        return widest

    def same_bars(self, other: Self) -> bool:
        if not (self.forming or other.forming):
            return True
        return self.bar is other.bar or np.array_equal(self.bar, other.bar)

    def same_times(self, other: Self) -> bool:
        return self.end is other.end or np.array_equal(self.end, other.end)

    def aligned(self, other: Self) -> bool:
        return self.same_times(other) and self.instruments == other.instruments

    def __getitem__(self, key):
        return self.values[key]

    def floats(self) -> np.ndarray:
        """The values as the compiled code wants them: float64, rows contiguous."""
        return np.ascontiguousarray(self.values, dtype=np.float64)

    def known(self) -> Self:
        """True where there is a value."""
        return self.like(np.isfinite(self.floats()))

    def where(self, condition: Self | np.ndarray, other: Self | float = np.nan) -> Self:
        """The values where the condition holds, `other` elsewhere."""
        return self.widest(condition, other).like(np.where(condition, self.values, other))

    def clip(self, low: Self | np.ndarray | float, high: Self | np.ndarray | float) -> Self:
        """The values, but none under `low` or over `high`."""
        return np.minimum(np.maximum(self, low), high)

    def log(self) -> Self:
        """The natural logarithm; `np.log` gives the same, but a type checker takes it for an array."""
        return self.like(np.log(self))

    def fill(self, value: float) -> Self:
        """Unknown cells take this value."""
        return self.where(~np.isnan(self.values), value)

    def shift(self, rows: int = 1) -> Self:
        """The values of `rows` rows earlier. A negative shift would read the future."""
        if rows < 0:
            raise ValueError("shift by a negative number of rows reads the future")
        if self.forming:
            raise ValueError("this panel shows a coarser bar so far, and rows are not bars: use qx.ta")
        out = self._unknown(*self.shape)
        out[rows:] = self.values[: len(self.end) - rows]
        return self.like(out)

    def at(self, times: np.ndarray, max_age: str | None = None) -> Self:
        """The last row that had ended by each time. Without one, or if it is older than `max_age`, NaN or False."""
        if (self.end[1:] <= self.end[:-1]).any():
            raise ValueError("the times of this panel do not rise")
        rows = np.searchsorted(self.end, times, side="right") - 1
        out = self._unknown(len(times), len(self.instruments))
        known = rows >= 0
        if max_age is not None:
            known &= times - self.end[np.maximum(rows, 0)] <= pd.Timedelta(max_age).value
        out[known] = self.values[rows[known]]
        return type(self)(out, times, self.instruments)

    def over(self, instruments: tuple[str, ...]) -> Self:
        """The same rows over other columns; an instrument this panel lacks is NaN or False."""
        if instruments == self.instruments:
            return self
        place = {name: i for i, name in enumerate(self.instruments)}
        out = self._unknown(len(self.end), len(instruments))
        for j, name in enumerate(instruments):
            if name in place:
                out[:, j] = self.values[:, place[name]]
        return type(self)(out, self.end, instruments, self.bar if self.forming else None)

    def baskets(self, groups: Mapping[str, Mapping[str, float]]) -> Self:
        """
        A column per group, the sum of its instruments' values times their weights; NaN if one of them is unknown.
        `close.log().baskets({"A/B": {"X:A": 1, "X:B": -1}})` is the logarithm of A's price in B.
        """
        place = {name: i for i, name in enumerate(self.instruments)}
        if unknown := {name for group in groups.values() for name in group} - place.keys():
            raise LookupError(f"this panel has no {', '.join(sorted(unknown))}")
        out = np.zeros((len(self.end), len(groups)))
        for j, group in enumerate(groups.values()):
            for name, weight in group.items():
                out[:, j] += weight * self.values[:, place[name]]
        return type(self)(out, self.end, tuple(groups), self.bar if self.forming else None)

    def _unknown(self, rows: int, columns: int) -> np.ndarray:
        """Cells to fill: true or false stays so, and what is not known is not true."""
        return np.zeros((rows, columns), bool) if self.values.dtype == bool else np.full((rows, columns), np.nan)

    def frame(self) -> pd.DataFrame:
        """The same as a pandas table: a row per time, a column per instrument."""
        return pd.DataFrame(self.values, index=pd.DatetimeIndex(self.end), columns=list(self.instruments))

    def __repr__(self) -> str:
        times = pd.DatetimeIndex(self.end[[0, -1]]) if len(self.end) else []
        return f"Panel({self.shape[0]} x {self.shape[1]}, {' .. '.join(map(str, times))})"


@dataclass(frozen=True)
class Rows:
    """A stream as it came: when each row was known, in that order, whose it is, and its columns."""

    time: np.ndarray
    instrument: np.ndarray
    columns: Mapping[str, np.ndarray]

    if TYPE_CHECKING:
        kind: int = 0  # of its events

        def __getattr__(self, column: str) -> np.ndarray: ...


class Table:
    """
    One stream's columns, each a Panel: `d.px.close`. All have the same `end` and `instruments`.
    `asked`: the columns that its stream names; a single name stands for that Panel.
    """

    def __init__(
        self,
        name: str,
        columns: Mapping[str, Panel],
        start: np.ndarray | None = None,
        asked: str | tuple[str, ...] = (),
    ):
        self._name, self._columns = name, columns
        self.start, self._asked = start, asked

    @cached_property
    def _shape(self) -> Any:
        """What has the times and instruments of all: not asked for early, as rows of a lake would be read for it."""
        return next(iter(self._columns.values())) if isinstance(self._columns, dict) else self._columns

    @property
    def end(self) -> np.ndarray:
        return self._shape.end

    @property
    def instruments(self) -> tuple[str, ...]:
        return self._shape.instruments

    def __getattr__(self, column: str) -> Panel:
        if column.startswith("__") or "_columns" not in self.__dict__:
            raise AttributeError(column)
        try:
            return self._columns[column]
        except KeyError:
            raise AttributeError(
                f"stream {self._name!r} has no column {column!r}; it has: {', '.join(self._columns)}"
            ) from None
        except LookupError as why:
            raise AttributeError(str(why)) from None

    @property
    def starts(self) -> np.ndarray:
        """When each bar begins."""
        if self.start is None:
            raise ValueError(f"stream {self._name!r} has rows, and this needs bars: give the stream an `every`")
        return self.start

    @property
    def columns(self) -> Mapping[str, Panel]:
        return self._columns

    @property
    def itself(self) -> Self | Panel:
        """What a strategy gets: the Panel, if the stream names one column."""
        return self._columns[self._asked] if isinstance(self._asked, str) else self

    @property
    def named(self) -> tuple[str, ...]:
        """The columns that the stream asks for by name."""
        return (self._asked,) if isinstance(self._asked, str) else self._asked

    def like(self, columns: Mapping[str, Panel], start: np.ndarray | None) -> Self:
        """The same stream at other times."""
        return type(self)(self._name, columns, start, self._asked)

    def __repr__(self) -> str:
        return f"Table({self._name!r}: {', '.join(self._columns)})"

    def rows(self) -> Rows:
        """Row by row, for `on_data`: `x.forced.price[event.row]`. Of bars, those with a value."""
        return self._rows

    @cached_property
    def _rows(self) -> Rows:
        names = self.named or tuple(self._columns)
        if (read := getattr(self._columns, "rows", None)) and (rows := read(names)) is not None:
            return rows
        cells = {c: self._columns[c].values for c in names}
        some = np.logical_or.reduce([~np.isnan(v) for v in cells.values()])
        k, i = np.divmod(np.flatnonzero(some), some.shape[1])  # np.nonzero gives views with strides
        return Rows(self.end[k], i, {c: v[k, i] for c, v in cells.items()})

    def so_far(self, every: str) -> Self:
        """The coarser bar as it stood at each row; see `Panel.so_far`. Of other columns than these, ask the panel."""
        known = {c: self._columns[c].so_far(every, RULES[c]) for c in self._columns if c in RULES}
        return type(self)(f"{self._name} so far", known)
