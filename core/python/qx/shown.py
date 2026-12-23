"""What a strategy shows of itself: the NamedTuple that `shows` returns, kept of every decision."""

from collections import namedtuple
from collections.abc import Callable
from functools import cache
from inspect import get_annotations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

ONE = (float, int, bool)
ONLY = "value"  # the column of a file that holds a single value a time


class Shown:
    """
    Room for `rows` decisions, in arrays that compiled code writes into. Types say what a field is: `float` is one
    value, `Floats` one per instrument, and a NamedTuple of such fields a table of its own.
    """

    def __init__(self, shows: Callable, instruments: int, rows: int):
        self.kind = kind_of(shows)
        self.cells = _room(self.kind, rows, instruments)
        self.count = np.zeros(1, np.int64)

    def last(self) -> Any:
        """What the last decision showed."""
        row = self.count[0] - 1

        def of(kind: type, cells: tuple) -> Any:
            shown = zip(_fields(kind).values(), cells, strict=True)
            return kind(*(cell[row] if isinstance(cell, np.ndarray) else of(its, cell) for its, cell in shown))

        return of(self.kind, self.cells)

    def frames(self, times: np.ndarray, names: tuple[str, ...]) -> Any:
        """The same NamedTuple with a Series or, by instrument, a DataFrame in the place of each value."""
        index = pd.DatetimeIndex(times)

        def framed(kind: type, cells: tuple) -> Any:
            return kind(*(_framed(cell, index, names) if isinstance(cell, np.ndarray) else framed(of, cell)
                          for of, cell in zip(_fields(kind).values(), cells, strict=True)))  # fmt: skip

        return framed(self.kind, self.cells)


def kind_of(shows: Any) -> type:
    """The NamedTuple that it says it returns."""
    kind = get_annotations(shows, eval_str=True).get("return")
    if not (isinstance(kind, type) and hasattr(kind, "_fields")):
        raise TypeError(f"{shows.__qualname__} says what it shows by its types: -> Shown, a NamedTuple of your own")
    for name, of in _fields(kind).items():
        if _is_table(of) and (odd := [n for n, t in _fields(of).items() if _is_table(t)]):
            raise TypeError(f"{kind.__name__}.{name} is a table, whose columns are values: {', '.join(odd)} is none")
    return kind


def values_of(shown: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """
    What one decision showed, for the journal: `one` value by name, `each` by name and instrument, and `tables`, which
    are again both. What is NaN is left out.
    """
    parts: dict[str, Any] = {"one": {}, "each": {}, "tables": {}}
    for name, value in shown._asdict().items():
        if hasattr(value, "_fields"):
            parts["tables"][name] = {k: v for k, v in values_of(value, names).items() if k != "tables"}
        elif np.ndim(value):
            numbers = zip(names, np.asarray(value, float).tolist(), strict=True)
            parts["each"][name] = {of: v for of, v in numbers if v == v}
        elif value == value:
            parts["one"][name] = float(value)
    return parts


def each(shown: Any, change: Callable) -> Any:
    """The same NamedTuple of changed tables."""
    return shown._make(each(value, change) if hasattr(value, "_fields") else change(value) for value in shown)


def save(shown: Any, folder: Path) -> None:
    """A parquet file per value, and a folder per table."""
    folder.mkdir()
    for k, (name, value) in enumerate(shown._asdict().items()):
        if hasattr(value, "_fields"):
            save(value, folder / f"{k:03}.{name}")
        else:
            whole = value.to_frame(ONLY) if isinstance(value, pd.Series) else value
            whole.to_parquet(folder / f"{k:03}.{name}.parquet")


def load(folder: Path) -> Any:
    found = {}
    for path in sorted(folder.iterdir()):
        name = path.name.split(".")[1]
        table = load(path) if path.is_dir() else pd.read_parquet(path)
        found[name] = table[ONLY].rename(None) if isinstance(table, pd.DataFrame) and list(table) == [ONLY] else table
    return namedtuple("Shown", found)(**found)


@cache
def recorded(shows: Callable, compile: bool) -> Callable:
    """Calls it and writes what it returns into the next row."""
    wrap: Callable = njit if compile else (lambda f: f)
    put = _putting(kind_of(getattr(shows, "py_func", shows)), wrap)

    @wrap
    def record(me, x, book, state, cells, count):
        put(shows(me, x, book, *state), cells, count[0])
        count[0] += 1

    return record


def _putting(kind: type, wrap: Callable) -> Callable:
    """`put(values, cells, row)`. A chain of one function per field, as each has a type of its own to the compiler."""

    @wrap
    def nothing(values, cells, row):
        pass

    @wrap
    def write(value, cells, row):
        cells[row] = value

    def then(before: Callable, i: int, one: Callable) -> Callable:
        @wrap
        def put(values, cells, row):
            before(values, cells, row)
            one(values[i], cells[i], row)

        return put

    put = nothing
    for i, of in enumerate(_fields(kind).values()):
        put = then(put, i, _putting(of, wrap) if _is_table(of) else write)
    return put


def _fields(kind: type) -> dict[str, Any]:
    return {name: of for name, of in get_annotations(kind, eval_str=True).items() if name in kind.__dict__["_fields"]}


def _is_table(of: object) -> bool:
    return hasattr(of, "_fields")


def _room(kind: type, rows: int, instruments: int) -> tuple:
    return tuple(
        _room(of, rows, instruments)
        if _is_table(of)
        else np.full((rows,) if of in ONE else (rows, instruments), np.nan)
        for of in _fields(kind).values()
    )


def _framed(cells: np.ndarray, index: pd.DatetimeIndex, names: tuple[str, ...]) -> pd.Series | pd.DataFrame:
    return pd.Series(cells, index) if cells.ndim == 1 else pd.DataFrame(cells, index, names, copy=False)
