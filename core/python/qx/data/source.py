"""Where data comes from: the lake, a folder of parquet files, frames in memory, or a `Source` of your own."""

import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.util import hash_pandas_object

# columns that hold the time of a row, the first that a table has
CLOCKS = ("timestamp", "ts_event", "time", "date")


@dataclass(frozen=True)
class Part:
    """
    Rows that are read together, such as a file. `id` changes when they do: what is kept on disk goes by it.
    `first`, `last`: the range of their times in ns. `keys`: the range of their symbols, if it is known.
    `settled`: False for one that still grows, such as today's. It is kept on disk by itself, so that nothing else is
    read again when it changes.
    """

    id: str
    rows: int
    first: int
    last: int
    keys: tuple[str, str] | None = None
    settled: bool = True


@dataclass(frozen=True)
class About:
    """
    A table. `columns`: name -> type, as arrow or Iceberg write it. `version` changes when anything does.

    `stamps`: what the time of a row means. "end": all of it was known then. A length such as "1h": it is the start of
    an interval that long, known when that is over. "unsaid": a stream has to give a `delay`. There is no default, as
    the wrong one shows a strategy the future.
    `time`: the column that dates a row. `seen`: the one that says when it was received, if that is later.
    `key`: the column that says whose a row is. Without it that is the only one called instrument, symbol, base, asset
    or coin; with two of them a stream has to say `by`.
    `rules`: how a column adds up over a longer bar, such as `{"volume": "sum"}`.
    `whole`: a part is read for all symbols at once, and not again for others.
    """

    columns: dict[str, str]
    parts: tuple[Part, ...]
    version: int | str
    stamps: str
    time: str = "timestamp"
    seen: str | None = None
    key: str | None = None
    rules: dict[str, str] = field(default_factory=dict)
    whole: bool = True

    def __post_init__(self):
        if self.stamps not in ("end", "unsaid"):
            pd.Timedelta(self.stamps)
            if self.seen:
                raise ValueError(
                    f"a row that covers {self.stamps} is known when that is over: leave out seen={self.seen!r}"
                )


@dataclass(frozen=True)
class Wanted:
    """What will be used of a part. A source may give more; it may not give less."""

    time: str
    first: int
    last: int
    key: str | None = None
    keys: list[str] | None = None  # None: all


class Source(Protocol):
    """
    Three methods, and `load(..., sources={"mine": source})` reads its tables as `mine:table.column`.

    Filtering, types, bars, stamps and the copy on disk are done for you. An error in `read` ends the load.
    """

    def tables(self) -> list[str]: ...

    def describe(self, table: str, version: int | str | None) -> About:
        """As it is now, or as it was at a version. Raises when that is gone: other data must not look the same."""

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        """These columns of a part. One that this part does not have is left out."""


type Stamps = str | Mapping[str, str]


class Parquet:
    """
    A folder: `scores.parquet`, or all files below `scores/`, are the table `scores`.
    `stamps`: as in `About`, "end" or a length such as "1D"; a dict if tables differ.
    """

    def __init__(self, folder: str | Path, stamps: Stamps):
        self.folder, self.stamps = Path(folder), stamps

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Parquet) and (self.folder, self.stamps) == (other.folder, other.stamps)

    def tables(self) -> list[str]:
        if not self.folder.is_dir():
            raise LookupError(f"there is no folder {self.folder}")
        return sorted({p.name.removesuffix(".parquet") for p in self.folder.iterdir() if p.is_dir() or _parquet(p)})

    def describe(self, table: str, version: int | str | None) -> About:
        one = self.folder / f"{table}.parquet"
        paths = [one] if one.exists() else sorted(p for p in (self.folder / table).rglob("*") if _parquet(p))
        if not paths:
            raise LookupError(f"{self.folder / table} has no parquet files")
        columns: dict[str, str] = {}
        for schema in map(pq.read_schema, paths):
            columns |= {f.name: str(f.type) for f in schema}
        time = clock(columns, table)
        parts = tuple(_part(p, time) for p in paths)
        now = same(version, digest([p.id for p in parts]), table)
        return About(columns, tuple(p for p in parts if p.rows), now, meaning(self.stamps, table, columns[time]), time)

    def add(self, table: str, frame: pd.DataFrame) -> None:
        """
        One more file of the table. Who reads meanwhile sees it whole or not at all. A live run looks at all files of it
        at every decision, 0.2 ms each.
        """
        if (one := self.folder / f"{table}.parquet").exists():
            raise ValueError(f"{one} is the whole table: move it into a folder {table} to add to it")
        path = self.folder / table / f"{time.time_ns()}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_arrow(frame)[0], written := path.with_suffix(".unfinished"))
        written.rename(path)

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        with pq.ParquetFile(part.rpartition("#")[0]) as file:
            return read_groups(file, columns, wanted)


class Frames:
    """DataFrames by table name. The time is a column, or the index. `stamps`: as for `Parquet`."""

    def __init__(self, frames: Mapping[str, pd.DataFrame], stamps: Stamps):
        self._tables, self.stamps = {name: _arrow(frame) for name, frame in frames.items()}, stamps

    def tables(self) -> list[str]:
        return sorted(self._tables)

    def describe(self, table: str, version: int | str | None) -> About:
        data, own = self._tables[table]
        columns = {f.name: str(f.type) for f in data.schema}
        time = clock(columns, table)
        when = nanoseconds(data[time])
        parts = (Part(own, len(data), int(when.min()), int(when.max())),) if len(data) else ()
        return About(columns, parts, same(version, own, table), meaning(self.stamps, table, columns[time]), time)

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        return self._tables[table][0].select(columns)


def meaning(stamps: Stamps, table: str, kind: str) -> str:
    """Of the stamps of one table."""
    own = stamps if isinstance(stamps, str) else stamps.get(table)
    if own is None:
        raise LookupError(f"say what the times of {table!r} mean: stamps={{{table!r}: 'end'}}, or a length as '1D'")
    if own == "end" and kind.startswith("date"):
        raise ValueError(f"{table} is dated by days, and a day is known when it is over: stamps='1D', not 'end'")
    if own != "end":
        pd.Timedelta(own)
    return own


def clock(columns: Mapping[str, str], table: str) -> str:
    """The column that dates the rows of a table."""
    dated = [c for c, kind in columns.items() if kind.startswith(("timestamp", "date"))]
    if found := next((c for c in (*CLOCKS, *dated) if c in dated), None):
        return found
    raise LookupError(f"{table} has no column with a time; it has: {', '.join(columns)}")


def nanoseconds(time: pa.ChunkedArray) -> np.ndarray:
    return time.cast(pa.timestamp("ns", getattr(time.type, "tz", None))).cast(pa.int64()).to_numpy()


def read_groups(file: pq.ParquetFile, columns: list[str], wanted: Wanted) -> pa.Table:
    """The row groups of a parquet file that can hold what is wanted."""
    names = file.schema_arrow.names
    groups = [g for g in range(file.num_row_groups) if _may_hold(file.metadata.row_group(g), names, wanted)]
    return file.read_row_groups(groups, [c for c in columns if c in names], use_threads=False)


def digest(what: list[str]) -> str:
    return hashlib.sha256("\n".join(what).encode()).hexdigest()[:16]


def same(asked: int | str | None, now: str, table: str) -> str:
    """For a source that keeps no history."""
    if asked not in (None, now):
        raise LookupError(f"{table} has changed since version {asked}, and its source does not keep the old one")
    return now


def _may_hold(group: pq.RowGroupMetaData, names: list[str], wanted: Wanted) -> bool:
    stats = lambda column: group.column(names.index(column)).statistics
    when = stats(wanted.time)
    if when and when.has_min_max and not (_ns(when.min) <= wanted.last and _ns(when.max) >= wanted.first):
        return False
    if wanted.keys is None:
        return True
    whose = stats(wanted.key)
    return not (whose and whose.has_min_max) or any(whose.min <= key <= whose.max for key in wanted.keys)


def _part(path: Path, time: str) -> Part:
    about, file = path.stat(), pq.read_metadata(path)
    at = file.schema.to_arrow_schema().names.index(time)
    stats = [file.row_group(g).column(at).statistics for g in range(file.num_row_groups)]
    if all(s and s.has_min_max for s in stats):
        first, last = min((_ns(s.min) for s in stats), default=0), max((_ns(s.max) for s in stats), default=0)
    else:
        when = nanoseconds(pq.read_table(path, columns=[time])[time])
        first, last = int(when.min()), int(when.max())
    return Part(f"{path.resolve()}#{about.st_mtime_ns}-{about.st_size}", file.num_rows, first, last)


def _parquet(path: Path) -> bool:
    return path.suffix == ".parquet" and path.is_file()


def _arrow(frame: pd.DataFrame) -> tuple[pa.Table, str]:
    """As a table, and a digest of all that is in it."""
    if isinstance(frame.index, pd.DatetimeIndex):
        frame = frame.rename_axis(frame.index.name or CLOCKS[0]).reset_index()
    # ty: ignore[not-callable]  pandas.util finds it when asked
    rows = hashlib.sha256(hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()
    return pa.Table.from_pandas(frame, preserve_index=False), digest([repr(frame.dtypes.to_dict()), rows])


def _ns(time) -> int:
    return int(np.datetime64(time, "ns").astype(np.int64))
