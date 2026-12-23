# How to extend it

Everything here is plain Python in your own files. Nothing has to be registered.

## An indicator

First see whether `qx.ta`, `qx.ops.ts` or arithmetic on panels has it. If each value needs the one before, write one step:

```python
import qx


@qx.ta.indicator(0.0, 0.0)
def streak(state, x, gone):
    """How many bars in a row the price has risen."""
    last, n = state
    n = n + 1 if x > last > 0 else 0.0
    return (x, n), n
```

`streak(d.px.close)` is a panel. The state begins as the numbers given to `indicator`, with a decimal point each. Parameters come after
`gone`, and `window=20` in the call makes `gone` the value that leaves a window of 20 bars; it is NaN before, and without a window. A
step works on `x.so_far("1D")` too, without knowing of it.

## An order pattern

A function with numba's `njit` that gets `orders`, or a method of the strategy, which is compiled for you. `qx.tactics` has some.

```python
from numba import njit


@njit
def scale_in(orders, book, i, qty, parts):
    """One part of the way to `qty` at each decision."""
    step = qty / parts
    if abs(qty - book.qty[i]) > abs(step):
        orders.market(i, step)
    else:
        orders.target(i, qty)
```

## A source of data

Three methods: which tables there are, what one looks like, and the rows of a part of it. Bars, stamps, types, filters and the copy on
disk are done for you.

```python
from pathlib import Path

import pandas as pd
import pyarrow as pa
from qx.data import About, Part, Wanted


class Folder:
    """A folder with a file per table, each row dated by the start of its day."""

    def __init__(self, folder: str):
        self.folder = Path(folder)

    def _frame(self, table: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / f"{table}.csv", parse_dates=["date"])

    def tables(self) -> list[str]:
        return [path.stem for path in self.folder.glob("*.csv")]

    def describe(self, table: str, version: int | str | None) -> About:
        frame, changed = self._frame(table), (self.folder / f"{table}.csv").stat().st_mtime_ns
        if version not in (None, changed):
            raise LookupError(f"{table} has changed, and the old one is gone")
        columns = {field.name: str(field.type) for field in pa.Schema.from_pandas(frame)}
        whole = Part(f"{self.folder}/{table}#{changed}", len(frame), frame.date.min().value, frame.date.max().value)
        return About(columns, (whole,), changed, stamps="1D", time="date")

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        return pa.Table.from_pandas(self._frame(table)[columns], preserve_index=False)
```

With `sources={"mine": Folder("scores")}` in a run, a strategy reads `qx.Stream("mine:ranks.rank")`.

- **`stamps`** says what the time of a row means, and it is the one thing to get right: a row dated by the start of its day is known a day
  later.
- **`id` of a part** must change when its rows do. What is kept on disk goes by it.
- **`version`** must be refused when that version is gone, so that nobody repeats a run on other data without knowing.
- For parquet files and pandas frames there are `qx.Parquet` and `qx.Frames`.

## A sink

A class with a `name`, `write` and `close`, for `sinks` of a paper run.

```python
from qx.live.store import Record


class Large:
    """Prints the fills above some size."""

    name = "large fills"

    def __init__(self, least: float):
        self.least = least

    def write(self, records: list[Record]) -> None:
        for record in records:
            if record.kind == "fill" and abs(record.body["qty"] * record.body["price"]) > self.least:
                print(record.body["instrument"], record.body["qty"])

    def close(self) -> None:
        pass
```

`write` has a thread of its own. If it raises, the same records come again, so it must bear them twice. Give every connection a time-out.

## An exchange

**Its data, for paper:** a class with the methods of `LiveData` in `live/feed.py`. `live/binance_data.py` is the shortest example, with its
feeds in `live/binance.py` (bars) and `live/binance_events.py` (events). A package offers it by a name of its choice:

```toml
[project.entry-points."qx.live_data"]
some_name = "some_package:SomeData"  # called with the other settings as a dict of texts
```

- **`offers("funding")`** is asked with a table's name without venue, length and column; prices are always `ohlc`.
- **`feed`** gets the streams as the strategy wrote them, so it also makes the bars that `every` and `how` ask for, as `load` would.
- **`events`** is told by `follow(names)` for whom it should ask, again and again while the run goes on, and never asks for others. Who goes is
  cleared; what was still on its way of them is left out.
- **What a feed tells the tail:** `add` for rows that are final, `quiet` for a time without any, `pay` for funding. It begins where
  `tail.since` says, and with payments at `tail.first`, which lies before the start when a run goes on. Rows may come twice and in any order; the first
  one of its time counts, so tell none that may still change.
- **`connections()`** is for a feed that has some, as `Counted` in `live/feed.py` describes it: how often each failed or sent what cannot
  be read goes into the journal's `health`.
- **`history`** is a source as above, with the lake's table names. A part that still grows, such as today's, says `settled=False`.

**Real orders:** write what `live/exchange.py` lists; `live/ledger.py` keeps the orders on it. Between the ledger and a run a `Venue` is
still missing, as `live/venue.py` describes it: mind that after a restart a cancel may come twice, and must end only orders older than
itself. Neither has a switch in `Run` yet. Quantities are coins on our side: where a venue counts contracts, only this code divides by
their size, and multiplies what comes back.

## The engine

A rule of an exchange goes into `src/`, with a test whose numbers were checked by hand. The engine never learns what an indicator or a
strategy is.
