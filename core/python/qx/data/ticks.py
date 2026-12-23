"""Raw trades, quotes and book updates, as the chunks of Events a run matches orders on."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pyarrow as pa

from qx import events
from qx.data import store
from qx.data.catalog import SourceTable
from qx.data.query import Answer
from qx.data.reading import POOL, select
from qx.data.source import Part
from qx.events import ASK, BID, CLEAR, LEVEL, TRADE, Events
from qx.schedule import DAY

# lengths of a chunk: each divides a day
SPANS = [DAY // n for n in (1, 2, 4, 8, 24, 96, 288)]
# a chunk is in memory once while it is built
ROWS = 10_000_000
CHUNKS = 3
NOTHING = events.rows(0, np.empty(0), 0, 0, 0, 0)


@dataclass(frozen=True)
class Recorded:
    """One instrument's rows of one table."""

    table: SourceTable
    symbol: str
    instrument: int
    files: tuple[Part, ...]
    coins: float  # that a size of 1 is

    def rows(self, first: int, last: int) -> float:
        """About how many rows lie in `first .. last`, if each file's are spread evenly."""
        within = lambda f: (min(f.last, last) - max(f.first, first) + 1) / (f.last - f.first + 1)
        return sum(f.rows * within(f) for f in self.files)

    def read(self, first: int, last: int) -> Events | None:
        files = [f for f in self.files if f.first <= last and f.last >= first]
        if not files:
            return None
        ids = [self.symbol, *(f.id for f in files)]
        found = _kept(self.table.name, first, last, ids, partial(self._download, files, first, last))
        size = found.size if self.coins == 1 else found.size * self.coins
        return replace(found, instrument=np.full(len(found), self.instrument, np.int32), size=size)

    def _download(self, files: list[Part], first: int, last: int) -> Events:
        columns = [c for c in COLUMNS if c in self.table.about.columns]
        found = [as_events(*select(self.table, f, columns, [self.symbol], None, (first, last))) for f in files]
        return replace(events.merge(*found), by_seen=None)


# of the tables of trades, quotes and book updates
COLUMNS = ("side", "price", "size", "is_snapshot", "bid_price", "bid_amount", "ask_price", "ask_amount")


def chunks(parts: list[Answer], start: int, stop: int, coins: list[float]) -> list[Events]:
    """
    What the parts' tables recorded in `(start, stop)`, cut by venue time. First comes the state at
    `start`: the books and last quotes that the day until then left, as rows of that time.
    `coins`: how many a size of 1 is, for each instrument.
    """
    first, last = start // DAY * DAY, stop - 1
    sources = [s for part in parts for s in _sources(part, first, last, coins)]
    if not sources:
        names = ", ".join(sorted({part.tables[0].name for part in parts}))
        raise LookupError(f"nothing recorded in: {names}")
    a_day = sum(s.rows(first, last) for s in sources) * DAY / (last - first + 1)
    span = next((s for s in SPANS if a_day * s / DAY <= ROWS), SPANS[-1])
    times = range(first, last + 1, span)
    now = (start - first) // span
    with ThreadPoolExecutor(CHUNKS) as pool:
        later = pool.map(lambda t: _chunk(sources, t, t + span - 1), times[now + 1 :])
        found = [_opening(sources, times[: now + 1], span, start), *later]
    store.evict()
    return [chunk for chunk in found if len(chunk)]


def _opening(sources: list[Recorded], times: range, span: int, start: int) -> Events:
    """The state at `start`, and what follows in the last of the windows that begin at `times`."""

    def build() -> Events:
        state = NOTHING
        for t in times:
            rows = _merged(sources, t, t + span - 1)
            past = np.searchsorted(rows.time, start, side="right")
            state = standing(events.merge(state, _cut(rows, slice(None, past))))
        # seen when its last row was, so that nothing is known too early
        seen = max(start, state.seen.max(initial=start))
        at_start = replace(state, time=np.full(len(state), start), seen=np.full(len(state), seen))
        return events.merge(at_start, _cut(rows, slice(past, None)))

    last = times[-1] + span - 1
    return _kept("events", times[0], last, [f"from {start}", *_paths(sources, times[0], last)], build)


def standing(e: Events) -> Events:
    """The rows that still say how the books are after all of `e`: each instrument's levels, or its last quote."""
    row = np.arange(len(e))
    side = (e.side == ASK).astype(np.int64)
    cleared = np.full((e.instrument.max(initial=0) + 1, 2), -1)
    clears = e.kind == CLEAR
    cleared[e.instrument[clears], side[clears]] = row[clears]
    row = row[(e.kind != TRADE) & ~clears & (row > cleared[e.instrument, side])]
    # a level is its price; of quotes and marks there is one
    price = np.where(e.kind[row] == LEVEL, e.price[row], 0.0)
    keys = (price, side[row], e.kind[row], e.instrument[row])
    order = np.lexsort(keys)
    ends = np.ones(len(order), bool)
    ends[:-1] = np.logical_or.reduce([key[order][1:] != key[order][:-1] for key in keys])
    row = row[order[ends]]
    row = row[(e.kind[row] != LEVEL) | (e.size[row] > 0)]
    return _cut(e, row[np.lexsort((side[row], e.instrument[row]))])


def _cut(e: Events, rows: slice | np.ndarray) -> Events:
    return Events(**{name: column[rows] for name, column in vars(e).items() if name != "by_seen"})


def _sources(part: Answer, first: int, last: int, coins: list[float]) -> Iterator[Recorded]:
    table = part.tables[0]
    files = sorted((f for f in table.parts if f.first <= last and f.last >= first), key=lambda f: (f.first, f.id))
    for i, key in zip(part.at.tolist(), (key.decode() for key in part.keys.tolist()), strict=True):
        if mine := tuple(f for f in files if f.keys is None or f.keys[0] <= key <= f.keys[1]):
            yield Recorded(table, key, i, mine, coins[i])


def _chunk(sources: list[Recorded], first: int, last: int) -> Events:
    paths = _paths(sources, first, last)
    return _kept("events", first, last, paths, partial(_merged, sources, first, last)) if paths else NOTHING


def _merged(sources: list[Recorded], first: int, last: int) -> Events:
    return events.merge(NOTHING, *(e for e in POOL.map(lambda s: s.read(first, last), sources) if e is not None))


def _paths(sources: list[Recorded], first: int, last: int) -> list[str]:
    """What the merged rows are made of. Rows of equal time keep the order of the sources."""
    files = ((k, s, f) for k, s in enumerate(sources) for f in s.files if f.first <= last and f.last >= first)
    return [f"{k} {s.instrument} {f.id}" + (f" x{s.coins}" if s.coins != 1 else "") for k, s, f in files]


def _kept(table: str, first: int, last: int, paths: list[str], build: Callable[[], Events]) -> Events:
    minutes = (last + 1 - first) // 60_000_000_000
    home = store.kept(table, f"{np.datetime64(first, 'ns').astype('M8[m]')}+{minutes}m", [sorted(paths), []])
    if not (blocks := store.read(home)):
        columns = {name: c for name, c in vars(build()).items() if c is not None}
        store.write(home, [], np.zeros(1), columns, whole=True)
        blocks = store.read(home)
    return Events(time=blocks[0].time, **blocks[0].columns)


def as_events(data: pa.Table, time: np.ndarray, seen: np.ndarray) -> Events:
    """What kind of rows a table holds follows from its columns. Sides are 0 for a buyer or a bid, 1 for a seller or an
    ask."""
    c = {name: data[name].to_numpy() for name in data.column_names if name in COLUMNS}
    if "bid_price" in c:
        return events.quotes(time, 0, c["bid_price"], c["bid_amount"], c["ask_price"], c["ask_amount"], seen)
    if not c.keys() >= {"side", "price", "size"}:
        raise LookupError(f"orders fill on trades, quotes or book updates; this has: {', '.join(data.column_names)}")
    side = np.where(c["side"] == 0, BID, ASK)
    if "is_snapshot" not in c:
        return events.trades(time, 0, side, c["price"], c["size"], seen)
    whole = c["is_snapshot"].astype(bool)
    begins = whole.copy()
    begins[1:] &= ~whole[:-1] | (time[1:] != time[:-1])
    empty = [events.rows(CLEAR, time[begins], 0, side, 0.0, 0.0, seen[begins]) for side in (BID, ASK)]
    return events.merge(*empty, events.levels(time, 0, side, c["price"], c["size"], seen))
