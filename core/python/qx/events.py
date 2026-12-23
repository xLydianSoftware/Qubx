"""Trades, quotes and order book updates as one table of rows, for runs that match orders on events."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Self

import numpy as np

# mirrored in src/ticks.rs; kinds from 5 to 31 are yours: the engine only passes them on
TRADE, QUOTE, LEVEL, CLEAR, MARK = range(5)
BID, ASK = 1, -1
ROWS = 200_000  # that a `Keeper` writes at once

_TYPES = {
    "time": np.int64,
    "seen": np.int64,
    "instrument": np.int32,
    "kind": np.int8,
    "side": np.int8,
    "price": np.float64,
    "size": np.float64,
}


@dataclass(frozen=True)
class Events:
    """
    One row per event, by the venue's `time`; `seen` is when we received it. `instrument` is its place in the Market.

    Book rows (quotes, levels, clears) of one instrument and time are one update: `on_data` is called once for them.
    Build them with the functions below and `merge`. A Market takes many of them in a row, such as one per day. A run
    checks them and raises when a row makes no sense.
    """

    time: np.ndarray
    seen: np.ndarray
    instrument: np.ndarray
    kind: np.ndarray
    side: np.ndarray
    price: np.ndarray
    size: np.ndarray
    # rows by `seen`, when that is another order
    by_seen: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.time)

    def until(self, time: int) -> Self:
        """The rows we had received by `time`."""
        known = self.seen <= time
        return self.in_order({name: getattr(self, name)[known] for name in _TYPES})

    def save(self, folder: str | Path) -> None:
        for f in fields(self):
            if (column := getattr(self, f.name)) is not None:
                np.save(Path(folder) / f"{f.name}.npy", column)

    @classmethod
    def in_order(cls, columns: dict[str, np.ndarray]) -> Self:
        """Rows sorted by time, and the order by `seen` beside them where that is another one."""
        order = np.argsort(columns["time"], kind="stable")
        events = cls(**{name: column[order] for name, column in columns.items()})
        if (np.diff(events.seen) >= 0).all():
            return events
        return replace(events, by_seen=np.argsort(events.seen, kind="stable"))

    @classmethod
    def load(cls, folder: str | Path) -> Self:
        """Memory-mapped: only what a run reads is in memory."""
        return cls(**{path.stem: np.load(path, mmap_mode="r") for path in Path(folder).glob("*.npy")})


class Keeper:
    """Writes events to a folder as they come. `kept` reads them for a Market; the last ones only after `flush`."""

    def __init__(self, folder: str | Path):
        self.folder, self._parts, self._rows = Path(folder), [], 0
        self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, events: Events) -> None:
        if len(events):
            self._parts.append(events)
            self._rows += len(events)
        if self._rows >= ROWS:
            self.flush()

    def flush(self) -> None:
        if self._parts:
            events = merge(*self._parts)
            self._parts, self._rows = [], 0
            unfinished = self.folder / f"{events.time[0]}.part"
            unfinished.mkdir()
            events.save(unfinished)
            unfinished.rename(unfinished.with_suffix(""))


def kept(folder: str | Path) -> list[Events]:
    return [Events.load(path) for path in sorted(Path(folder).iterdir()) if not path.suffix]


def trades(time, instrument, side, price, size, seen=None) -> Events:
    """`side` is who took: +1 a buyer, -1 a seller."""
    return rows(TRADE, time, instrument, side, price, size, seen)


def quotes(time, instrument, bid, bid_size, ask, ask_size, seen=None) -> Events:
    """The best bid and ask. A side without a size is empty."""
    each = lambda column: np.broadcast_to(column, len(time))
    pair = lambda bids, asks: np.column_stack([each(bids), each(asks)]).ravel()
    both = lambda column: None if column is None else pair(column, column)
    size = np.nan_to_num(pair(bid_size, ask_size))
    return rows(QUOTE, both(time), both(instrument), np.tile([BID, ASK], len(time)), pair(bid, ask), size, both(seen))


def levels(time, instrument, side, price, size, seen=None) -> Events:
    """The new size of single price levels; zero removes one."""
    return rows(LEVEL, time, instrument, side, price, size, seen)


def marks(time, instrument, price, seen=None) -> Events:
    """The venue's own mark price, which replaces the mid as the instrument's mark."""
    return rows(MARK, time, instrument, 0, price, 0.0, seen)


def rows(kind, time, instrument, side, price, size, seen=None) -> Events:
    """Rows of any kind, in any order; scalars hold for all of them."""
    columns = {
        "time": time, "seen": time if seen is None else seen, "instrument": instrument, "kind": kind, "side": side,
        "price": price, "size": size,
    }  # fmt: skip
    return Events.in_order({k: np.broadcast_to(np.asarray(v, _TYPES[k]), len(time)) for k, v in columns.items()})


def merge(*parts: Events) -> Events:
    """All rows by time; rows of equal time keep the order of the parts."""
    return Events.in_order({name: np.concatenate([getattr(part, name) for part in parts]) for name in _TYPES})
