"""Trades and the order book of Binance's perpetuals as rows for an engine, from public endpoints."""

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from time import time_ns

import msgspec
import numpy as np

from qx.events import ASK, BID, CLEAR, LEVEL, QUOTE, TRADE, Events
from qx.live.binance import SOCKET, requests, symbol
from qx.live.feed import Counts
from qx.live.socket import Socket

BOOKS = "wss://fstream.binance.com/public/stream?streams="
DEEPEST = 1000  # levels of a side in a snapshot


class Trade(msgspec.Struct, tag="aggTrade", tag_field="e"):
    s: str
    p: float
    q: float
    m: bool  # the buyer was resting


class Best(msgspec.Struct, tag="bookTicker", tag_field="e"):
    s: str
    b: float
    B: float
    a: float
    A: float


class Change(msgspec.Struct, tag="depthUpdate", tag_field="e"):
    """New sizes of levels: the venue's updates `U` to `u`, after `pu`."""

    s: str
    U: int
    u: int
    pu: int
    b: list[tuple[float, float]]
    a: list[tuple[float, float]]


class Message(msgspec.Struct):
    data: Trade | Best | Change


class Snapshot(msgspec.Struct):
    lastUpdateId: int
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]


@dataclass
class _Book:
    """A book is known from a snapshot and every change since."""

    last: int | None = None  # the change it is known up to; None: a snapshot must come first
    waiting: list[Change] = field(default_factory=list)  # what came since we wait for one
    asked: bool = False
    snapshot: Snapshot | None = None


class EventFeed:
    """
    Fills `rows` as it hears. An event happens when we hear of it, by our clock, so that all of them are in order.
    `deep`: all levels, which change every 100 ms, instead of the best ones, at once.
    With the connection lost or a change missed, a book is cleared at once, until the venue has sent a whole one.
    """

    def __init__(self, names: Sequence[str], deep: bool):
        self.place = {symbol(name): i for i, name in enumerate(names)}
        self.rows: list[tuple[int, int, int, int, float, float]] = []
        self.holes = 0
        self._books = {name: _Book() for name in self.place}
        self._time = 0
        self._wanted: asyncio.Queue[str] = asyncio.Queue()
        self._read = msgspec.json.Decoder(Message, strict=False).decode
        topics = lambda what: "/".join(f"{name.lower()}@{what}" for name in self.place)
        self._sockets = [
            Socket(SOCKET + topics("aggTrade"), self.hear, name="trades"),
            Socket(
                BOOKS + topics("depth@100ms" if deep else "bookTicker"), self.hear, closed=self._forget, name="books"
            ),
        ]

    def connections(self) -> Counts:
        return {socket.name: asdict(socket.seen) for socket in self._sockets}

    async def run(self) -> None:
        """Until it is cancelled."""
        async with requests() as rest, asyncio.TaskGroup() as tasks:
            for socket in self._sockets:
                tasks.create_task(socket.run())
            while True:
                name = await self._wanted.get()
                self.take_snapshot(name, await rest.insist("depth", Snapshot, symbol=name, limit=DEEPEST))

    def take(self) -> tuple[Events, int]:
        """What came since the last time, and the time now: all that comes later is not before it."""
        self._pass(time_ns())
        rows, self.rows = self.rows, []
        time, instrument, kind, side, price, size = zip(*rows, strict=True) if rows else [()] * 6
        at = np.array(time, np.int64)
        events = Events(
            time=at,
            seen=at,
            instrument=np.array(instrument, np.int32),
            kind=np.array(kind, np.int8),
            side=np.array(side, np.int8),
            price=np.array(price, float),
            size=np.array(size, float),
        )
        return events, self._time

    def hear(self, message: bytes, received: int) -> None:
        self._pass(received)
        match self._read(message).data:
            case Trade() as t:
                self._tell(t.s, TRADE, BID if not t.m else ASK, [(t.p, t.q)])
            case Best() as b:
                self._tell(b.s, QUOTE, BID, [(b.b, b.B)])
                self._tell(b.s, QUOTE, ASK, [(b.a, b.A)])
            case Change() as change:
                self._change(change)

    def take_snapshot(self, name: str, snapshot: Snapshot) -> None:
        self._pass(time_ns())
        book = self._books[name]
        book.asked, book.snapshot = False, snapshot
        self._join(name, book)

    def _change(self, change: Change) -> None:
        book = self._books[change.s]
        if change.pu == book.last:
            book.last = change.u
            self._tell(change.s, LEVEL, BID, change.b)
            self._tell(change.s, LEVEL, ASK, change.a)
            return
        if book.last is not None:
            self.holes += 1
            book.last = None
            self._clear(change.s)
        book.waiting.append(change)
        self._join(change.s, book)

    def _join(self, name: str, book: _Book) -> None:
        """Puts the snapshot and the changes after it together, once there are both."""
        if book.snapshot is not None:
            first = book.snapshot.lastUpdateId
            book.waiting = [change for change in book.waiting if change.u >= first]
            if not book.waiting:
                return
            if book.waiting[0].U <= first:
                changes, snapshot = book.waiting, book.snapshot
                book.waiting, book.snapshot, book.last = [], None, changes[0].pu
                self._clear(name)
                self._tell(name, LEVEL, BID, snapshot.bids)
                self._tell(name, LEVEL, ASK, snapshot.asks)
                for change in changes:
                    self._change(change)
                return
            # it is older than what we have
            book.snapshot = None
        if not book.asked and book.waiting:
            book.asked = True
            self._wanted.put_nowait(name)

    def _pass(self, time: int) -> None:
        """Our clock may be set back; the time of events may not. No two messages have the same."""
        self._time = max(self._time + 1, time)

    def _forget(self) -> None:
        self._pass(time_ns())
        for name, book in self._books.items():
            book.last, book.waiting, book.snapshot = None, [], None
            self._clear(name)

    def _clear(self, name: str) -> None:
        self._tell(name, CLEAR, BID, [(0.0, 0.0)])
        self._tell(name, CLEAR, ASK, [(0.0, 0.0)])

    def _tell(self, name: str, kind: int, side: int, levels: Iterable[tuple[float, float]]) -> None:
        i = self.place[name]
        self.rows += [(self._time, i, kind, side, price, size) for price, size in levels]
