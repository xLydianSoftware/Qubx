"""Live on paper: wait for the data of a decision, or for its deadline, and decide."""

import asyncio
import contextlib
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import pandas as pd

from qx.data import Source, Tail
from qx.data.catalog import LAKE
from qx.live.begun import begin, described
from qx.live.beside import Beside
from qx.live.feed import Feed, LiveData, connections, live_data
from qx.live.joining import Listen, listed_now, prepared
from qx.live.live import Does, Open, Pulse
from qx.live.paper import LATEST, LAYOUT, Paper
from qx.live.session import Session
from qx.live.standing import Standing
from qx.live.store import Store
from qx.live.venue import Command
from qx.market import stream
from qx.schedule import DAY, Schedule, after
from qx.strategy import AnyStrategy, has

logger = logging.getLogger(__name__)

HELD_UP = 10 * 10**9  # a decision that is made so long after its time to wait is over is left out
LISTINGS = 900.0  # seconds between two looks at the listings
PAPER = "paper"  # what the account of a run is saved as


def paper(
    strategy: AnyStrategy,
    universe: str | Iterable[str],
    capital: float | dict[str, float],
    beside: Beside,
    duration: str,
    read_only: bool = False,
    **data: Any,
) -> None:
    """
    Trades live prices with paper money from now on. `data`: what else `load` takes. With the journal of a run that
    ended, however it did, it goes on: orders meet the bars since then, and a decision is made if its time to wait for
    data is not over.
    """
    for name in ("on_data", "on_fill", "on_order"):
        if has(strategy, name):
            raise ValueError(f"{type(strategy).__name__}: on bars nothing calls {name}; give Run fills of events")
    every = strategy.schedule()
    if every is None:
        raise ValueError(f"{type(strategy).__name__}.schedule() is None: on bars it decides on a schedule")
    if isinstance(capital, dict) and (lacking := exchanges_of(universe) - capital.keys()):
        there = ", ".join(capital)
        raise ValueError(f"no capital for the account {', '.join(sorted(lacking))}; there is some for: {there}")
    with beside.store() as store:
        kept = left_in(store, PAPER, capital)
        known = min(c["clock"] for c in kept["contracts"].values()) if kept else None
        universe = [universe] if isinstance(universe, str) else list(universe)
        listening = partial(listen, live_data(), strategy, universe, apart=isinstance(capital, dict), **data)
        tail, feed = listening(known)
        venue = Paper(tail, capital, kept)
        session = Session(strategy, tail.window, venue, store, read_only=read_only)
        with store.step():
            session.start(begin(store, venue.now, strategy, tail.instruments))
            store.save_state(PAPER, venue.now, venue.kept())
        growing = Growing(universe, listening) if any(":" not in name for name in universe) else None
        beside.run(Deciding(session, tail, feed, venue, every, growing), tail.began + pd.Timedelta(duration).value)


def left_in(store: Store, kind: str, capital: float | dict[str, float]) -> dict[str, Any] | None:
    """What the last run of this kind left, to go on from there; None in an empty journal."""
    kept = store.load_state(kind)
    if kept is None and store.journal("start"):
        raise ValueError("the journal is that of another run, whose positions this one would not have")
    if kept and kept.get("layout") != LAYOUT:
        raise ValueError(
            f"the journal has layout {kept.get('layout')} and this version of qx goes on from {LAYOUT}: "
            "end the run with the version that wrote it, or begin with a new journal"
        )
    if kept and kept["capital"] != capital:
        raise ValueError(f"the run began with {kept['capital']} and not with {capital}")
    return kept


def exchanges_of(universe: str | Iterable[str]) -> set[str]:
    """Of names, and of exchanges that stand for all they list."""
    return {name.partition(":")[0] for name in ([universe] if isinstance(universe, str) else universe)}


def listen(
    live: LiveData,
    strategy: AnyStrategy,
    universe: str | Iterable[str],
    known: int | None = None,
    sources: Mapping[str, Source] | None = None,
    **data: Any,
) -> tuple[Tail, Feed]:
    """The streams of a strategy up to now, and what keeps them there. `known`: up to when an earlier run had them."""
    if lacking := exchanges_of(universe) - live.exchanges():
        there = ", ".join(sorted(live.exchanges()))
        raise LookupError(f"there are no live data of {', '.join(sorted(lacking))}; there are of: {there}")
    if history := live.history():
        sources = {**(sources or {}), LAKE: history}
    now = pd.Timestamp.now("UTC").tz_localize(None)
    # a decision reads the last row of its signals; what they look back on is in the streams' history
    streams = {name: stream(asked) for name, asked in strategy.data().items()}
    span = max([DAY, *(2 * pd.Timedelta(s.every).value for s in streams.values() if isinstance(s.every, str))])
    first = None
    if known is not None:
        first, span = known - LATEST, max(span, now.value - known + DAY)
    tail = Tail(streams, universe, f"{span}ns", now, sources=sources, offers=live.offers, first=first, **data)
    return tail, live.feed(tail, tail.pushed)


def next_due(every: Schedule, tail: Tail, since: int, store: Store) -> int:
    """
    The first decision after `since` whose data can still be waited for. That those before are left out is a `message`:
    the run was stopped, or it or its machine stood still.
    """
    due = after(every, since)
    if tail.gate.deadline(due) >= (now := _now()):
        return due
    following = after(every, now - pd.Timedelta(tail.gate.wait).value - 1)
    text = f"no decisions from {pd.Timestamp(due)} until {pd.Timestamp(following)}: it was too late for them"
    logger.warning(text)
    store.record(now, "message", text=text, trouble="missed")
    return following


def step(session: Session, venue: Paper, due: int, late: frozenset[tuple[str, str]] = frozenset()) -> list[Command]:
    """What the orders did up to `due`, and its decision: all is in the journal, or nothing. Then its orders go out."""
    with session.store.step():
        _pass(session, venue, due)
        orders = session.decide(due, late)
        session.store.save_state(PAPER, due, venue.kept())
    send(session, venue)
    return orders


def send(session: Session, venue: Paper) -> None:
    """The account that exists only here has the orders when it is saved with them."""
    with session.store.step():
        session.send()
        _refusals(session, venue)
        session.store.save_state(PAPER, venue.now, venue.kept())


def hear(session: Session, tail: Tail, venue: Paper, due: int) -> None:
    """Fills go into the journal when their bars are known, not only at the next decision: others may follow it."""
    known = min(tail.since(tail.fills, name).value for name in tail.names)
    if venue.waits and venue.now < known < due:
        with session.store.step():
            _pass(session, venue, known)
            session.store.save_state(PAPER, known, venue.kept())


def _pass(session: Session, venue: Paper, t: int) -> None:
    for trade in venue.advance(t):
        session.on_fill(trade)
    _refusals(session, venue)


def _refusals(session: Session, venue: Paper) -> None:
    for time, instrument, qty, why in venue.refused():
        session.store.record(time, "refused", instrument=instrument, qty=qty, why=why)


@dataclass(frozen=True)
class Growing:
    """A universe with whole exchanges in it. `listen` gives all that is listed now; it is told what the run has met."""

    universe: Sequence[str]
    listen: Listen


class Deciding:
    """A run on bars."""

    def __init__(
        self,
        session: Session,
        tail: Tail,
        feed: Feed,
        venue: Paper,
        every: Schedule,
        growing: Growing | None = None,
    ):
        self.session, self.tail, self.feed, self.venue, self.every = session, tail, feed, venue, every
        self.strategy, self.names, self.instruments = session.strategy, tail.names, tail.instruments
        self.growing, self._news = growing, asyncio.Event()
        self._listening: asyncio.Task[None] | None = None
        self.due = next_due(every, tail, venue.now, session.store)
        self._delay: float | None = None

    @property
    def paused(self) -> bool:
        return self.session.paused

    @paused.setter
    def paused(self, paused: bool) -> None:
        self.session.paused = paused

    async def trade(self, stop: int) -> None:
        """Decides at every time of the schedule from now until `stop`."""
        news = self._news
        listening = self._listening = asyncio.create_task(self.feed.run(news.set))
        listening.add_done_callback(lambda task: news.set())  # so that its end is seen at once
        looking = asyncio.create_task(self.follow_listings())
        try:
            while self.due <= stop:
                while not self.tail.gate.ready(self.due, now := _now()):
                    until = self.due if now < self.due else self.tail.gate.deadline(self.due)
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(news.wait(), (until - now) / 1e9 + 0.001)
                    news.clear()
                    if self._listening.done():
                        self._listening.result()
                    hear(self.session, self.tail, self.venue, self.due)
                if now > self.tail.gate.deadline(self.due) + HELD_UP:
                    self.due = next_due(self.every, self.tail, self.due - 1, self.session.store)
                    continue
                late = self.tail.gate.open(self.due)
                sent = step(self.session, self.venue, self.due, late)
                self._delay = (_now() - self.due) / 1e9
                logger.info("%s: %d orders, %d late", pd.Timestamp(self.due), len(sent), len(late))
                self.due = next_due(self.every, self.tail, self.due, self.session.store)
        finally:
            looking.cancel()
            await asyncio.wait([looking])
            self._listening.cancel()
            await asyncio.wait([self._listening])  # until the connection is closed

    async def follow_listings(self) -> None:
        """Until it is cancelled: what exchanges have taken off since the start, or will, and what is new."""
        while True:
            await asyncio.sleep(LISTINGS)
            try:
                self.tail.gate.ends = await asyncio.to_thread(self.tail.listing_ends, _now())
                if self.growing:
                    listed = await asyncio.to_thread(listed_now, self.growing.universe, _now())
                    if new := listed - set(self.names):
                        await self._grow(self.growing.listen, new)
            except (LookupError, OSError, ValueError, TimeoutError, ExceptionGroup) as why:
                logger.warning("the instruments stay as they are: %r", why)
                text = f"new listings could not be looked at or taken in: {why!r}"
                self.session.store.record(_now(), "message", text=text, trouble="listings")

    async def _grow(self, listen: Listen, new: set[str]) -> None:
        met = min(c.clock for c in self.venue.contracts.values())
        joining = await prepared(listen, met, self._news.set)
        try:
            await joining.caught_up(lambda: self.tail, _now)
        except BaseException:
            await joining.stop()
            raise
        before, self._listening = self._listening, joining.listening
        self.join(joining.tail, joining.feed)
        self._news.set()
        if before:
            before.cancel()
            await asyncio.wait([before])
        logger.info("the universe has %s now", ", ".join(sorted(new)))

    def join(self, tail: Tail, feed: Feed) -> None:
        """Between two steps: the run goes on as after a restart, with the instruments of this tail."""
        store, came = self.session.store, set(tail.names) - set(self.names)
        with store.step():
            store.save_state(PAPER, self.venue.now, self.venue.kept())
            self.venue = Paper(tail, self.venue.capital, store.load_state(PAPER))
            its = described([i for i in tail.instruments if i.name in came])
            store.record(
                _now(), "universe", came=sorted(came), left=sorted(set(self.names) - set(tail.names)), instruments=its
            )
        self.session.move(tail.window, self.venue)
        self.tail, self.feed, self.names, self.instruments = tail, feed, tail.names, tail.instruments

    def standing(self, t: int) -> Standing:
        return self.venue.standing(t)

    def pulse(self, t: int) -> Pulse:
        return Pulse(
            waiting=0,
            late=self.tail.gate.late(t),
            delay=self._delay,
            connections=connections(self.feed),
            heard=self.tail.heard(),
        )

    def orders(self) -> list[Open]:
        return self.venue.orders()

    def act(self, does: Does, note: dict[str, Any] | None) -> Any:
        if note is None:
            return self.session.act(self.venue.now, does, None)
        # not later than a decision that still waits for its data
        t, store = min(_now(), self.due - 1), self.session.store
        with store.step():
            _pass(self.session, self.venue, t)
            store.save_state(PAPER, t, self.venue.kept())
        with store.step():
            answer = self.session.act(t, does, note)
        send(self.session, self.venue)
        return answer


def _now() -> int:
    return pd.Timestamp.now("UTC").value
