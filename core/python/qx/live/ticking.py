"""Live on paper with quotes or the order book: the engine of a simulation, fed with what happens as it happens."""

import asyncio
import logging
from collections.abc import Iterable, Sequence
from dataclasses import replace
from time import time_ns
from typing import Any

import pandas as pd

from qx.data import Tail
from qx.events import Keeper
from qx.live.begun import begin, tell_lost
from qx.live.beside import Beside
from qx.live.feed import EventFeed, Feed, connections, live_data
from qx.live.following import Following
from qx.live.live import Does, Open, Pulse
from qx.live.loop import HELD_UP, left_in, listen, next_due
from qx.live.paper import LATEST, LAYOUT
from qx.live.running import Running
from qx.live.session import checked, tell, without_orders
from qx.live.standing import Standing, position, standing
from qx.live.store import Store
from qx.market import Market
from qx.orders import REFUSALS
from qx.simulate import Latency
from qx.strategy import AnyStrategy

logger = logging.getLogger(__name__)

# seconds; events keep their own times however long they wait for the engine
PIECE = 0.05
QUIET = 60 * 10**9  # without any event for so long, something is wrong
AHEAD = 5 * 10**9  # further ahead of the clock than this, the last event says that the clock was set back
SAVE = 10**9  # so long nothing is saved while nothing happens that the journal has
PAPER = "paper on events"  # what a run is saved as
# what the lake calls them, and whether they have all levels
FILLS: dict[tuple[str, ...], bool] = {("quotes", "trades"): False, ("orderbook_updates_l2", "trades"): True}


def paper_on_events(
    strategy: AnyStrategy,
    universe: str | Iterable[str],
    capital: float,
    beside: Beside,
    duration: str,
    fills: Sequence[str],
    latency: Latency,
    seen: str | None = None,
    **data: Any,
) -> None:
    """
    Trades live events with paper money from now on. `latency` begins when we hear of something, so it should hold the
    whole way to the venue and back. With the journal of a run that ended, however it did, it goes on, as after a lost
    connection: what happened in between nobody saw. `seen`: a folder for the events, as `Run.paper` says.
    """
    if tuple(fills) not in FILLS:
        raise ValueError(f"live there are these events: {', '.join(map(str, FILLS))}; not {tuple(fills)}")
    checked(strategy)
    with beside.store() as store:
        kept = left_in(store, PAPER, capital)
        known = begins(kept["time"], kept["decided"]) if kept else None
        live = live_data()
        tail, bars = listen(live, strategy, universe, known, **data)
        events = live.events(tail.names, deep=FILLS[tuple(fills)])
        running = Running(strategy, _on_events(tail, tail.began), tail.began, capital, latency)
        paper = Ticking(strategy, tail, bars, events, running, store, Keeper(seen) if seen else None)
        with store.step():
            about = begin(store, tail.began, strategy, running.instruments)
            if kept:
                paper.resume(kept)
            store.record(tail.began, "start", capital=capital, **about)
            paper.save()
        beside.run(paper, tail.began + pd.Timedelta(duration).value)


class Ticking:
    """The feeds, the engine and the journal of one run."""

    def __init__(
        self,
        strategy: AnyStrategy,
        tail: Tail,
        bars: Feed,
        events: EventFeed,
        running: Running,
        store: Store,
        keeper: Keeper | None = None,
    ):
        self.tail, self.bars, self.events, self.running, self.store = tail, bars, events, running, store
        self.keeper = keeper
        self.strategy, self.names, self.every = strategy, running.names, strategy.schedule()
        self.instruments = running.instruments
        self.paused = False
        self._delay: float | None = None
        self._paid: set[tuple[int, str]] = set()
        self._written = {"fills": 0, "refused": 0}
        self._held = dict.fromkeys(running.names, 0.0)  # by the fills written so far
        self._multipliers = [i.multiplier for i in running.instruments]
        self.began = self.now = self._heard = tail.began
        self._came = 0
        self._saved = (0, 0)  # when, and up to which record

    def save(self) -> None:
        engine = self.running.kept()
        since = begins(self.now, engine["decided"]) - LATEST
        self._paid = {p for p in self._paid if p[0] > since}
        own = {
            "layout": LAYOUT,
            "began": self.began,
            "time": self.now,
            "capital": float(self.running.book["deposits"][0]),
            "held": self._held,
            "paid": list(self._paid),
        }
        self.store.save_state(PAPER, self.now, own | engine)
        self._saved = (self.now, self.store.newest())

    def resume(self, kept: dict[str, Any]) -> None:
        tell_lost(self.store, kept["time"], self.running.resume(kept, self._window))
        self.began, self.now = kept["began"], kept["time"]
        self._paid = {(time, name) for time, name in kept["paid"]}
        self._held = kept["held"]
        # those on their way to us are in the journal
        self._written["fills"] = len(self.running.kernel.fills()["time"])

    async def trade(self, stop: int) -> None:
        due = self._next(self.now)
        following = Following(self.running, self.events, self._window, self.now)
        listening = [asyncio.create_task(run) for run in (self.bars.run(lambda: None), self.events.run())]
        try:
            while self.now < stop:
                await asyncio.sleep(rest(self.tail, due))
                for task in listening:
                    if task.done():
                        task.result()
                happened, self.now = self.events.take()
                if came := len(happened):
                    self._heard = int(happened.time[-1])
                self._came = came
                if self.keeper:
                    self.keeper.add(happened)
                with self.store.step():
                    self._pay(self.now)
                    self.running.meet(happened, self.now)
                    following.look(self.now)
                    if due is not None and self.now > self.tail.gate.deadline(due) + HELD_UP:
                        due = self._next(due - 1)
                    elif due is not None and self.tail.gate.ready(due, self.now):
                        if following.ready(due, self.now):
                            self._decide(due, self.now, following.blind())
                            due = self._next(due)
                    self._write()
                    # what is in the journal and what is held are of the same moment
                    if self.now - self._saved[0] > SAVE or self.store.newest() > self._saved[1]:
                        self.save()
            self._save_last()
        except asyncio.CancelledError:
            self._save_last()  # it waited, so its last step is whole
            raise
        finally:
            for task in listening:
                task.cancel()
            await asyncio.wait(listening)  # until the connections are closed
            if self.keeper:
                self.keeper.flush()

    def _next(self, since: int) -> int | None:
        return next_due(self.every, self.tail, since, self.store) if self.every else None

    def _window(self, t: int) -> Market:
        return _on_events(self.tail, t)

    def _save_last(self) -> None:
        with self.store.step():
            self.save()

    def _decide(self, due: int, now: int, blind: list[str]) -> None:
        open = self.tail.gate.open(due) | {("events", name) for name in blind}
        late = sorted(map(list, open))
        if self.paused or (late and self.strategy.late() == "hold"):
            self.store.record(due, "hold", late=late, paused=self.paused)
            return
        stale = without_orders(open, self.names)
        if shown := self.running.decide(self._window(due), due, now, stale):
            tell(self.store, due, self.strategy, shown, self.names)
        self._delay = (now - due) / 1e9
        book = self.running.book
        held = {name: qty for name, qty in zip(self.running.names, book["qty"].tolist(), strict=True) if qty}
        self.store.record(due, "decision", late=late, at=now, equity=float(book["worth"][0]), qty=held)

    def _pay(self, now: int) -> None:
        """A payment is for what is held when we hear of it, a minute after its time."""
        if not self.tail.payments:
            return
        told = self.tail.payments.copy()
        self.tail.payments.clear()
        news = sorted(payment for payment in told.keys() - self._paid if payment[0] > self.began)
        self._paid |= set(news)
        self.running.pay(now, [(name, told[time, name]) for time, name in news])

    def pulse(self, t: int) -> Pulse:
        late, heard = self.tail.gate.late(t), self.tail.heard()
        if t - self._heard > QUIET:
            late = [*late, "events"]
        if self.now - t > AHEAD:
            late = [*late, "clock"]
        for exchange in {name.partition(":")[0] for name in self.names}:
            heard.setdefault(exchange, {})["events"] = self._heard
        fare = connections(self.bars, self.events)
        return Pulse(waiting=self._came, late=late, delay=self._delay, connections=fare, heard=heard)

    def orders(self) -> list[Open]:
        return self.running.orders()

    def act(self, does: Does, note: dict[str, Any] | None) -> Any:
        if note is None:
            return self.running.act(self.now, does, look=True)
        with self.store.step():
            answer = self.running.act(self.now, does)
            self.store.record(self.now, "action", **note)
            self._write()
            self.save()
        return answer

    def standing(self, t: int) -> Standing:
        book, traded, positions = self.running.book, self.running.kernel.traded, {}
        for i, name in enumerate(self.running.names):
            qty, price, avg, fees, paid = (float(book[c][i]) for c in ("qty", "mark", "avg_price", "fees", "funding"))
            worth = qty * price * self._multipliers[i] if qty else 0.0
            made = traded[i] + worth + fees + paid
            positions[name] = position("main", qty, price, avg, self._multipliers[i], made, fees, paid)
        return standing({"main": float(book["deposits"][0])}, positions)

    def _write(self) -> None:
        kernel, names, written = self.running.kernel, self.running.names, self._written
        for kind, news in (("fills", kernel.fills), ("refused", kernel.refused)):
            columns = news(written[kind])
            written[kind] += len(columns["time"])
            for values in zip(*(column.tolist() for column in columns.values()), strict=True):
                row = dict(zip(columns, values, strict=True))
                row["instrument"] = names[row["instrument"]]
                if kind == "refused":
                    row["why"] = REFUSALS[row["why"]]
                else:
                    self._held[row["instrument"]] += row["qty"]
                    row |= {"held": self._held[row["instrument"]], "equity": float(self.running.book["worth"][0])}
                self.store.record(row.pop("time"), {"fills": "fill", "refused": "refused"}[kind], **row)


def begins(time: int, decided: int | None) -> int:
    """From when a next run needs the streams, if this one ends at `time`: it computes the last decision again."""
    return min(time, decided or time)


def rest(tail: Tail, due: int | None) -> float:
    """Seconds until the next piece, or the next decision if that waits for no row and comes first."""
    if due is None or tail.gate.open(due):
        return PIECE
    return min(max((due - time_ns()) / 1e9, 0.0), PIECE)


def _on_events(tail: Tail, t: int) -> Market:
    """What the strategy looks back on. Its orders meet events, not the bars of the window."""
    return replace(tail.window(t), prices=[])
