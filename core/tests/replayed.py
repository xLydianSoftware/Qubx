"""Live data made of days that are over, and a clock that goes as fast as they are told."""

import asyncio
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from qx.data import Tail
from qx.live.feed import EventFeed
from qx.market import Market, Stream

SECOND = 10**9


@dataclass
class Replayed:
    """
    `truth`: a market with all the streams, up to the end. Each exchange tells a row `late` seconds after its end, or at
    the times in `later` so many, and a payment `paid` seconds after its time. `now` is the clock.
    """

    truth: Market
    now: int
    late: Mapping[str, float] = field(default_factory=dict)
    later: Mapping[tuple[str, int], float] = field(default_factory=dict)
    paid: float = 1.0
    asked: list[str] = field(default_factory=list)

    def exchanges(self) -> frozenset[str]:
        return frozenset(i.exchange for i in self.truth.instruments)

    def history(self) -> None:
        """The lake: a run reads it up to its own now."""

    def offers(self, table: str) -> frozenset[str] | None:
        self.asked.append(table)
        return {"ohlc": frozenset(("open", "high", "low", "close", "volume"))}.get(table) or frozenset(
            ("funding_rate", "funding_interval_hours")
        )

    def feed(self, tail, streams: Mapping[str, Stream]) -> "Telling":
        return Telling(self, tail, streams)

    def events(self, names: Sequence[str], deep: bool) -> EventFeed:
        raise NotImplementedError

    def clocked(self, monkeypatch) -> None:
        """The run takes its time from here."""
        now = classmethod(lambda cls, tz=None: pd.Timestamp(self.now, tz=tz))
        monkeypatch.setattr(pd.Timestamp, "now", now, raising=False)
        monkeypatch.setattr("qx.live.loop._now", lambda: self.now)
        monkeypatch.setattr("qx.live.beside.time_ns", lambda: self.now)
        monkeypatch.setattr("qx.live.beside.LOOK", 0.001)  # real seconds, in which hours go by here


@dataclass
class Telling:
    data: Replayed
    tail: Tail
    streams: Mapping[str, Stream]

    async def run(self, news: Callable[[], None]) -> None:
        plan = defaultdict(list)
        for time, act in self._all():
            plan[max(time, self.data.now)].append(act)
        for time in sorted(plan):
            self.data.now = time
            for act in plan[time]:
                act()
            news()
            while news.__self__.is_set():  # the run has not looked yet  # ty: ignore[missing-attribute]
                await asyncio.sleep(0)
        await asyncio.sleep(3600)

    def _all(self):
        data, tail, flows = self.data, self.tail, self.data.truth.cashflows
        for stream in self.streams:
            table = data.truth.data[stream]
            columns = {c: table.columns[c].values for c in sorted(tail._series[stream].values)}
            for i, name in enumerate(table.instruments):
                exchange = name.partition(":")[0]
                for k in np.flatnonzero(table.end > tail.since(stream, name).value):
                    end = int(table.end[k])
                    wait = data.later.get((exchange, end), data.late.get(exchange, 1.0))
                    row = {c: v[k, i] for c, v in columns.items()}
                    yield end + int(wait * SECOND), lambda a=(stream, name, end, row): tail.add(*a)
                    # somebody looks when the time to wait is over
                    yield end + 20 * SECOND + 1, lambda: None
        for time, i, rate in zip(flows.time.tolist(), flows.instrument.tolist(), flows.rate.tolist(), strict=True):
            if time > tail.first:
                yield time + int(data.paid * SECOND), lambda a=(tail.names[i], time, rate): tail.pay(*a)
