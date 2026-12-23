from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, Panel, Strategy, Table, audit, events
from qx.market import Settlements
from qx.ops import cs, ts
from qx.schedule import Every

DAY = pd.Timedelta("1D").value


def market() -> Market:
    prices = np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, (120, 5)), axis=0))
    names = tuple(f"X:C{i}" for i in range(5))
    end = pd.Timestamp("2024-01-01").value + DAY * np.arange(1, 121)
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), Panel(prices, end, names)), start=end - DAY)
    return Market(tuple(Instrument(n, 0.01, 0.001, taker=0.0005, maker=0.0002) for n in names), px, {"px": px})


@dataclass(frozen=True)
class Signals(Strategy):
    peek: str = ""

    def signals(self, d):
        close = d.px.close
        honest = {"rank": cs.rank(ts.zscore(close, 20)), "calm": ts.ewm(close, 10)}
        if self.peek == "whole sample":
            honest["calm"] = close / close.values.mean(axis=0)
        if self.peek == "tomorrow":
            honest["rank"] = close.like(np.vstack([close[1:], close[-1:]]))
        return given(**honest)


def test_an_honest_strategy_passes():
    assert audit(Signals(), market(), "2024-02-01", "2024-04-30").empty


@pytest.mark.parametrize("peek, signal", [("whole sample", "calm"), ("tomorrow", "rank")])
def test_reading_the_future_is_found(peek, signal):
    found = audit(Signals(peek), market(), "2024-02-01", "2024-04-15")
    assert set(found.signal) == {signal} and found.time.nunique() == 10 and set(found.instrument) == set(market().names)


class Pairs(NamedTuple):
    first: np.ndarray
    second: np.ndarray
    size: Panel


@dataclass(frozen=True)
class Grouped(Strategy):
    """Trades pairs of instruments, which it must not choose by how they end."""

    peek: str = ""

    def signals(self, d):
        close = d.px.close
        size = Panel(ts.zscore(close, 20)[:, :2], close.end, ("A", "B"))
        if self.peek == "pairs.size":
            size = size.like(np.vstack([size[1:], size[-1:]]))
        first = np.argsort(close[-1])[:2] if self.peek == "pairs.first" else np.array([0, 1])
        strike = close[-1] if self.peek == "strike" else close[0]
        return given(pairs=Pairs(first, np.array([2, 3]), size), strike=strike)


def test_an_honest_group_passes():
    assert audit(Grouped(), market(), "2024-02-01", "2024-04-15").empty


@pytest.mark.parametrize("peek", ["pairs.size", "pairs.first", "strike"])
def test_a_group_and_what_is_fixed_that_read_the_future_are_found(peek):
    found = audit(Grouped(peek), market(), "2024-02-01", "2024-04-15")
    assert set(found.signal) == {peek}
    if peek == "pairs.size":
        assert set(found.instrument) == {"A", "B"}


@dataclass(frozen=True)
class Tape(Strategy):
    """Reads how many events there are."""

    peek: bool = False

    def signals(self, d):
        cut = len(d.prices) if self.peek else np.searchsorted(np.sort(d.prices.seen), FIRST, side="right")
        return given(seen=Panel(np.array([[float(cut)]]), np.array([FIRST]), ("X:C0",)))


FIRST = pd.Timestamp("2024-02-01").value


def test_events_are_cut_by_when_they_were_seen():
    time = FIRST + DAY * np.arange(-5, 60)
    late = events.trades(time, 0, 1, 100.0, 1.0, seen=time + 10 * DAY)
    m = replace(market(), prices=late)
    assert audit(Tape(), m, "2024-02-01", "2024-03-20").empty
    assert (late.until(FIRST + 20 * DAY).time <= FIRST + 10 * DAY).all() and len(late.until(FIRST + 20 * DAY)) == 16
    assert set(audit(Tape(peek=True), m, "2024-02-01", "2024-03-20").signal) == {"seen"}


def test_events_in_chunks_and_later_settlements_are_cut_too():
    class Known(Strategy):
        def schedule(self):
            return Every("1D")

        def signals(self, d):
            rows, ends = sum(map(len, d.events)), len(d.settlements.time)
            return given(seen=Panel(np.array([[float(rows), float(ends)]]), np.array([FIRST]), ("X:C0", "X:C1")))

    time = FIRST + DAY * np.arange(60)
    chunks = [events.trades(time[at], 0, 1, 100.0, 1.0) for at in (slice(0, 30), slice(30, 60))]
    ends = Settlements(np.array([FIRST + 40 * DAY]), np.array([0]), np.array([1.0]))
    found = audit(Known(), replace(market(), prices=chunks, settlements=ends), "2024-02-01", "2024-03-20", times=3)
    at_first = found[found.time == found.time.min()]
    assert at_first.with_future.tolist() == [60, 1] and at_first.without.iloc[0] < 60 and at_first.without.iloc[1] == 0


@pytest.mark.parametrize("ahead, honest", [("0D", True), ("7D", False)])
def test_that_an_instrument_will_be_delisted_is_the_future(ahead, honest):
    gone = pd.Timestamp("2024-04-01").value
    m = market()
    m = replace(m, instruments=(replace(m.instruments[0], delisted=gone), *m.instruments[1:]))

    @dataclass(frozen=True)
    class Leaves(Strategy):
        def signals(self, d):
            ends = np.array([np.inf if x.delisted is None else x.delisted for x in d.instruments])
            close = d.px.close
            return given(ending=close.like(ends <= close.end[:, None] + pd.Timedelta(ahead).value))

    found = audit(Leaves(), m, "2024-03-24", "2024-03-31")
    assert found.empty == honest and set(found.instrument) <= {"X:C0"}
