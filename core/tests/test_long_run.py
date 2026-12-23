"""What a run on bars meets only after hours or months: coins that end or fall silent, late payments, lost time."""

import asyncio
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest
import qx
from qx.data import Tail, instruments, settings
from qx.live import loop
from qx.live.gate import GONE, Gate
from qx.live.paper import Paper
from qx.live.session import Session
from qx.live.store import Store
from qx.live.venue import Command
from qx.orders import LIMIT, MARKET, REFUSALS, SETTLED
from qx.schedule import Every
from test_data import BOTH, fake, listing  # noqa: F401, a fixture
from test_paper import MINUTE, NOW, PX, Anything, Flips, trade_all_day, walk  # noqa: F401, a fixture

A, B = BOTH
HOUR = 60 * MINUTE
SECOND = 10**9


def bar(price: float) -> dict[str, float]:
    return dict.fromkeys(PX, price)


def ends_at(monkeypatch, delisted: str) -> int:
    """The listing of A ends then."""
    known = [
        listing("BINANCE.UM", "AUSDT", "A", "A", delisted=delisted),
        listing("BINANCE.UM", "1000BUSDT", "1000B", "B"),
    ]
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    return int(datetime.fromisoformat(delisted).timestamp()) * SECOND


@pytest.mark.parametrize("delisted", ["2024-02-01T10:00:00Z", "2024-02-01T10:02:20Z"])
def test_what_is_delisted_is_paid_out_as_in_a_simulation(walk, tmp_path, monkeypatch, delisted):  # noqa: F811
    end = ends_at(monkeypatch, delisted)
    day = qx.load(Flips().data(), BOTH, NOW, "2024-02-02")
    result = qx.simulate(Flips(), day, NOW, "2024-02-02", capital=100_000.0, compile=False)
    f = result.fills
    truth = list(zip(f.time.astype("M8[ns]").astype("i8"), f.instrument, f.qty, f.price, strict=True))
    assert [t[:2] for t in truth if t[1] == A][-1] == (end, A), "the simulation has it settled"
    cuts = [NOW.value + 5 * MINUTE * k for k in (120, 121, 200)]
    for name, times in (("whole", []), ("cut", cuts)):
        tail = Tail(Flips().data(), BOTH, "1D", NOW)
        fills, venue, store = trade_all_day(Flips(), day, tail, tmp_path / name, times)
        assert [x[:2] for x in fills] == [x[:2] for x in truth]
        for mine, his in zip(fills, truth, strict=True):
            assert mine[2:] == pytest.approx(his[2:])
        assert venue.contracts[A].qty == 0 and venue.account().equity["main"] == pytest.approx(result.equity.iloc[-1])
        refused = [r for r in store.journal("refused") if r["instrument"] == A and r["time"] > end]
        assert {r["why"] for r in refused} <= {REFUSALS[9]}


def test_a_delisting_that_is_learned_late_still_ends_the_position(fake):  # noqa: F811
    tail, t = Tail(Flips().data(), BOTH, "1D", NOW), NOW.value
    venue = Paper(tail, 1000.0)
    venue.send([Command(1, MARKET, A, 20.0, 0.0, 0), Command(2, LIMIT, A, 1.0, 5.0, 0)])
    for k in range(1, 11):
        for name in BOTH:
            tail.add("px", name, t + k * MINUTE, bar(10.0 if k == 1 else 11.0))
    venue.advance(t + 10 * MINUTE)
    for name in BOTH:
        tail.quiet("px", name, t + 10 * MINUTE, t + 40 * HOUR)
    venue.advance(t + 40 * HOUR)
    assert venue.contracts[A].qty == 20.0
    tail.gate.ends = {A: t + 10 * MINUTE, B: np.iinfo(np.int64).max}
    (paid_out,) = venue.advance(t + 41 * HOUR)
    assert (paid_out.instrument, paid_out.qty, paid_out.price, paid_out.order) == (A, -20.0, 11.0, SETTLED)
    assert venue.account().equity["main"] == pytest.approx(1000 + 20.0 - 200 * 0.0005)
    assert not venue.waits and not venue.advance(t + 42 * HOUR)
    venue.send([Command(3, MARKET, A, 1.0, 0.0, 0)])
    tail.quiet("px", A, t + 40 * HOUR, t + 43 * HOUR)
    venue.advance(t + 43 * HOUR)
    assert [r[1:] for r in venue.refused()] == [(A, 1.0, "expired")]


def test_a_run_looks_at_the_listings_while_it_goes_on(fake, monkeypatch):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    assert tail.gate.ends[A] > NOW.value + 1000 * 24 * HOUR
    monkeypatch.setattr(loop, "LISTINGS", 0.01)
    monkeypatch.setattr(loop, "_now", lambda: NOW.value)
    (settings.cache_dir() / "instruments-2" / "read").unlink()  # it has grown old
    answers = [OSError("no answer")]
    known = ends_at(monkeypatch, "2024-02-05T00:00:00Z")
    listings = instruments._snapshot

    def snapshot():
        if answers:
            raise answers.pop()
        return listings()

    monkeypatch.setattr(instruments, "_snapshot", snapshot)

    async def look():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(loop.follow_listings(tail), 0.5)

    asyncio.run(look())
    assert not answers and tail.gate.ends[A] == known
    assert not {name for _, name in tail.gate.open(known + 1)} & {A}, "nobody waits for it after its end"


class Fifth(qx.Strategy):
    """A fifth of the money in each coin."""

    def data(self):
        return Flips().data()

    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            orders.target(i, 0.2 * book.total() / book.mark[i])


def test_a_coin_that_nobody_trades_for_days_keeps_its_last_price(fake, tmp_path):  # noqa: F811
    tail, t = Tail(Fifth().data(), BOTH, "1D", NOW), NOW.value
    venue, store = Paper(tail, 1000.0), Store(tmp_path / "s.db")
    session = Session(Fifth(), tail.window, venue, store)
    session.start()
    for h in range(1, 60):
        ends = t + (h - 1) * HOUR + MINUTE * np.arange(1, 61)
        for name in BOTH if h <= 3 else [B]:
            tail.add("px", name, ends, {c: np.full(60, 10.0) for c in PX})
        tail.quiet("px", A, t + (h - 1) * HOUR, t + h * HOUR)
        loop.step(session, venue, t + h * HOUR)
        standing = venue.standing(t + h * HOUR)
        assert np.isfinite([standing["equity"], standing["gross"], standing["net"]]).all(), h
    assert np.isnan(tail.window(t + 59 * HOUR).px.close.values[:, 0]).all()
    assert standing["positions"][A]["price"] == 10.0 and standing["positions"][A]["qty"] == pytest.approx(20, rel=0.01)
    assert np.isfinite([order["qty"] for order in store.journal("order")]).all()
    assert {r["why"] for r in store.journal("refused")} == {"below lot"}


@pytest.mark.parametrize("late", [1, 4, 8, 20])
def test_a_payment_is_charged_however_late_it_is_told(fake, late):  # noqa: F811
    tail, t = Tail(Flips().data(), BOTH, "1D", NOW), NOW.value
    venue = Paper(tail, 1e6)
    venue.send([Command(1, MARKET, A, 10.0, 0.0, 0)])
    for h in range(1, 73):
        ends = t + (h - 1) * HOUR + MINUTE * np.arange(1, 61)
        for name in BOTH:
            tail.add("px", name, ends, {c: np.full(60, 100.0 + h) for c in PX})
        venue.advance(t + h * HOUR)
        if h > late and (h - late) % 8 == 0:
            tail.pay(A, t + (h - late) * HOUR, 0.001)
        venue.advance(t + h * HOUR)
    paid = [h for h in range(8, 73 - late, 8)]
    assert venue.funding[A] == pytest.approx(-sum(10 * (100 + h) * 0.001 for h in paid))


def test_decisions_that_were_due_while_everything_stood_still_are_left_out(fake, tmp_path, monkeypatch):  # noqa: F811
    tail, t, now = Tail(Flips().data(), BOTH, "1D", NOW), NOW.value, [NOW.value + MINUTE]
    monkeypatch.setattr(loop, "_now", lambda: now[0])
    venue, store = Paper(tail, 1e6), Store(tmp_path / "s.db")
    session = Session(Flips(), tail.window, venue, store)
    session.start()

    class StandsStill:
        """Five minutes, then three hours at once, as after the machine was suspended."""

        async def run(self, news):
            for first, last in ((1, 6), (6, 186)):
                now[0] = t + (last - 1) * MINUTE + 30 * SECOND * (last == 186)
                ends = t + MINUTE * np.arange(first, last)
                for name in BOTH:
                    tail.add("px", name, ends, {c: np.full(len(ends), 10.0 + (c == "close")) for c in PX})
                news()
                await asyncio.sleep(0.05)
            now[0] = t + 190 * MINUTE
            for name in BOTH:
                tail.add("px", name, t + MINUTE * np.arange(186, 191), {c: np.full(5, 10.0) for c in PX})
            news()
            await asyncio.sleep(60)

    feed: Any = StandsStill()

    async def play():
        run = loop.Deciding(session, tail, feed, venue, Every("5min"))
        trading = asyncio.create_task(run.trade(t + 10**15))
        await asyncio.sleep(0.5)
        trading.cancel()
        await asyncio.wait([trading])

    asyncio.run(play())
    assert [d["time"] for d in store.journal("decision")] == [t + 5 * MINUTE, t + 190 * MINUTE]
    (told,) = store.journal("message")
    since, until = (pd.Timestamp(t + k * MINUTE) for k in (10, 190))
    assert told["text"] == f"no decisions from {since} until {until}: it was too late for them"


def test_what_stays_late_is_not_waited_for_each_time():
    gate, wait = Gate(frozenset({("px", A), ("px", B)})), 20 * SECOND
    late_since = 0
    for t in range(HOUR, 6 * HOUR, HOUR):
        gate.closed("px", A, t)
        at_once = gate.ready(t, t + SECOND)
        assert gate.open(t) == {("px", B)} and gate.ready(t, t + wait), "it is late all the same"
        late_since = late_since or t
        assert at_once == (t - late_since > GONE)
    gate.closed("px", B, t)
    gate.closed("px", A, t + HOUR)
    assert not gate.ready(t + HOUR, t + HOUR + SECOND), "it is back"
