"""What exchanges list and take off while a run goes on: it has the new ones between two decisions, without a stop."""

import asyncio
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import qx
from qx.data import Tail, instruments, settings
from qx.live import joining, loop
from qx.live.paper import Paper
from qx.live.session import Session
from qx.live.store import Store
from qx.live.venue import Command
from qx.orders import LIMIT, MARKET
from qx.schedule import Every
from test_data import BOTH, fake, listing  # noqa: F401, a fixture
from test_paper import MINUTE, NOW, PX, Anything, Comes, Flips

A, B = BOTH
LISTED = pd.Timestamp("2024-02-01 06:00")
NOTHING: Any = None


def knows(monkeypatch, *symbols: str, **ends: str) -> None:
    """The exchange has these, B since `LISTED`. The copy on disk has grown old."""
    since = {"AUSDT": "2020-01-01T00:00:00Z", "1000BUSDT": f"{LISTED.isoformat()}Z"}
    known = [listing("BINANCE.UM", s, s[:-4], s[:-4], listed=since[s], delisted=ends.get(s)) for s in symbols]
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    (settings.cache_dir() / "instruments-2" / "read").unlink(missing_ok=True)


@pytest.fixture
def walk(fake):  # noqa: F811
    """Random walks around 100; that of B begins when it is listed."""
    time = pd.date_range("2024-01-30", "2024-02-02", freq="1min", inclusive="left")
    steps = np.random.default_rng(5).normal(scale=0.001, size=(2, len(time)))
    frames = []
    for symbol, close in zip(("AUSDT", "1000BUSDT"), 100 * np.exp(steps.cumsum(axis=1)), strict=True):
        first = np.append(100.0, close[:-1])
        ends = {"high": np.maximum(first, close) * 1.0005, "low": np.minimum(first, close) * 0.9995}
        frames.append(pd.DataFrame({"timestamp": time, "symbol": symbol, "open": first, **ends, "close": close}))
    bars = pd.concat(frames).assign(volume=1.0)
    fake.write("binance_perp.candles_1m", bars[(bars.symbol == "AUSDT") | (bars.timestamp >= LISTED)], monthly=False)


def at_work(tail: Tail, store: Store, strategy: qx.strategy.AnyStrategy, capital=100_000.0, growing=None):
    venue = Paper(tail, capital)
    session = Session(strategy, tail.window, venue, store)
    session.start()
    return loop.Deciding(session, tail, NOTHING, venue, Every("5min"), growing)


@pytest.fixture
def then(monkeypatch):
    monkeypatch.setattr(loop, "_now", lambda: NOW.value)


@pytest.mark.parametrize("strategy", [Flips(), Anything(), Comes("wait")])
def test_a_new_listing_is_traded_as_in_a_simulation(walk, then, tmp_path, monkeypatch, strategy):
    knows(monkeypatch, "AUSDT", "1000BUSDT")
    day = replace(qx.load(strategy.data(), "BINANCE.UM", NOW, "2024-02-02"), cashflows=qx.Cashflows())
    order = [day.names.index(name) for name in BOTH]
    truth = qx.simulate(strategy, day, NOW, "2024-02-02", capital=100_000.0, compile=False)

    knows(monkeypatch, "AUSDT")
    run = at_work(Tail(strategy.data(), "BINANCE.UM", "1D", NOW), Store(tmp_path / "s.db"), strategy)
    assert run.names == (A,)
    tails = [run.tail]
    for t in range(NOW.value + 5 * MINUTE, pd.Timestamp("2024-02-02").value + 1, 5 * MINUTE):
        if t == LISTED.value + 5 * MINUTE:
            knows(monkeypatch, "AUSDT", "1000BUSDT")
            # the orders that wait have met the bars up to here
            now = LISTED + pd.Timedelta("1min")
            tail = Tail(strategy.data(), "BINANCE.UM", "1D", now, first=NOW.value)
            run.join(tail, NOTHING)
            tails.append(tail)
        for k in np.flatnonzero((day.px.end > t - 5 * MINUTE) & (day.px.end <= t)):
            for name in run.names:
                i = order[BOTH.index(name)]
                run.tail.add("px", name, day.px.end[k], {c: day.px.columns[c].values[k, i] for c in PX})
        loop.step(run.session, run.venue, t)
    assert run.names == day.names

    fills = [(f["time"], f["instrument"], f["qty"], f["price"]) for f in run.session.store.journal("fill")]
    fills += [(f.time, f.instrument, f.qty, f.price) for f in run.venue.advance(t)]
    f = truth.fills
    theirs = list(zip(f.time.astype("M8[ns]").astype("i8"), f.instrument, f.qty, f.price, strict=True))
    assert len({name for _, name, *_ in fills}) == 2 and len(fills) == len(theirs) > 50
    for mine, his in zip(sorted(fills), sorted(theirs), strict=True):
        assert mine[:2] == his[:2] and mine[2:] == pytest.approx(his[2:])
    assert run.venue.account().equity["main"] == pytest.approx(truth.equity.iloc[-1])
    (told,) = run.session.store.journal("universe")
    assert told["came"] == [B] and told["instruments"] == {B: {"base": "1000B", "quote": "USDT"}}


class Beside:
    """A feed that says after a while that nothing was traded."""

    def __init__(self, tail: Tail, dies: Exception | None = None, silent: bool = False):
        self.tail, self.dies, self.silent, self.ended = tail, dies, silent, False

    async def run(self, news):
        try:
            await asyncio.sleep(0.02)
            if self.dies:
                raise self.dies
            for name in () if self.silent else self.tail.names:
                self.tail.quiet("px", name, NOW.value - 86400 * 10**9, NOW.value + 600 * MINUTE)
            news()
            await asyncio.sleep(100)
        finally:
            self.ended = True


def grows(run: loop.Deciding, seconds: float) -> None:
    async def look():
        run._listening = asyncio.create_task(run.feed.run(lambda: None))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(run.follow_listings(), seconds)
        run._listening.cancel()

    asyncio.run(look())


@pytest.fixture
def soon(walk, monkeypatch, tmp_path):
    """A run on A whose exchange has listed B by now. Called with the feeds of its attempts, the last for all others."""
    monkeypatch.setattr(loop, "LISTINGS", 0.05)
    monkeypatch.setattr(joining, "PAUSE", 0.01)
    monkeypatch.setattr(joining, "PATIENCE", 0.2)
    monkeypatch.setattr(joining, "FRESH", "0s")
    later = pd.Timestamp("2024-02-01 07:00")
    monkeypatch.setattr(loop, "_now", lambda: later.value + 3 * MINUTE)
    knows(monkeypatch, "AUSDT")
    old, feeds, met = Tail(Flips().data(), "BINANCE.UM", "1D", later), [], []

    def begin(*kinds: dict[str, Any]) -> tuple[loop.Deciding, list[Beside], list[int]]:
        left = list(kinds)

        def listen(known: int):
            tail = Tail(Flips().data(), "BINANCE.UM", "1D", later, first=known)
            feeds.append(Beside(tail, **(left.pop(0) if len(left) > 1 else left[0])))
            met.append(known)
            return tail, feeds[-1]

        run = at_work(old, Store(tmp_path / "s.db"), Flips(), growing=loop.Growing(["BINANCE.UM"], listen))
        run.feed = Beside(old)
        knows(monkeypatch, "AUSDT", "1000BUSDT")
        return run, feeds, met

    return begin


def test_a_run_takes_in_what_is_listed_while_it_goes_on(soon):
    run, feeds, met = soon({})
    first = run.feed
    grows(run, 0.6)
    assert set(run.names) == {A, B} == set(run.venue.contracts) and run.tail is feeds[0].tail is not None
    assert len(feeds) == 1 and met == [run.venue.now], "it looks again and finds nothing new"
    assert first.ended and run.session.window == run.tail.window and run.session.venue is run.venue


def test_an_attempt_that_fails_changes_nothing(soon):
    run, feeds, _ = soon({"dies": OSError("no network")})
    tail, venue = run.tail, run.venue
    grows(run, 0.6)
    assert len(feeds) > 1 and all(feed.ended for feed in feeds)
    assert run.tail is tail and run.venue is venue and run.names == (A,)


def test_an_attempt_that_failed_is_told_and_made_again(soon):
    run, feeds, _ = soon({"dies": OSError("no network")}, {"silent": True}, {})
    grows(run, 1.5)
    assert set(run.names) == {A, B} and len(feeds) == 3 and feeds[1].ended and not run.tail.gate.open(NOW.value)
    told = [m["text"] for m in run.session.store.journal("message") if m.get("trouble") == "listings"]
    assert len(told) == 2 and "no network" in told[0] and "Timeout" in told[1]


def test_what_has_left_an_exchange_keeps_what_it_made(walk, then, tmp_path, monkeypatch):
    knows(monkeypatch, "AUSDT", "1000BUSDT")
    late = LISTED + pd.Timedelta("1h")
    run = at_work(Tail(Flips().data(), "BINANCE.UM", "1D", late), Store(tmp_path / "s.db"), Flips(), 1000.0)
    t, bar = late.value, dict.fromkeys(PX, 10.0)
    run.venue.send([Command(1, MARKET, B, 20.0, 0.0, 0)])
    for name in run.names:
        run.tail.add("px", name, t + MINUTE, bar)
        run.tail.add("px", name, t + 2 * MINUTE, {**bar, "close": 12.0})
    run.venue.advance(t + 2 * MINUTE)
    knows(monkeypatch, "AUSDT")
    alone = lambda: Tail(Flips().data(), "BINANCE.UM", "1D", late, first=t - MINUTE)
    with pytest.raises(ValueError, match="the run also has BINANCE.UM:1000BUSDT"):
        run.join(alone(), NOTHING)  # it is held
    run.venue.send([Command(2, MARKET, B, -20.0, 0.0, 0)])
    run.tail.add("px", B, t + 3 * MINUTE, dict.fromkeys(PX, 12.0))
    run.tail.add("px", A, t + 3 * MINUTE, bar)
    run.venue.advance(t + 3 * MINUTE)
    before = run.venue.standing(t + 3 * MINUTE)
    assert before["equity"] == pytest.approx(1000 + 40 - (200 + 240) * 0.0005)
    run.venue.send([Command(3, LIMIT, A, 1.0, 5.0, 0)])
    run.join(alone(), NOTHING)
    assert run.names == (A,) and run.session.store.journal("universe")[-1]["left"] == [B]
    for _ in range(2):  # and once more, as after a restart
        after = run.venue.standing(t + 3 * MINUTE)
        assert after["equity"] == before["equity"] == run.venue.account().equity["main"]
        assert after["accounts"]["main"]["fees"] == before["accounts"]["main"]["fees"]
        assert run.venue.account().orders == {A: 1}
        run.join(alone(), NOTHING)
