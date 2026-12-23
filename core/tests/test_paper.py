"""Live on paper: the same decisions and fills as a simulation of the same bars."""

import asyncio
import gc
import sys
from collections import Counter
from dataclasses import dataclass, replace
from threading import Thread
from time import time_ns
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import qx
from given import given
from qx import Stream
from qx.data import Frames, Tail
from qx.live import binance, loop
from qx.live.begun import about
from qx.live.beside import Beside
from qx.live.binance_data import Binance
from qx.live.contract import Contract
from qx.live.paper import LATEST, Paper
from qx.live.session import Session
from qx.live.store import Store
from qx.live.venue import Command
from qx.orders import CANCEL, LIMIT, MARKET, TRANSFER
from qx.schedule import Every
from test_data import BOTH, fake  # noqa: F401, a fixture

NOBODY: Any = None
MINUTE = 60 * 10**9
NOW = pd.Timestamp("2024-02-01")
PX = ("open", "high", "low", "close", "volume")


class Flips(qx.Strategy):
    """Long what rose in the last bar, short what fell."""

    def data(self):
        return {"px": Stream("ohlc", "1min", PX)}

    def schedule(self):
        return Every("5min")

    def signals(self, d):
        return given(up=np.sign(d.px.close - d.px.open))

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            if x.up[i] * book.qty[i] <= 0 and book.mark[i] > 0:
                orders.target(i, x.up[i] * 3000 / book.mark[i])


@pytest.fixture
def walk(fake):  # noqa: F811
    """Bars of two random walks around 100."""
    time = pd.date_range("2024-01-10", "2024-02-03", freq="1min", inclusive="left")
    steps = np.random.default_rng(3).normal(scale=0.001, size=(2, len(time)))
    frames = []
    for symbol, close in zip(("AUSDT", "1000BUSDT"), 100 * np.exp(steps.cumsum(axis=1)), strict=True):
        first = np.append(100.0, close[:-1])
        ends = {"high": np.maximum(first, close) * 1.0005, "low": np.minimum(first, close) * 0.9995}
        frames.append(pd.DataFrame({"timestamp": time, "symbol": symbol, "open": first, **ends, "close": close}))
    bars = pd.concat(frames)
    bars = bars[np.random.default_rng(4).random(len(bars)) > 0.05]  # minutes without a trade
    fake.write("binance_perp.candles_1m", bars.assign(volume=1.0), monthly=False)


class Anything(qx.StatefulStrategy):
    """Orders of every kind, drawn from the last price: the same prices, the same orders."""

    def data(self):
        return {"px": Stream("ohlc", "1min", PX)}

    def schedule(self):
        return Every("5min")

    def state(self, d):
        return given(last=np.full(len(d.names), 0.0))

    def decide(self, x, book, orders, state):
        for i in range(len(book.qty)):
            if not book.mark[i] > 0:
                continue
            draw = np.random.default_rng(int(book.mark[i] * 1e9))
            side, away = draw.choice([-1, 1]), draw.normal(scale=0.003)
            qty, price = side * draw.uniform(0.5, 30), book.mark[i] * (1 + away)
            match draw.integers(12):
                case 0:
                    orders.market(i, qty)
                case 1 | 2:
                    orders.target(i, qty)
                case 3 | 4 | 5:
                    flags = dict(zip(("reduce", "post", "now"), draw.random(3) < 0.3, strict=True))
                    state.last[i] = orders.limit(i, qty, price, 7, **flags)
                case 6 | 7:
                    orders.quote(i, price * 0.999, 5.0, price * 1.001 if side > 0 else np.nan, 5.0)
                case 8:
                    orders.stop(i, -book.qty[i] or qty, price)
                case 9:
                    orders.cancel(i, int(state.last[i]))
                case 10:
                    orders.cancel_tag(i, 7)
                case 11 if side > 0:
                    orders.cancel_all(i)


@dataclass(frozen=True)
class Comes(Anything):
    """The same orders, while the instruments come and go."""

    how: str

    def members(self, d):
        return d.px.close > d.px.open

    def leaves(self):
        return self.how


COMES = [Comes("close"), Comes("wait"), Comes("change")]


class Dies(Store):
    """
    The process ends at the last write of a step, once at each of these times: in the first step of a decision, which
    writes it down, or in the second, which sends its orders.
    """

    def __init__(self, path, cuts):
        super().__init__(path)
        self.cuts, self.steps = cuts, Counter()

    def save_state(self, strategy, time, state):
        super().save_state(strategy, time, state)
        if strategy == loop.PAPER:
            self.steps[time] += 1
            if self.steps[time] == self.cuts.get(time):
                del self.cuts[time]
                raise KeyboardInterrupt


def trade_all_day(strategy, day, tail, path, cuts=(), hears=False, moves=lambda path: path, step=5 * MINUTE):
    """
    The bars and payments of `day` come in one by one. Fills, the venue and the journal. `hears`: fills are journalled
    after every bar, as in the loop. `moves`: where the journal is after the run died. `step`: how much comes at a time.
    """
    cuts, flows, paid = {t: 1 + k % 2 for k, t in enumerate(cuts)}, day.cashflows, []

    def begin(tail, path, kept=None):
        venue = Paper(tail, 100_000.0, kept)
        session = Session(strategy, tail.window, venue, Dies(path, cuts))
        session.start(about(strategy, tail.instruments))
        return tail, venue, session

    tail, venue, session = begin(tail, path)
    for t in range(NOW.value + step, pd.Timestamp("2024-02-02").value + 1, step):
        for k in np.flatnonzero((day.px.end > t - step) & (day.px.end <= t)):
            for i, name in enumerate(BOTH):
                for stream in tail.pushed:
                    tail.add(stream, name, day.px.end[k], {c: day.px.columns[c].values[k, i] for c in PX})
            if hears:
                loop.hear(session, tail, venue, t)
        while venue.now < t:
            try:
                loop.step(session, venue, t)
            except KeyboardInterrupt:
                path = moves(path)
                kept = Store(path).load_state(loop.PAPER)
                assert kept is not None
                known = min(c["clock"] for c in kept["contracts"].values())
                tail, venue, session = begin(Tail(strategy.data(), BOTH, "1D", t, first=known - LATEST), path, kept)
                for payment in paid:
                    tail.pay(*payment)
                for stream in tail.pushed:
                    for name in BOTH:  # as a feed that catches up
                        tail.quiet(stream, name, tail.since(stream, name).value, int(day.px.end[day.px.end <= t][-1]))
        for j in np.flatnonzero(flows.time == t):  # known after the decision
            paid.append((BOTH[flows.instrument[j]], t, flows.rate[j]))
            tail.pay(*paid[-1])
    assert not cuts
    fills = [(f["time"], f["instrument"], f["qty"], f["price"]) for f in session.store.journal("fill")]
    fills += [(f.time, f.instrument, f.qty, f.price) for f in venue.advance(t)]
    return fills, venue, session.store


@pytest.mark.parametrize("strategy", [Flips(), Anything(), *COMES])
def test_paper_does_what_the_simulation_does(walk, tmp_path, strategy):
    day = qx.load(Flips().data(), BOTH, NOW, "2024-02-02")
    hours = np.repeat(NOW.value + 60 * MINUTE * np.arange(1, 24), 2)
    rates = np.random.default_rng(1).normal(scale=0.001, size=len(hours))
    day = replace(day, cashflows=qx.Cashflows(hours, np.tile([0, 1], 23), rates))
    fills, venue, store = trade_all_day(strategy, day, Tail(Flips().data(), BOTH, "1D", NOW), tmp_path / "s.db")
    r = qx.simulate(strategy, day, NOW, "2024-02-02", capital=100_000.0, compile=False)
    f = r.fills
    truth = list(zip(f.time.astype("M8[ns]").astype("i8"), f.instrument, f.qty, f.price, strict=True))
    assert len(fills) > 100
    for mine, his in zip(fills, truth, strict=False):
        assert mine[:2] == his[:2]
        assert mine[2:] == pytest.approx(his[2:])
    assert len(truth) == len(fills)
    refused = [(r["time"], r["instrument"], r["why"]) for r in store.journal("refused")]
    assert (sum(why == "not in the universe" for _, _, why in refused) > 20) == isinstance(strategy, Comes)
    theirs = r.refused
    his_refused = zip(theirs.time.astype("M8[ns]").astype("i8"), theirs.instrument, theirs.why, strict=True)
    assert sorted(refused) == sorted(his_refused)
    assert sum(venue.funding.values()) == pytest.approx(r.metrics.funding) and any(venue.funding.values())
    assert venue.account().equity["main"] == pytest.approx(r.equity.iloc[-1])


class Blind(qx.Strategy):
    """Orders of every kind in the middle of hourly bars, whatever the prices do."""

    def data(self):
        return {"px": Stream("ohlc", "1h", PX)}

    def schedule(self):
        return Every("5min")

    def decide(self, x, book, orders):
        draw = np.random.default_rng(int(book.now() // MINUTE))
        i, side, price = draw.integers(2), draw.choice([-1, 1]), draw.normal(118, 2)
        match draw.integers(6):
            case 0:
                orders.market(i, side * 5.0)
            case 1:
                orders.target(i, side * 8.0)
            case 2 | 3:
                orders.limit(i, side * 5.0, price, 7, now=draw.random() < 0.2)
            case 4:
                orders.stop(i, side * 5.0, price)
            case 5:
                orders.cancel_all(i)


def reads(books):
    """Orders of every kind; the book of every decision goes into `books`, by its time."""

    class Reads(Anything):
        def decide(self, x, book, orders, state):
            books[int(book.clock[0])] = {k: v.copy() for k, v in book._asdict().items() if k != "engine"}
            Anything.decide(self, x, book, orders, state)

    return Reads()


def test_a_decision_reads_the_same_book_on_paper_and_in_a_simulation(walk, tmp_path):
    day = qx.load(Flips().data(), BOTH, NOW, "2024-02-02")
    hours = np.repeat(NOW.value + 60 * MINUTE * np.arange(1, 24), 2)
    day = replace(day, cashflows=qx.Cashflows(hours, np.tile([0, 1], 23), np.full(len(hours), 0.001)))
    live, simulated = {}, {}
    trade_all_day(reads(live), day, Tail(Flips().data(), BOTH, "1D", NOW), tmp_path / "s.db")
    qx.simulate(reads(simulated), day, NOW, "2024-02-02", capital=100_000.0, compile=False)
    assert len(live) > 280 and all(any(book[c].any() for book in live.values()) for c in ("fees", "funding"))
    for time, book in live.items():
        # live, a payment is known only after the decision of its time
        later = ("funding", "equity", "worth") if time in hours else ()
        for column in book.keys() - later:
            np.testing.assert_allclose(book[column], simulated[time][column], err_msg=f"{column} at {time}")


def test_paper_fills_on_bars_of_their_own(walk, tmp_path):
    day = qx.load(Flips().data(), BOTH, NOW, "2024-02-02")
    runs = [
        trade_all_day(Flips(), day, Tail(Flips().data(), BOTH, "1D", NOW, fills), tmp_path / f"{fills}.db")[0]
        for fills in (None, "1min")
    ]
    assert len(runs[0]) > 100
    assert runs[0] == runs[1]


def test_an_order_sent_inside_a_bar_meets_only_what_is_left_of_it(walk, tmp_path):
    day = qx.load(Blind().data(), BOTH, NOW, "2024-02-02")
    fills, *_ = trade_all_day(Blind(), day, Tail(Blind().data(), BOTH, "1D", NOW), tmp_path / "s.db")
    f = qx.simulate(Blind(), day, NOW, "2024-02-02", compile=False).fills
    truth = list(zip(f.time.astype("M8[ns]").astype("i8"), f.instrument, f.qty, f.price, strict=True))
    assert len(truth) > 50 and any(time % (60 * MINUTE) for time, *_ in truth)
    by_name = lambda rows: sorted(rows, key=lambda r: (r[1], r[0]))
    for mine, his in zip(by_name(fills), by_name(truth), strict=True):
        assert mine[:2] == his[:2]
        assert mine[2:] == pytest.approx(his[2:])


@pytest.mark.parametrize("strategy", [Flips(), Anything(), Blind(), *COMES])
@pytest.mark.parametrize("seed", range(3))
def test_a_run_that_died_at_any_moment_ends_like_one_that_did_not(walk, tmp_path, strategy, seed):
    day = qx.load(strategy.data(), BOTH, NOW, "2024-02-02")
    draw = np.random.default_rng(seed)
    hours = np.repeat(NOW.value + 60 * MINUTE * np.arange(1, 24), 2)
    rates = draw.normal(scale=0.001, size=len(hours))
    day = replace(day, cashflows=qx.Cashflows(hours, np.tile([0, 1], 23), rates))
    cuts = (NOW.value + 5 * MINUTE * draw.choice(np.arange(2, 289), 12, replace=False)).tolist()
    ends, funding = [], []
    for name, times in (("whole", ()), ("cut", cuts)):
        tail = Tail(strategy.data(), BOTH, "1D", NOW)
        fills, venue, store = trade_all_day(strategy, day, tail, tmp_path / name, times, name == "cut")
        sent = store.journal("order")
        # every start has ids of its own, and a cancel names one
        place = {order.pop("id"): k for k, order in enumerate(sent)}
        assert len(place) == len(sent)
        for order in sent:
            order["tag"] = place.get(order["tag"], order["tag"])
        ends.append(
            (fills, sent, store.journal("decision"), store.journal("refused"), replace(venue.account(), funding={}))
        )
        funding.append(venue.funding)
    assert len(ends[0][0]) > 50 and any(funding[0].values())
    assert ends[0] == ends[1]
    # what was held is reckoned back from now, over more or fewer fills
    assert funding[0] == pytest.approx(funding[1], rel=1e-12)


def test_a_fill_is_in_the_journal_once_its_bar_is_known(fake, tmp_path):  # noqa: F811
    tail, start = Tail(Flips().data(), BOTH, "1D", NOW), NOW.value
    venue, store = Paper(tail, 1000.0), Store(tmp_path / "s.db")
    session, due = Session(Flips(), tail.window, venue, store), start + 5 * MINUTE
    venue.send([Command(1, MARKET, BOTH[0], 20.0, 0.0, 0)])
    bar = dict.fromkeys(PX, 10.0)
    tail.add("px", BOTH[0], start + MINUTE, bar)
    loop.hear(session, tail, venue, due)
    assert store.journal("fill") == []  # the bar of the other one could still come
    tail.add("px", BOTH[1], start + MINUTE, bar)
    loop.hear(session, tail, venue, due)
    assert [(f["time"], f["qty"]) for f in store.journal("fill")] == [(start, 20.0)]
    kept: Any = store.load_state(loop.PAPER)
    assert kept["time"] == venue.now == start + MINUTE


def test_a_paper_run_goes_on_with_its_money_and_names(fake, tmp_path):  # noqa: F811
    venue, store = Paper(Tail(Flips().data(), BOTH, "1D", NOW), 1000.0), Store(tmp_path / "s.db")
    venue.send([Command(1, LIMIT, BOTH[1], 1.0, 9.5, 0)])
    kept = venue.kept()
    assert loop.left_in(store, loop.PAPER, 1000.0) is None
    store.save_state(loop.PAPER, NOW.value, kept)
    with pytest.raises(ValueError, match="began with 1000.0"):
        loop.left_in(store, loop.PAPER, 2000.0)
    with pytest.raises(ValueError, match="also has " + BOTH[1]):
        Paper(Tail(Flips().data(), BOTH[:1], "1D", NOW), 1000.0, kept)


def test_an_order_that_waits_for_its_bar_is_open(fake):  # noqa: F811
    venue = Paper(Tail(Flips().data(), BOTH, "1D", NOW), 1000.0)
    venue.advance(NOW.value + 30 * 10**9)
    venue.send([Command(1, LIMIT, BOTH[0], 1.0, 9.5, 0)])
    assert venue.account().orders == {BOTH[0]: 1, BOTH[1]: 0}


def test_an_account_that_lost_its_money_opens_nothing_more(fake):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    venue, t = Paper(tail, 50.0), NOW.value
    flat = {**dict.fromkeys(PX, 10.0), "volume": 1.0}
    venue.send([Command(1, MARKET, BOTH[0], 100.0, 0.0, 0)])
    for k, price in enumerate((10.0, 9.0), 1):
        for name in BOTH:
            tail.add("px", name, t + k * MINUTE, {**flat, **dict.fromkeys(PX[:4], price)})
        venue.advance(t + k * MINUTE)
    assert venue.account().equity["main"] < 0
    venue.send([Command(2, MARKET, BOTH[1], 1.0, 0.0, 0), Command(3, MARKET, BOTH[0], -10.0, 0.0, 0)])
    assert [r[1:] for r in venue.refused()] == [(BOTH[1], 1.0, "no equity")]


def test_a_resting_order_stands_on_what_the_account_has_now(fake):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    venue, t = Paper(tail, 50.0), NOW.value
    venue.send([Command(1, MARKET, BOTH[0], 100.0, 0.0, 0), Command(2, MARKET, BOTH[1], 10.0, 0.0, 0)])
    venue.send([Command(3, LIMIT, BOTH[1], 6.0, 1.0, 0)])
    for k, prices in enumerate(((10.0, 10.0), (20.0, 10.0), (20.0, 3.0)), 1):  # one gains 1000, the other loses 70
        for name, price in zip(BOTH, prices, strict=True):
            tail.add("px", name, t + k * MINUTE, {**dict.fromkeys(PX[:4], price), "volume": 1.0})
        venue.advance(t + k * MINUTE)
    assert not venue.refused() and venue.account().orders[BOTH[1]] == 1


def test_a_cancel_of_an_unknown_order_cancels_nothing(fake):  # noqa: F811
    venue = Paper(Tail(Flips().data(), BOTH, "1D", NOW), 1000.0)
    venue.send([Command(41, LIMIT, BOTH[0], 1.0, 9.5, 0)])
    venue.send([Command(42, CANCEL, BOTH[0], 0.0, 0.0, 1)])
    assert venue.account().orders[BOTH[0]] == 1
    venue.send([Command(43, CANCEL, BOTH[0], 0.0, 0.0, 41)])
    assert venue.account().orders[BOTH[0]] == 0


def test_the_feed_fills_the_gap_and_reads_messages(fake, monkeypatch):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    feed = binance.Feed(tail, Flips().data())
    start = NOW.value // 10**6

    async def bars_since(rest, symbol, step, since, until, count):
        opened = np.arange(since // 10**6, until // 10**6, 60_000)
        assert len(opened) == count <= 2
        row = lambda t: [t, 10, 12, 9, 11, 5, t + 59_999, 50, 0 if t == start + 60_000 else 3, 1, 10, 0]
        return np.array([row(t) for t in opened], dtype=float).reshape(-1, 12)

    monkeypatch.setattr(binance, "_bars", bars_since)
    monkeypatch.setattr(binance, "MOST", 2)
    monkeypatch.setattr(binance, "_now", lambda: NOW.value + 6 * MINUTE + 9 * 10**9)  # the sixth is not settled yet
    asyncio.run(feed.catch_up(NOBODY))
    t = NOW.value + 5 * MINUTE
    assert not tail.gate.open(t) and tail.gate.open(t + MINUTE)
    closes = tail.window(t).px.close.values[-5:, 0]
    np.testing.assert_array_equal(closes, [11, np.nan, 11, 11, 11])
    k = {"t": start + 300_000, "T": start + 359_999, "i": "1m", "o": "1", "h": "2", "l": "1", "c": "2", "v": "7"}
    k |= {"q": "9", "n": 4, "V": "1", "Q": "2", "x": False}
    assert not feed.hear({**k, "s": "AUSDT"})
    assert tail.gate.open(t + MINUTE)
    assert feed.hear({**k, "s": "AUSDT", "x": True}) and feed.hear({**k, "s": "1000BUSDT", "x": True, "n": 0})
    assert not tail.gate.open(t + MINUTE)
    assert tail.window(t + MINUTE).px.volume.values[-1].tolist()[0] == 7
    assert np.isnan(tail.window(t + MINUTE).px.volume.values[-1, 1])


@pytest.mark.parametrize("asked", [Stream("ohlc", "2h"), Stream("ohlc", "1h", how="last"), Stream("candles_3m")])
def test_bars_that_the_venue_does_not_send_are_refused(fake, asked):  # noqa: F811
    with pytest.raises(ValueError, match="px: BINANCE.UM sends bars of 1min, 5min"):
        binance.Feed(Tail(Flips().data(), BOTH, "1D", NOW), {"px": asked})


def test_every_new_connection_fills_the_gap_before_it(fake, monkeypatch):  # noqa: F811
    opened, caught_up = [], []

    class Reopened:
        def __init__(self, address, hear, opened, silence, name):
            self.address, self.opened = address, opened

        async def run(self):
            for _ in range(3):
                opened.append(self.address)
                self.opened()
                await asyncio.sleep(0.01)

    async def catch_up(rest):
        caught_up.append(len(opened))

    async def nothing(rest, since):
        return []

    async def listen():
        running = asyncio.create_task(feed.run(lambda: None))
        await asyncio.sleep(0.1)
        running.cancel()

    monkeypatch.setattr(binance, "Socket", Reopened)
    monkeypatch.setattr(binance, "_payments", nothing)
    feed = binance.Feed(Tail(Flips().data(), BOTH, "1D", NOW), Flips().data())
    monkeypatch.setattr(feed, "catch_up", catch_up)
    asyncio.run(listen())
    assert caught_up == [1, 2, 3]
    assert opened[0].endswith("/market/stream?streams=ausdt@kline_1m/1000busdt@kline_1m")


def test_a_feed_that_dies_ends_the_run(fake, tmp_path):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    venue = Paper(tail, 1000.0)
    session = Session(Flips(), tail.window, venue, Store(tmp_path / "s.db"))

    class Dead:
        async def run(self, news):
            raise OSError("no network")

    dead: Any = Dead()
    with pytest.raises(OSError, match="no network"):
        asyncio.run(loop.Deciding(session, tail, dead, venue, Every("1min")).trade(time_ns() + 600 * 10**9))


def test_a_coin_whose_bars_come_late_trades_at_its_own_time(fake):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    venue, t = Paper(tail, 1000.0), NOW.value
    bar = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1.0}
    venue.advance(t)
    venue.send([Command(k + 1, LIMIT, name, 1.0, 9.5, 0) for k, name in enumerate(BOTH)])
    tail.add("px", BOTH[1], t + MINUTE, bar)
    tail.pay(BOTH[0], t + MINUTE, 0.01)
    low = t + MINUTE // 3
    assert [(f.time, f.instrument) for f in venue.advance(t + MINUTE)] == [(low, BOTH[1])]
    assert not any(venue.funding.values()) and venue.account().orders == {BOTH[0]: 1, BOTH[1]: 0}
    tail.add("px", BOTH[0], t + MINUTE, bar)
    tail.add("px", BOTH[0], t + 2 * MINUTE, {**bar, "close": 12.0})
    assert [(f.time, f.instrument) for f in venue.advance(t + 2 * MINUTE)] == [(low, BOTH[0])]
    assert sum(venue.funding.values()) == pytest.approx(-0.1), "of the price of its time"


def test_paper_moves_no_money(fake):  # noqa: F811
    venue = Paper(Tail(Flips().data(), BOTH, "1D", NOW), 1000.0)
    with pytest.raises(NotImplementedError, match="no money between accounts"):
        venue.send([Command(1, TRANSFER, BOTH[0], 1.0, 0.0, 0)])


def test_the_feed_tells_what_was_paid(fake, monkeypatch):  # noqa: F811
    paid = lambda hour, symbol: {"symbol": symbol, "fundingTime": NOW.value // 10**6 + hour * 3_600_000 + 4}
    asked = []

    async def payments(rest, since):
        asked.append(since)
        return [{**paid(h, s), "fundingRate": "0.0001"} for h in (0, 8) for s in ("AUSDT", "OTHERUSDT")]

    monkeypatch.setattr(binance, "_payments", payments)
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    feed = binance.Feed(tail, Flips().data())
    asyncio.run(feed.ask_funding(NOBODY))
    asyncio.run(feed.ask_funding(NOBODY))
    assert tail.payments == {(NOW.value + 8 * 60 * MINUTE, BOTH[0]): 0.0001}, "those before the start are not ours"
    assert asked[0] == NOW.value - 60 * MINUTE < asked[1]


def test_the_connection_is_closed_when_the_run_ends(fake, monkeypatch):  # noqa: F811
    monkeypatch.setattr(loop, "step", lambda *a: [])
    closed = []

    class Slow:
        async def run(self, news):
            try:
                await asyncio.sleep(3600)
            finally:
                await asyncio.sleep(0.01)
                closed.append(True)

    async def trade():
        slow: Any = Slow()
        session: Any = SimpleNamespace(strategy=None, store=None)
        venue: Any = SimpleNamespace(now=time_ns(), waits=False)
        tail = Tail(Flips().data(), BOTH, "1D", NOW, wait="0s")
        await loop.Deciding(session, tail, slow, venue, Every("1s")).trade(time_ns() + 1_100_000_000)
        assert closed

    asyncio.run(trade())


def test_a_contract_may_end_on_another_thread(monkeypatch):
    lost = []
    monkeypatch.setattr(sys, "unraisablehook", lost.append)
    held = [Contract(qx.Instrument("X:A", 0.1, 0.1, taker=0.0005, maker=0.0002), 0, 100.0)]
    ends = Thread(target=held.clear)
    ends.start()
    ends.join()
    gc.collect()
    assert not held and not lost


def test_paper_refuses_what_nothing_would_call(tmp_path):
    class Answers(Flips):
        def on_fill(self, fill, x, book, orders):
            orders.stop(fill.instrument, -fill.qty, fill.price * 0.99)

    with pytest.raises(ValueError, match="nothing calls on_fill"):
        loop.paper(Answers(), BOTH, 1000.0, Beside(tmp_path / "s.db", "x"), "1min")


def test_read_only_is_a_word_of_the_run(fake, tmp_path, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(Beside, "run", lambda self, live, stop: seen.append(live.session.read_only))
    for read_only in (True, False):
        qx.Run(Flips(), BOTH).paper(str(tmp_path / f"{read_only}.db"), "1min", read_only=read_only)
    assert seen == [True, False]
    with pytest.raises(ValueError, match="read_only is for runs on bars"):
        qx.Run(Flips(), BOTH, fills=("quotes", "trades")).paper(str(tmp_path / "s.db"), "1min", read_only=True)


def test_a_table_of_ones_own_is_read_again_for_every_window(fake):  # noqa: F811
    rows = pd.DataFrame({"time": [NOW - pd.Timedelta("1h")], "instrument": BOTH[0], "score": 1.0})

    class Growing(Frames):
        def __init__(self):
            super().__init__({"scores": rows}, stamps="end")

        def say(self, time, score):
            self._tables = Frames({"scores": pd.concat([rows, rows.assign(time=time, score=score)])}, "end")._tables

    mine = Growing()
    tail = Tail(Flips().data() | {"score": "mine:scores.score"}, BOTH, "1D", NOW, sources={"mine": mine})
    later = NOW + pd.Timedelta("5min")
    last = lambda t: tail.window(t.value).score[:][-1, 0]
    assert last(later) == 1.0
    mine.say(later, 2.0)
    assert last(later) == 2.0
    assert last(later - pd.Timedelta("1ns")) == 1.0
    assert not [s for s in tail.gate.series if s[0] == "score"]


def test_a_new_name_that_nobody_trades_is_told_live(fake, caplog):  # noqa: F811
    rows = pd.DataFrame({"time": [NOW - pd.Timedelta("1h")], "instrument": BOTH[0], "score": 1.0})
    mine = Frames({"scores": rows}, stamps="end")
    tail = Tail(Flips().data() | {"score": "mine:scores.score"}, BOTH, "1D", NOW, sources={"mine": mine})
    caplog.clear()
    tail.window(NOW.value)
    assert not caplog.messages
    mine._tables = Frames({"scores": pd.concat([rows, rows.assign(instrument="BINANCE.UM:NEWUSDT")])}, "end")._tables
    tail.window(NOW.value)
    assert "BINANCE.UM:NEWUSDT" in caplog.text


def test_bars_that_only_fill_orders_are_fed_too(fake, tmp_path, monkeypatch):  # noqa: F811
    fed = []
    monkeypatch.setattr(
        Binance, "feed", lambda self, tail, streams: fed.append({n: s.every for n, s in streams.items()})
    )
    monkeypatch.setattr(loop.Deciding, "trade", lambda self, stop: asyncio.sleep(0))
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: NOW.tz_localize("UTC")), raising=False)
    loop.paper(Flips(), BOTH, 1000.0, Beside(tmp_path / "s.db", "x"), "1h", fills="5min")
    assert fed == [{"px": "1min", "prices": "5min"}]


def test_what_the_feed_fills_in_after_the_start_is_a_price_too(fake):  # noqa: F811
    """The lake ended weeks before the start, and the first decision comes before the first whole bar."""
    minute = pd.Timestamp("2024-04-01")
    tail = Tail(Flips().data(), BOTH, "1D", minute + pd.Timedelta("18s"))
    venue = Paper(tail, 100_000.0)
    assert np.isnan(venue.contracts[BOTH[0]].book["mark"][0])

    def push(t, price):
        for name in BOTH:
            tail.quiet("px", name, tail.since("px", name).value, t - MINUTE)
            tail.add("px", name, t, dict.fromkeys(PX, price))

    first = minute.value + MINUTE
    push(minute.value, 100.0)
    push(first, 101.0)
    venue.advance(first)
    venue.send([Command(1, MARKET, BOTH[0], 2.0, 0.0, 0)])
    push(first + MINUTE, 103.0)
    assert [(f.time, f.qty, f.price) for f in venue.advance(first + MINUTE)] == [(first, 2.0, 103.0)]
    assert venue.refused() == []


def test_without_streams_only_funding_is_asked_for(fake, monkeypatch):  # noqa: F811
    async def payments(rest, since):
        return [{"symbol": "AUSDT", "fundingTime": NOW.value // 10**6 + 8 * 3_600_000, "fundingRate": "0.001"}]

    async def listen():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(binance.Feed(tail, tail.pushed).run(lambda: None), 0.1)

    monkeypatch.setattr(binance, "_payments", payments)
    monkeypatch.setattr(binance.Socket, "run", None)
    tail = Tail({}, BOTH, "1D", NOW)
    asyncio.run(listen())
    assert list(tail.payments.values()) == [0.001]


def test_a_payment_is_charged_once_however_far_the_bars_are_behind(fake):  # noqa: F811
    day, t = 24 * 60 * MINUTE, NOW.value
    bar = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1.0}

    def catch_up(tail, start, stop):
        for name in BOTH:
            tail.quiet("px", name, start, stop)

    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    venue = Paper(tail, 1000.0)
    venue.send([Command(1, MARKET, BOTH[0], 10.0, 0.0, 0)])
    tail.add("px", BOTH[0], t + MINUTE, bar)
    tail.pay(BOTH[0], t + 5 * MINUTE, 0.01)
    catch_up(tail, t, t + 10 * MINUTE)
    venue.advance(t + 10 * MINUTE)
    catch_up(tail, t + 10 * MINUTE, t + day + 2 * MINUTE)
    venue.advance(t + day + 8 * MINUTE)
    assert venue.funding[BOTH[0]] == pytest.approx(-1.0)

    kept = venue.kept()
    known = min(c["clock"] for c in kept["contracts"].values())
    again = Tail(Flips().data(), BOTH, "1D", t + day + 9 * MINUTE, first=known - LATEST)
    again.pay(BOTH[0], t + 5 * MINUTE, 0.01)
    catch_up(again, again.since("px", BOTH[0]).value, t + day + 9 * MINUTE)
    venue = Paper(again, 1000.0, kept)
    venue.advance(t + day + 9 * MINUTE)
    assert venue.funding[BOTH[0]] == pytest.approx(-1.0)
