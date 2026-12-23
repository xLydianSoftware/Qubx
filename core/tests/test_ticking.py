"""A second of paper trading on events: feeds made up here, the clock and the journal are real."""

import asyncio
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from qx import Every, Floats, Instrument, Market, Strategy, simulate
from qx.events import QUOTE, Keeper, kept, merge, quotes, trades
from qx.live import ticking
from qx.live.beside import Beside
from qx.live.gate import Gate
from qx.live.running import Running
from qx.live.store import Store
from qx.live.ticking import PAPER, Ticking, paper_on_events

COIN = "X:A"


class Buys(Strategy):
    def schedule(self):
        return Every("200ms")

    def decide(self, x, book, orders):
        orders.target(0, 2.0)


class Quotes:
    """Bid 99, ask 101, every time it is asked."""

    async def run(self):
        await asyncio.sleep(60)

    def take(self):
        now = pd.Timestamp.now("UTC").value
        return quotes([now], [0], [99.0], [5.0], [101.0], [5.0]), now


async def quiet(news):
    await asyncio.sleep(60)


async def broken(news):
    raise OSError("the feed ended")


def trade(path, bars=quiet, series=frozenset(), stop=1.0, kept=None, strategy=Buys(), feed=Quotes, keeper=None):  # noqa: B008
    market = Market((Instrument(COIN, tick=0.1, lot=0.01, taker=0.001, maker=0.0002),), [], {})
    Running(strategy, market, 0, 1000.0)  # it compiles before the clock runs
    now = pd.Timestamp.now("UTC").value
    paid = {(now + 1, COIN): 0.01, (now - 60 * 10**9, COIN): 0.5}  # the second is from before the run
    paid |= {(time, name): 0.5 for time, name in (kept or {"paid": []})["paid"]}  # the venue tells them again
    tail: Any = SimpleNamespace(began=now, gate=Gate(series, "0s"), window=lambda t: market, payments=paid)
    running, store = Running(strategy, market, now, 1000.0), Store(path)
    listens: Any = SimpleNamespace(run=bars)
    events: Any = feed()
    paper = Ticking(strategy, tail, listens, events, running, store, keeper)
    if kept:
        paper.resume(kept)
    asyncio.run(paper.trade(now + int(stop * 10**9)))
    return running, store


def test_decisions_and_fills_are_written_down(tmp_path):
    running, store = trade(tmp_path / "a.db")
    decisions, (fill,) = store.journal("decision"), store.journal("fill")
    assert 2 <= len(decisions) <= 6 and all(0 <= d["at"] - d["time"] < 10**8 for d in decisions)
    assert (fill["instrument"], fill["qty"], fill["price"]) == (COIN, 2.0, 101.0)
    assert decisions[-1]["qty"] == {COIN: 2.0}
    # half the spread and the fee; the funding came before we held anything
    assert decisions[-1]["equity"] == pytest.approx(1000 - 2 * 1.0 - 2 * 101 * 0.001)
    assert running.book["funding"][0] == 0
    nothing: Any = SimpleNamespace(began=0)
    account = Ticking(Buys(), nothing, nothing, nothing, running, store).standing(0)
    assert account["equity"] == pytest.approx(decisions[-1]["equity"]) and account["positions"][COIN]["qty"] == 2.0
    assert fill["held"] == 2.0 and fill["fee"] == pytest.approx(-2 * 101 * 0.001) and not fill["maker"]


def test_a_decision_does_not_wait_for_the_next_piece(tmp_path, monkeypatch):
    monkeypatch.setattr(ticking, "PIECE", 0.5)
    _, store = trade(tmp_path / "a.db")
    decisions = store.journal("decision")
    assert len(decisions) >= 4 and all(0 <= d["at"] - d["time"] < 10**8 for d in decisions)


def test_it_rests_until_the_next_decision_or_piece():
    gate, now = Gate(frozenset({("px", COIN)})), pd.Timestamp.now("UTC").value
    tail: Any = SimpleNamespace(gate=gate)
    gate.closed("px", COIN, now + 10**9)
    assert ticking.rest(tail, now + 10**7) < 0.01 and ticking.rest(tail, now + 10**9) == ticking.PIECE
    assert ticking.rest(tail, now - 1) == 0, "it became due while the last piece was run"
    assert ticking.rest(tail, now + 2 * 10**9) == ticking.rest(tail, None) == ticking.PIECE


def test_a_decision_with_late_data_is_left_out(tmp_path):
    _, store = trade(tmp_path / "a.db", series=frozenset({("px", COIN)}))
    assert store.journal("fill") == [] and store.journal("decision")[0]["late"] == [["px", COIN]]


def test_a_feed_that_ends_ends_the_run(tmp_path):
    with pytest.raises(OSError, match="the feed ended"):
        trade(tmp_path / "a.db", broken)


def test_what_cannot_be_traded_is_said_before_anything_is_loaded(tmp_path):
    ask = lambda path, fills: paper_on_events(Buys(), [COIN], 1.0, Beside(path, "x"), "1h", fills, "0s")
    with pytest.raises(ValueError, match="orderbook_updates_l2"):
        ask(tmp_path / "a.db", ("trades",))
    Store(tmp_path / "b.db").record(1, "start")
    with pytest.raises(ValueError, match="that of another run"):
        ask(tmp_path / "b.db", ("quotes", "trades"))


def test_a_run_that_was_cut_goes_on(tmp_path):
    # long enough for a decision and its fill on a busy machine
    before, store = trade(tmp_path / "a.db", stop=3.0)
    assert store.journal("fill"), "it had no time to trade before it was cut"
    after, _ = trade(tmp_path / "a.db", stop=3.0, kept=store.load_state(PAPER))
    assert len(store.journal("fill")) == 1, "it holds what it wants and is told so"
    assert after.book["qty"].tolist() == [2.0]
    assert after.book["worth"][0] == pytest.approx(before.book["worth"][0] - 2 * 100 * 0.01), "the funding since"
    times = [d["time"] for d in store.journal("decision")]
    assert times == sorted(set(times))


def test_a_payment_is_remembered_as_long_as_a_next_run_hears_of_it(tmp_path):
    now, hour = pd.Timestamp.now("UTC").value, 3600 * 10**9
    market = Market((Instrument(COIN, tick=0.1, lot=0.01, taker=0.001, maker=0.0002),), [], {})
    running, store = Running(Buys(), market, now, 1000.0), Store(tmp_path / "a.db")
    tail: Any = SimpleNamespace(began=now, window=lambda t: market, payments={})
    feed: Any = None
    paper = Ticking(Buys(), tail, feed, feed, running, store)
    paper.now, running._decided = now + 20 * hour, now  # it decides once a day and ends in the evening
    paper._paid = {(now - 16 * hour, COIN), (now - 25 * hour, COIN)}
    paper.save()
    state = store.load_state(PAPER)
    assert state and state["paid"] == [[now - 16 * hour, COIN]]


def test_what_it_shows_is_written_down(tmp_path):
    class Shown(NamedTuple):
        held: Floats
        spread: float

    class Tells(Buys):
        def shows(self, x, book) -> Shown:
            return Shown(book.qty, book.ask[0] - book.bid[0])

    _, store = trade(tmp_path / "a.db", strategy=Tells())
    shown = store.journal("shown")
    assert len(shown) == len(store.journal("decision"))
    assert shown[-1]["each"] == {"held": {COIN: 2.0}} and shown[-1]["one"] == {"spread": 2.0}


class Moves(Quotes):
    """A quote around a price that walks, and somebody who takes from it."""

    def __init__(self):
        self.draw, self.mid = np.random.default_rng(0), 100.0

    def take(self):
        self.mid = round(self.mid + 0.1 * int(self.draw.integers(-1, 2)), 1)
        _, now = super().take()
        side = int(self.draw.choice([-1, 1]))
        quote = quotes([now - 2000], [0], [self.mid - 0.1], [5.0], [self.mid + 0.1], [5.0])
        return merge(quote, trades([now - 1000], [0], side, [self.mid + 0.1 * side], [9.0])), now


class Joins(Strategy):
    """Quotes at the best prices."""

    def wakes(self, d):
        return {QUOTE: None}

    def on_data(self, event, x, book, orders):
        orders.quote(0, book.bid[0], 1.0, book.ask[0], 1.0)


def test_a_simulation_of_what_paper_saw_does_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(ticking, "PIECE", 0.005)
    monkeypatch.setattr("qx.events.ROWS", 50)
    running, store = trade(tmp_path / "a.db", strategy=Joins(), feed=Moves, keeper=Keeper(tmp_path / "seen"))
    state, events = store.load_state(PAPER), kept(tmp_path / "seen")
    assert len(events) > 1 and state
    market = Market(running.instruments, events, {})
    began, ended = (pd.Timestamp(state[name]) for name in ("began", "time"))
    result, fills = simulate(Joins(), market, began, ended, 1000.0), running.kernel.fills()
    assert len(result.fills) > 20
    assert fills["time"].tolist() == result.fills.time.astype("int64").tolist()
    for column in ("qty", "price", "fee", "order"):
        assert fills[column].tolist() == result.fills[column].tolist()
