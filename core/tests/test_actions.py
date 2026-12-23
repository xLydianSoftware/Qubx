"""What people ask of a run happens between two decisions, with its orders and its state, or not at all."""

import asyncio
import json
import time
from threading import Thread
from types import SimpleNamespace
from typing import Any, NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest
import qx
from qx.actions import actions_of
from qx.data import Tail
from qx.live import loop, ticking
from qx.live.beside import Beside
from qx.live.control import Actions
from qx.live.gate import Gate
from qx.live.paper import Paper
from qx.live.running import Running
from qx.live.session import Session
from qx.live.store import Store
from qx.live.ticking import Ticking
from qx.market import Instrument, Market
from test_data import fake  # noqa: F401
from test_paper import BOTH, MINUTE, NOW, Flips
from test_ticking import COIN, Quotes, quiet

BAR = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1.0}


class Sizes(NamedTuple):
    size: qx.Floats


class Holds(qx.StatefulStrategy[None, Sizes]):
    """Wants to hold what its state says."""

    data, schedule = Flips.data, Flips.schedule

    def signals(self, d):
        return Sizes(d.px.close)

    def state(self, d):
        return Sizes(np.full(len(d.names), 1.0))

    def decide(self, x, book, orders, state):
        for i in range(len(book.qty)):
            orders.target(i, state.size[i])

    @qx.action("Hold another quantity")
    def resize(self, names, state, orders, symbol: str, size: float, now: bool = False) -> str:
        i = names.index(symbol)
        state.size[i] = size
        if now:
            orders.market(i, size)
        if size > 100:
            raise ValueError("too much")
        return f"{symbol}: {size}"

    @qx.action("What it wants to hold", read_only=True)
    def sizes(self, names, state):
        state.size[:] += 0.0
        return dict(zip(names, state.size, strict=True))


class Bars:
    """A run on bars, minute by minute."""

    def __init__(self, path, strategy=None):
        self.tail = Tail(Flips().data(), BOTH, "1D", NOW)
        self.store = Store(path)
        venue = Paper(self.tail, 1000.0, self.store.load_state(loop.PAPER))
        session = Session(strategy or Holds(), self.tail.window, venue, self.store)
        session.start()
        feed: Any = None
        self.run = loop.Deciding(session, self.tail, feed, venue, qx.Every("5min"))
        self.actions, self.t = Actions(self.run, self.store), NOW.value

    def pass_to(self, minute):
        while self.t < NOW.value + minute * MINUTE:
            self.t += MINUTE
            for name in BOTH:
                self.tail.add("px", name, self.t, BAR)
            self.run.due = self.t // (5 * MINUTE) * (5 * MINUTE) + 5 * MINUTE
            if self.t % (5 * MINUTE) == 0:
                loop.step(self.run.session, self.run.venue, self.t)
            else:
                loop.hear(self.run.session, self.tail, self.run.venue, self.run.due)

    def ask(self, name, monkeypatch=None, **params):
        return self.actions.run(name, params, self.t)

    @property
    def held(self):
        return self.run.venue.account().qty


@pytest.fixture
def bars(fake, tmp_path, monkeypatch):  # noqa: F811
    made = Bars(tmp_path / "s.db")
    monkeypatch.setattr(loop, "_now", lambda: made.t + MINUTE // 2)
    made.pass_to(6)
    assert made.held == {BOTH[0]: 1.0, BOTH[1]: 1.0}
    return made


def test_an_action_has_orders_and_state(bars, tmp_path):
    assert bars.ask("resize", symbol=BOTH[0], size=3, now=True) == f"{BOTH[0]}: 3.0"
    assert bars.ask("sizes") == {BOTH[0]: 3.0, BOTH[1]: 1.0}
    assert bars.ask("get_orders")["orders"][0] | {"id": ""} == {
        "instrument": BOTH[0], "id": "", "type": "MARKET", "side": "BUY", "quantity": 3.0, "price": None,
        "status": "PENDING",
    }  # fmt: skip
    bars.pass_to(8)
    assert bars.held == {BOTH[0]: 4.0, BOTH[1]: 1.0}, "at the next bar"
    bars.pass_to(11)
    assert bars.held == {BOTH[0]: 3.0, BOTH[1]: 1.0}, "what its state wants"
    (note,) = bars.store.journal("action")
    assert (note["name"], note["orders"]) == ("resize", 1) and note["params"]["size"] == 3
    order = bars.store.journal("order")[2]
    assert order["sent"] and order["id"] in {f["order"] for f in bars.store.journal("fill")}
    # and after the process has gone
    again = Bars(tmp_path / "s.db")
    assert again.held == bars.held and again.ask("sizes")[BOTH[0]] == 3.0


def test_one_that_raises_changes_nothing(bars):
    before = bars.store.load_state("Holds"), len(bars.store.journal("order", "action"))
    with pytest.raises(ValueError, match="too much"):
        bars.ask("resize", symbol=BOTH[0], size=101.0, now=True)
    assert bars.run.orders() == [] and bars.ask("sizes")[BOTH[0]] == 1.0
    assert (bars.store.load_state("Holds"), len(bars.store.journal("order", "action"))) == before


def test_the_record_still_explains_the_positions_after_an_action(bars, tmp_path):
    bars.ask("close_positions")
    bars.pass_to(8)
    assert not any(bars.held.values())
    bars.ask("resize", symbol=BOTH[0], size=2.0)
    assert not any(Bars(tmp_path / "s.db").held.values()), "it starts, so nothing was strange"


def test_a_pause_outlives_the_process(bars, tmp_path):
    bars.ask("pause")
    bars.ask("close_position", symbol=BOTH[0].split(":")[1])
    bars.pass_to(16)
    assert bars.held == {BOTH[0]: 0.0, BOTH[1]: 1.0}
    assert [h["paused"] for h in bars.store.journal("hold")] == [True, True]
    again = Bars(tmp_path / "s.db")
    assert again.run.paused and again.ask("get_state")["paused"]
    again.ask("resume")
    assert not Bars(tmp_path / "s.db").run.paused


def test_an_action_does_not_overtake_a_decision_that_waits(bars, monkeypatch):
    monkeypatch.setattr(loop, "_now", lambda: bars.run.due + MINUTE)
    bars.ask("cancel_orders")
    assert bars.run.venue.now < bars.run.due
    bars.pass_to(10)
    assert len(bars.store.journal("decision")) == 2


def test_cancel_takes_the_orders_that_rest(bars):
    class Far(Holds):
        def decide(self, x, book, orders, state):
            for i in range(len(book.qty)):
                orders.limit(i, 1.0, 5.0)

    bars.run.session.strategy = Far()
    bars.pass_to(12)
    resting = bars.ask("get_orders")["orders"]
    assert [o["status"] for o in resting].count("OPEN") == 2 and resting[0]["price"] == 5.0
    bars.ask("cancel_orders", symbol=BOTH[0])
    bars.pass_to(14)
    assert {o["instrument"] for o in bars.ask("get_orders")["orders"]} == {BOTH[1]}


def test_wrong_calls_are_told(bars):
    for name, params, why in [
        ("resize", {"symbol": BOTH[0]}, "needs size"),
        ("resize", {"symbol": BOTH[0], "size": "2"}, "should be of type number"),
        ("resize", {"symbol": BOTH[0], "size": 2, "x": 1}, "no parameter x"),
        ("close_position", {"symbol": "ZUSDT"}, "none of its"),
    ]:
        with pytest.raises(ValueError, match=why):
            bars.ask(name, **params)


def test_a_wrong_action_is_told_where_it_is_written():
    with pytest.raises(TypeError, match="cannot ask for orders"):

        class Looks(Flips):
            @qx.action("x", read_only=True)
            def look(self, orders):
                pass

    with pytest.raises(TypeError, match="say the type of symbol"):

        class Untyped(Flips):
            @qx.action("x")
            def close(self, orders, symbol):
                pass

    assert [a.name for a in actions_of(Holds())] == ["resize", "sizes"] and actions_of(Flips()) == []


class Buys(qx.StatefulStrategy[None, Sizes]):
    """On events."""

    def schedule(self):
        return qx.Every("200ms")

    def state(self, d):
        return Sizes(np.full(len(d.names), 2.0))

    def decide(self, x, book, orders, state):
        orders.target(0, state.size[0])

    resize = Holds.resize

    @qx.action("Rests far away")
    def far(self, orders) -> int:
        return orders.limit(0, 1.0, 50.0)


@pytest.fixture
def served(tmp_path):
    """A run on events that people talk to: ask(path, body) -> code and answer."""
    market = Market((Instrument(COIN, tick=0.1, lot=0.01, taker=0.001, maker=0.0002),), [], {})
    Running(Buys(), market, 0, 1000.0)  # it compiles before the clock runs
    beside = Beside(tmp_path / "a.db", "bot", control="0")
    control, runs = beside.control, []
    assert control

    def go():
        with beside.store() as store:
            now = pd.Timestamp.now("UTC").value
            tail: Any = SimpleNamespace(
                began=now, gate=Gate(frozenset(), "0s"), window=lambda t: market, payments={}, heard=lambda: {}
            )
            feed: Any = SimpleNamespace(run=quiet)
            runs.append(Ticking(Buys(), tail, feed, Quotes(), Running(Buys(), market, now, 1000.0), store))
            beside.run(runs[0], now + 4 * 10**9)

    def ask(path, body=None, **head):
        data = None if body is None else json.dumps(body).encode()
        head = {"Content-Type": "application/json"} | head
        try:
            with urlopen(Request(f"http://127.0.0.1:{control.port}{path}", data, head), timeout=5) as answer:
                return answer.status, json.loads(answer.read())
        except HTTPError as why:
            return why.code, json.loads(why.read())

    thread = Thread(target=go)
    thread.start()
    while not runs or control.ask is None or not beside.ready():
        time.sleep(0.01)
    time.sleep(0.5)
    yield ask, runs[0]
    thread.join()


def test_people_talk_to_a_run_over_http(served, tmp_path):
    ask, run = served
    assert ask("/health") == (200, {"status": "ok"}) and ask("/ready") == (200, {"status": "ready"})
    code, listed = ask("/actions")
    assert code == 200 and listed["bot_id"] == "bot"
    resize = next(a for a in listed["actions"] if a["name"] == "resize")
    assert resize["params"][1:] == [
        {"name": "size", "type": "number", "description": "Parameter: size", "required": True},
        {"name": "now", "type": "boolean", "description": "Parameter: now", "required": False, "default": False},
    ]
    state = ask("/actions/get_state", {"params": {}})[1]["data"]
    assert state["exchanges"]["X"]["positions"]["A"]["quantity"] == 2.0
    assert state["exchanges"]["X"]["positions"]["A"]["max_notional"] is None
    answer = {"status": "ok", "data": None, "message": f"{COIN}: 3.0"}
    assert ask("/actions/resize", {"params": {"symbol": COIN, "size": 3}}) == (200, answer)
    order = ask("/actions/far", {})[1]["data"]
    time.sleep(0.4)
    held = ask("/actions/get_positions", {})[1]["data"]["positions"][COIN]["quantity"]
    assert held == 3.0
    assert ask("/actions/get_orders", {})[1]["data"]["orders"] == [
        {"instrument": COIN, "id": str(order), "type": "LIMIT", "side": "BUY", "quantity": 1.0, "price": 50.0,
         "status": "OPEN"}
    ]  # fmt: skip
    assert ask("/actions/resize", {"params": {"symbol": COIN, "size": 101}}) == (400, {"detail": "too much"})
    assert ask("/actions/nothing", {})[0] == 400 and ask("/nothing")[0] == 404
    assert ask("/actions/far", [1])[0] == 422
    assert ask("/actions/resize", {}, Origin="http://a.page")[0] == 403
    assert ask("/actions/resize", {}, **{"Content-Type": "text/plain"})[0] == 403
    ask("/actions/pause", {}), ask("/actions/close_positions", {})
    time.sleep(0.5)
    assert ask("/actions/get_positions", {})[1]["data"]["positions"][COIN]["quantity"] == 0.0
    assert ask("/actions/get_orders", {})[1]["data"]["orders"] == []
    names = [a["name"] for a in Store(tmp_path / "a.db").journal("action")]
    assert names == ["resize", "far", "pause", "close_positions"]


def test_a_silent_feed_is_late():
    run: Any = SimpleNamespace(
        tail=SimpleNamespace(gate=Gate(frozenset({("px", COIN)}), "1s"), heard=lambda: {}),
        _heard=0, _came=0, names=(COIN,), _delay=None, now=0,
        bars=None, events=None,
    )  # fmt: skip
    assert Ticking.pulse(run, ticking.QUIET + 1)["late"] == ["px", "events"]
    run.tail.gate.closed("px", COIN, ticking.QUIET)
    assert Ticking.pulse(run, ticking.QUIET)["late"] == []


def test_a_strategy_that_trades_on_fills_cannot_be_paused(tmp_path):
    class Fills(qx.Strategy):
        def on_fill(self, fill, x, book, orders):
            pass

    live: Any = SimpleNamespace(strategy=Fills(), names=(), paused=False)
    actions = Actions(live, Store(tmp_path / "a.db"))
    with pytest.raises(ValueError, match="on_fill"):
        actions.run("pause", {}, 0)
    assert not live.paused


def test_an_action_that_nobody_waits_for_any_more_never_happens(tmp_path):
    beside, done = Beside(tmp_path / "a.db", "x"), []

    async def late():
        actions: Any = SimpleNamespace(run=lambda *a: done.append(a))
        beside._ask(asyncio.get_running_loop(), actions, "x", {}).cancel()
        await asyncio.sleep(0.01)

    asyncio.run(late())
    assert not done
