"""Who is followed on events: members, what is held and what has orders, and nobody else."""

import asyncio
from typing import Any

import msgspec
import numpy as np
import pandas as pd
import pytest
from picows import WSListener, WSMsgType, ws_create_server
from qx import Every, Instrument, Market, Panel, Strategy
from qx.events import quotes
from qx.live import binance_events, following
from qx.live import socket as sockets
from qx.live.following import GRACE, PATIENCE, Following
from qx.live.running import Running
from qx.live.store import Store
from test_ticking import Buys, Quotes, trade

S = 10**9
START = pd.Timestamp("2026-01-01").value
NAMES = ("X:A", "X:B", "X:C")


class Rotates(Strategy):
    """Holds 2 of the members. `who` are those from each time on."""

    def __init__(self, *who: tuple[int, str], leaves: str = "close"):
        self.who, self.goes = who, leaves

    def schedule(self):
        return Every("200ms")

    def members(self, d):
        rows = np.array([[name[-1] in names for name in d.names] for _, names in self.who])
        return Panel(rows, np.array([time for time, _ in self.who]), d.names)

    def leaves(self):
        return self.goes

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            orders.target(i, 2.0)


class Told:
    def __init__(self):
        self.names: list[list[str]] = []

    def follow(self, names):
        self.names.append(list(names))


def market(names: tuple[str, ...] = NAMES) -> Market:
    return Market(tuple(Instrument(c, tick=0.1, lot=0.01, taker=0.001, maker=0.0002) for c in names), [], {})


def quote(i: int, t: int):
    return quotes([t], [i], [99.0], [50.0], [101.0], [50.0])


def begun(strategy: Strategy) -> tuple[Running, Any, Following]:
    running, told = Running(strategy, market(), START, 1000.0), Told()
    feed: Any = told
    return running, told, Following(running, feed, lambda t: market(), START)


def test_a_decision_waits_for_the_first_prices_of_its_new_members():
    due = START + 100 * S
    running, told, following = begun(Rotates((START, "A"), (due, "AB")))
    following.look(START)
    running.meet(quote(0, START + 1), START + S)
    following.look(START + S)
    assert told.names == [["X:A"]]
    assert not following.ready(due, due) and told.names[1:] == [["X:A", "X:B"]]
    assert following.blind() == ["X:B"]
    assert following.ready(due, due + PATIENCE + 1)  # it goes without B
    running.meet(quote(1, due + S), due + 2 * S)
    assert following.ready(due, due + 2 * S) and following.blind() == []
    following.look(due + 3 * S)
    assert len(told.names) == 2  # nothing changed


def test_who_left_is_followed_while_something_is_held_and_a_while_longer():
    gone = START + 100 * S
    running, told, following = begun(Rotates((START, "A"), (gone, "B"), leaves="wait"))
    following.look(START)
    running.meet(quote(0, START + 1), START + S)
    running.decide(market(), START + S, START + S)
    assert running.book["qty"].tolist() == [2, 0, 0]
    following.ready(gone, gone)
    late = gone + 2 * GRACE
    following.look(late)
    assert told.names[-1] == ["X:A", "X:B"]
    running.act(late, lambda book, orders: orders.target(0, 0.0))
    assert running.book["qty"].tolist() == [0, 0, 0]
    following.look(late + GRACE)
    assert told.names[-1] == ["X:A", "X:B"]
    following.look(late + GRACE + 1)
    assert told.names[-1] == ["X:B"]


def test_without_members_everybody_is_followed_from_the_start():
    _, told, following = begun(Buys())
    following.look(START)
    assert told.names == [list(NAMES)]


def refused(store: Store) -> set[str]:
    assert {r["why"] for r in store.journal("refused")} == {"not in the universe"}
    return {r["instrument"] for r in store.journal("refused")}


class Delayed(Quotes):
    """Prices of those followed, and of each the first ones half a second after it was asked for."""

    def __init__(self):
        self.since: dict[str, int] = {}

    def follow(self, names):
        now = pd.Timestamp.now("UTC").value
        self.since = {name: self.since.get(name, now) for name in names}

    def take(self):
        now = pd.Timestamp.now("UTC").value
        there = [NAMES.index(name) for name, since in self.since.items() if now - since > S // 2]
        n = len(there)
        return quotes([now] * n, there, [99.0] * n, [5.0] * n, [101.0] * n, [5.0] * n), now


def test_a_member_is_bought_at_the_decision_that_it_came_with(tmp_path):
    joins = pd.Timestamp.now("UTC").value + 30 * S  # the clock starts once it is compiled
    settings: Any = {"feed": Delayed, "coins": NAMES, "stop": 2.0}
    _, store = trade(tmp_path / "a.db", strategy=Rotates((0, "AB"), (joins, "ABC")), **settings)
    fills, decisions = store.journal("fill"), store.journal("decision")
    assert [f["instrument"] for f in fills] == ["X:A", "X:B"] and refused(store) == {"X:C"}
    assert decisions[0]["late"] == [] and decisions[0]["at"] - decisions[0]["time"] > 0.2 * S


def test_a_member_without_prices_is_late_and_the_others_trade(tmp_path, monkeypatch):
    monkeypatch.setattr(following, "PATIENCE", S // 5)
    _, store = trade(tmp_path / "a.db", strategy=Rotates((0, "AB")), coins=NAMES)  # only A has quotes
    assert [f["instrument"] for f in store.journal("fill")] == ["X:A"] and refused(store) == {"X:C"}
    assert store.journal("decision")[0]["late"] == [["events", "X:B"]]


class Venue(WSListener):
    """Knows by connection what is subscribed to, as Binance would: from the address, then from what it is told."""

    def __init__(self, path: str, topics: list[set[str]]):
        self.topics = set(path.partition("streams=")[2].split("/")) - {""}
        topics.append(self.topics)

    def on_ws_connected(self, transport):
        self.transport = transport

    def on_ws_frame(self, transport, frame):
        if frame.msg_type == WSMsgType.TEXT:
            said = msgspec.json.decode(frame.get_payload_as_bytes())
            change = {"SUBSCRIBE": self.topics.update, "UNSUBSCRIBE": self.topics.difference_update}
            change[said["method"]](said["params"])
            transport.send(WSMsgType.TEXT, b'{"result":null,"id":1}')


@pytest.mark.parametrize("wait", [0.0, 0.0005, 0.1])
def test_binance_is_asked_for_those_who_are_followed_whatever_happens_to_the_connection(monkeypatch, wait):
    monkeypatch.setattr(sockets, "SHORTEST", 0.02)

    async def play():
        topics: list[set[str]] = []
        venues: list[Venue] = []

        def take(request):
            venues.append(Venue(request.path.decode(), topics))
            return venues[-1]

        server = await ws_create_server(take, "127.0.0.1", 0)
        base = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/stream?streams="
        monkeypatch.setattr(binance_events, "SOCKET", base)
        monkeypatch.setattr(binance_events, "BOOKS", base)
        names = [f"BINANCE.UM:{c}USDT" for c in "ABC"]
        feed = binance_events.EventFeed(names, deep=False)
        running = asyncio.create_task(feed.run())
        await asyncio.sleep(0.05)
        assert not topics  # nobody is followed, so nothing is opened
        for who in ([0], [0, 1], [2]):
            feed.follow([names[i] for i in who])
            await asyncio.sleep(wait)
        await asyncio.sleep(0.2)
        first = [sorted(t) for t in topics]
        for venue in venues:
            venue.transport.disconnect()
        feed.follow(names[1:])
        await asyncio.sleep(0.3)
        seen = feed.connections()
        running.cancel()
        await asyncio.wait([running])
        server.close()
        return first, [sorted(t) for t in topics[2:]], seen

    first, second, seen = asyncio.run(play())
    assert sorted(first) == [["cusdt@aggTrade"], ["cusdt@bookTicker"]]
    assert sorted(second) == [["busdt@aggTrade", "cusdt@aggTrade"], ["busdt@bookTicker", "cusdt@bookTicker"]]
    assert all(s["raised"] == 0 and s["connected"] == 2 for s in seen.values())
