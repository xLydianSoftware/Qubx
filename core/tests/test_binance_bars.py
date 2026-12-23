"""What the feed asks the venue for, and what becomes of the answers."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

import msgspec
import numpy as np
import pytest
from qx.data import Tail
from qx.live import binance
from qx.live.rest import Rest
from test_data import BOTH, fake  # noqa: F401, a fixture
from test_paper import MINUTE, NOW, Flips

SECOND = 10**9


@dataclass
class Counted:
    connected: int = 0


class Venue(Rest):
    """Bars of a price of 10. Of those that ended less than ten seconds ago it says something else."""

    def __init__(self, now: Callable[[], int], silent: tuple[str, ...] = ()):
        super().__init__("")
        self.now, self.silent, self.asked = now, silent, []

    async def insist[T](self, path: str, kind: type[T], **params: str | int) -> T:
        self.asked.append(params)
        if path == "fundingRate" or params["symbol"] in self.silent:
            return msgspec.convert([], kind)
        first, last, limit = (int(params[name]) for name in ("startTime", "endTime", "limit"))
        found = []
        for start in range(first, last + 1, 60_000)[:limit]:
            price = 10.0 if (start + 60_000) * 10**6 <= self.now() - 10 * SECOND else 9.0
            found.append([start, *[price] * 4, 5, start + 59_999, 50, 3, 1, 10, 0])
        return msgspec.convert(found, kind)


def closed(symbol: str, minute: int, price: float = 20.0) -> dict:
    """The socket's last word on a bar, the first of which is number 1."""
    start = NOW.value // 10**6 + (minute - 1) * 60_000
    fields = dict.fromkeys("ohlc", price) | dict.fromkeys("vqVQ", 1.0)
    return {"x": True, "t": start, "T": start + 59_999, "i": "1m", "s": symbol, "n": 3, **fields}


@pytest.fixture
def clock(monkeypatch):
    now = [NOW.value]
    monkeypatch.setattr(binance, "_now", lambda: now[0])
    return now


@pytest.fixture
def feed(fake):  # noqa: F811
    tail = Tail(Flips().data(), BOTH, "1D", NOW)
    return binance.Feed(tail, tail.pushed)


def closes(feed, minutes):
    return feed.tail.window(NOW.value + minutes * MINUTE).px.close.values[-minutes:].T.tolist()


def test_a_bar_is_asked_for_only_once_it_no_longer_changes(feed, clock):
    venue = Venue(lambda: clock[0])
    clock[0] = NOW.value + 3 * MINUTE + 2 * SECOND
    asyncio.run(feed.catch_up(venue))
    assert closes(feed, 2) == [[10.0, 10.0]] * 2
    assert feed.tail.gate.open(NOW.value + 3 * MINUTE), "the third ended two seconds ago"
    clock[0] += 8 * SECOND
    asyncio.run(feed.catch_up(venue))
    assert closes(feed, 3) == [[10.0, 10.0, 10.0]] * 2 and not feed.tail.gate.open(NOW.value + 3 * MINUTE)


def test_a_request_never_replaces_what_the_socket_said(feed, clock):
    for symbol in ("AUSDT", "1000BUSDT"):
        feed.hear(closed(symbol, 2))
    clock[0] = NOW.value + 2 * MINUTE + 10 * SECOND
    asyncio.run(feed.catch_up(Venue(lambda: clock[0])))
    assert closes(feed, 2) == [[10.0, 20.0]] * 2
    feed.hear(closed("AUSDT", 1, 30.0))
    assert closes(feed, 2) == [[10.0, 20.0]] * 2, "nor is a bar that was used changed by anybody"


def test_only_what_is_missing_is_asked_for_and_no_more_bars_than_that(feed, clock):
    for minute in (1, 2, 4):
        feed.hear(closed("1000BUSDT", minute))
    feed.hear(closed("1000BUSDT", 3))
    feed.hear(closed("AUSDT", 1))
    clock[0], venue = NOW.value + 4 * MINUTE + 10 * SECOND, Venue(lambda: clock[0])
    asyncio.run(feed.catch_up(venue))
    assert [(params["symbol"], params["limit"]) for params in venue.asked] == [("AUSDT", 3)]
    asyncio.run(feed.catch_up(venue))
    assert len(venue.asked) == 1


def test_an_instrument_of_which_the_venue_has_nothing_is_not_late(feed, clock):
    clock[0] = NOW.value + 5 * MINUTE + 10 * SECOND
    asyncio.run(feed.catch_up(Venue(lambda: clock[0], silent=("AUSDT",))))
    assert not feed.tail.gate.open(NOW.value + 5 * MINUTE)
    assert np.isnan(closes(feed, 5)[0]).all()


def test_a_closing_message_that_is_lost_is_asked_for_without_a_new_connection(feed, clock, monkeypatch):
    class Opens:
        def __init__(self, address, hear, opened, silence, name):
            self.opened, self.name, self.seen = opened, name, Counted()

        async def run(self):
            self.seen.connected += 1
            self.opened()
            await asyncio.sleep(60)

    venue = Venue(lambda: clock[0])
    monkeypatch.setattr(binance, "Socket", Opens)
    monkeypatch.setattr(binance, "requests", lambda: venue)
    clock[0] = NOW.value + 9 * SECOND + 9 * SECOND // 10  # a tenth before the feed looks again

    async def play():
        running = asyncio.create_task(feed.run(lambda: None))
        await asyncio.sleep(0.05)
        for minute in (1, 2):
            feed.hear(closed("1000BUSDT", minute))
        feed.hear(closed("AUSDT", 2))
        assert feed.tail.gate.open(NOW.value + 2 * MINUTE)
        clock[0] = NOW.value + 2 * MINUTE + 10 * SECOND
        await asyncio.sleep(0.2)
        running.cancel()
        await asyncio.wait([running])

    asyncio.run(play())
    assert feed.connections() == {"bars": {"connected": 1}}
    assert not feed.tail.gate.open(NOW.value + 2 * MINUTE) and closes(feed, 2)[0] == [10.0, 20.0]
