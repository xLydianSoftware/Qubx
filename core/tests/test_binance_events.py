"""The book kept from the venue's messages, made by hand: a snapshot, changes before and after it, and holes."""

from time import time_ns

import msgspec
import pytest
from qx.events import ASK, BID, CLEAR, LEVEL, QUOTE, TRADE
from qx.live.binance_events import EventFeed, Snapshot

NAMES = ("BINANCE.UM:AUSDT", "BINANCE.UM:BUSDT")
SNAPSHOT = Snapshot(lastUpdateId=100, bids=[(10.0, 1.0), (9.0, 2.0)], asks=[(11.0, 3.0)])
GONE = [(CLEAR, BID, 0, 0), (CLEAR, ASK, 0, 0)]
WHOLE = [*GONE, (LEVEL, BID, 10, 1), (LEVEL, BID, 9, 2), (LEVEL, ASK, 11, 3)]


@pytest.fixture
def feed():
    return followed(deep=True)


def followed(deep):
    feed = EventFeed(NAMES, deep)
    feed.follow(NAMES)
    return feed


def change(first, last, before, bids=(), asks=(), symbol="AUSDT"):
    texts = lambda levels: [[str(price), str(size)] for price, size in levels]
    data = {"e": "depthUpdate", "s": symbol, "U": first, "u": last, "pu": before, "b": texts(bids), "a": texts(asks)}
    return msgspec.json.encode({"stream": "x", "data": data})


def rows(feed):
    e, _ = feed.take()
    return list(zip(e.kind.tolist(), e.side.tolist(), e.price.tolist(), e.size.tolist(), strict=True))


def wanted(feed):
    return [feed._wanted.get_nowait() for _ in range(feed._wanted.qsize())]


def test_changes_wait_for_a_snapshot_and_go_on_from_it(feed):
    feed.hear(change(90, 95, 89, [(8, 1)]), 1)
    feed.hear(change(96, 103, 95, [(10, 5)]), 2)
    feed.hear(change(104, 105, 103, [], [(12, 7)]), 3)
    assert rows(feed) == [] and wanted(feed) == ["AUSDT"]
    feed.take_snapshot("AUSDT", SNAPSHOT)
    assert rows(feed) == [*WHOLE, (LEVEL, BID, 10, 5), (LEVEL, ASK, 12, 7)]
    feed.hear(change(106, 110, 105, [(9, 0)]), 4)
    assert rows(feed) == [(LEVEL, BID, 9, 0)] and wanted(feed) == [] and feed.holes == 0


def test_a_snapshot_has_a_time_of_its_own(feed):
    feed.hear(change(96, 103, 95), 1)
    _, taken = feed.take()
    feed.take_snapshot("AUSDT", SNAPSHOT)
    events, _ = feed.take()
    assert len(set(events.time.tolist())) == 1 and events.time[0] > taken


def test_a_snapshot_newer_than_all_changes_waits_for_the_next(feed):
    feed.hear(change(90, 95, 89), 1)
    feed.take_snapshot("AUSDT", SNAPSHOT)
    assert rows(feed) == []
    feed.hear(change(98, 101, 95, [(10, 5)]), 2)
    assert rows(feed) == [*WHOLE, (LEVEL, BID, 10, 5)] and wanted(feed) == ["AUSDT"]


def test_a_snapshot_older_than_the_changes_is_asked_for_again(feed):
    feed.hear(change(105, 107, 104, [(10, 5)]), 1)
    assert wanted(feed) == ["AUSDT"]
    feed.take_snapshot("AUSDT", SNAPSHOT)
    assert rows(feed) == [] and wanted(feed) == ["AUSDT"]
    feed.take_snapshot("AUSDT", msgspec.structs.replace(SNAPSHOT, lastUpdateId=106))
    assert rows(feed) == [*WHOLE, (LEVEL, BID, 10, 5)]


def test_after_a_hole_the_book_is_gone_until_it_is_whole_again(feed):
    feed.hear(change(96, 103, 95), 1)
    feed.take_snapshot("AUSDT", SNAPSHOT)
    assert rows(feed) == WHOLE and wanted(feed) == ["AUSDT"]
    feed.hear(change(120, 125, 119, [(10, 9)]), 2)
    assert rows(feed) == GONE and wanted(feed) == ["AUSDT"] and feed.holes == 1
    feed.hear(change(126, 127, 125), 3)
    assert rows(feed) == [], "it is told once"
    feed.take_snapshot("AUSDT", msgspec.structs.replace(SNAPSHOT, lastUpdateId=121))
    assert rows(feed) == [*WHOLE, (LEVEL, BID, 10, 9)]


def test_with_the_connection_every_book_is_gone(feed):
    feed.hear(change(96, 103, 95), 1)
    feed.take_snapshot("AUSDT", SNAPSHOT)
    rows(feed), wanted(feed)
    feed._topics[1].socket.closed()
    clears, _ = feed.take()
    assert clears.kind.tolist() == [CLEAR] * 4 and clears.instrument.tolist() == [0, 0, 1, 1]
    feed.hear(change(104, 105, 103, [(10, 5)]), 2)
    assert rows(feed) == [] and wanted(feed) == ["AUSDT"]


def test_trades_and_quotes_have_the_side_and_the_time_we_heard_them():
    feed = followed(deep=False)
    trade = {"e": "aggTrade", "s": "BUSDT", "p": "10.5", "q": "2", "T": 5}
    best = {"e": "bookTicker", "s": "AUSDT", "b": "10", "B": "1", "a": "11", "A": "3"}
    # the clock was set back before the second
    for data, received in (({**trade, "m": False}, 7), ({**trade, "m": True}, 6), (best, 8)):
        feed.hear(msgspec.json.encode({"stream": "x", "data": data}), received)
    e, now = feed.take()
    assert e.time.tolist() == e.seen.tolist() == [7, 8, 9, 9] and e.instrument.tolist() == [1, 1, 0, 0]
    assert e.kind.tolist() == [TRADE, TRADE, QUOTE, QUOTE] and e.side.tolist() == [BID, ASK, BID, ASK]
    assert e.price.tolist() == [10.5, 10.5, 10, 11] and e.size.tolist() == [2, 2, 1, 3]
    # nor does it go back behind what was taken
    feed.hear(msgspec.json.encode({"stream": "x", "data": best}), 9)
    later, _ = feed.take()
    assert now > 8 and later.time.tolist() == [now + 1, now + 1]


def test_two_messages_never_have_one_time(feed):
    """As with a clock that was set back: rows of one coin and time are one update, of which a strategy hears once."""
    best = b'{"data":{"e":"bookTicker","s":"AUSDT","b":"99","B":"1","a":"101","A":"2"}}'
    for received in (time_ns(), 5, 5):
        feed.hear(best, received)
    events, now = feed.take()
    assert len(set(events.time.tolist())) == 3 and events.time[-1] < now
