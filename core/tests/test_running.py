"""A run whose events come in pieces is the run that has them all at once."""

import json

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Every, Instrument, Market, StatefulStrategy, Strategy, simulate
from qx.events import QUOTE, TRADE, Events, merge, quotes, trades
from qx.live.running import Running

START = pd.Timestamp("2024-01-01").value
S = 10**9
LATENCY = ("40ms", "70ms")


class Maker(StatefulStrategy):
    """Quotes both sides around a price that moves with who trades; moves its orders, hears of them, and remembers."""

    def schedule(self):
        return Every("10s")

    def state(self, d):
        return given(**{name: np.zeros(len(d.names)) for name in ("lean", "bid", "ask", "heard")})

    def wakes(self, d):
        return {QUOTE: None, TRADE: None}

    def decide(self, x, book, orders, state):
        for i in range(len(book.qty)):
            orders.cancel_all(i)
            state.bid[i] = orders.limit(i, 1.0, book.mark[i] - 0.5 + state.lean[i], post=True)
            state.ask[i] = orders.limit(i, -1.0, book.mark[i] + 0.5 + state.lean[i], post=True)

    def on_data(self, event, x, book, orders, state):
        i = event.instrument
        if event.kind == TRADE:
            state.lean[i] = 0.9 * state.lean[i] + 0.02 * event.side * event.size
        elif abs(state.lean[i]) > 0.15:
            orders.amend(i, int(state.bid[i]), book.bid[i] - 0.1)

    def on_fill(self, fill, x, book, orders, state):
        orders.market(fill.instrument, -fill.qty / 2, 5)

    def on_order(self, news, x, book, orders, state):
        state.heard[news.instrument] += 1


def a_market(seed: int, seconds: int = 300) -> Market:
    draw, n = np.random.default_rng(seed), seconds * 5
    parts = []
    for i in range(2):
        at = lambda: START + np.sort(draw.choice(seconds * 1000, n, replace=False)) * S // 1000
        mid = 100 + 0.1 * draw.integers(-1, 2, n).cumsum()
        size = lambda: draw.integers(1, 9, n).astype(float)
        parts.append(quotes(at(), np.full(n, i), mid - 0.1, size(), mid + 0.1, size()))
        side = draw.choice([-1, 1], n)
        parts.append(trades(at(), np.full(n, i), side, mid + 0.1 * side * draw.integers(0, 5, n), size()))
    coins = tuple(Instrument(f"X:{c}", tick=0.1, lot=0.01, taker=0.0005, maker=0.0002) for c in "AB")
    return Market(coins, merge(*parts), {})


def piece(events: Events, begin: int, end: int) -> Events:
    these = (events.time > begin) & (events.time <= end)
    names = ("time", "seen", "instrument", "kind", "side", "price", "size")
    return Events(**{name: getattr(events, name)[these] for name in names})


@pytest.mark.parametrize("seed", range(4))
def test_pieces_of_any_size_give_the_fills_of_the_whole(seed):
    market = a_market(seed)
    whole = simulate(Maker(), market, "2024-01-01", "2024-01-01 00:05", latency=LATENCY)
    running = Running(Maker(), market, START, 100_000.0, LATENCY)
    cuts = np.random.default_rng(seed).integers(0, 300 * S, 400) + START
    due = START + 10 * S * np.arange(1, 31)
    for begin, end in np.lib.stride_tricks.sliding_window_view(np.unique([START - 1, *cuts, *due]), 2):
        running.meet(piece(market.events[0], begin, end), end)
        if end in due:
            running.decide(market, end, end)
    fills = running.kernel.fills()
    assert len(whole.fills) > 100 and {5} < set(whole.fills.tag) and whole.fills.maker.any()
    assert fills["time"].tolist() == whole.fills.time.astype("int64").tolist()
    for column in ("qty", "price", "order"):
        assert fills[column].tolist() == whole.fills[column].tolist()
    assert fills["fee"].tolist() == whole.fills.fee.tolist()
    assert len(running.kernel.refused()["time"]) == len(whole.refused)
    assert running.book["worth"][0] == pytest.approx(whole.equity.iloc[-1], abs=1e-9)


def test_without_decisions_the_money_is_as_of_the_last_fill():
    class Shares(StatefulStrategy):
        """Quotes a share of its money, and remembers what that was."""

        def state(self, d):
            return given(quoted=np.zeros(1), filled=np.zeros(1))

        def wakes(self, d):
            return {QUOTE: None}

        def on_data(self, event, x, book, orders, state):
            i, state.quoted[0] = event.instrument, book.total()
            orders.quote(i, book.bid[i], 1e-5 * book.total(), book.ask[i], 1e-5 * book.total())

        def on_fill(self, fill, x, book, orders, state):
            state.filled[0] = book.total()

    market = a_market(0)
    whole = simulate(Shares(), market, "2024-01-01", "2024-01-01 00:05", latency=LATENCY)
    running, events = Running(Shares(), market, START, 100_000.0, LATENCY), market.events[0]
    ends = [START - 1, int(events.time[events.kind == QUOTE][0]), *(START + S * np.arange(1, 301)).tolist()]
    for begin, end in zip(ends, ends[1:], strict=False):
        running.meet(piece(events, begin, end), end)
        if end == ends[1]:
            assert running.kept()["state"]["quoted"] == [100_000.0]
    fills, state = running.kernel.fills(), running.kept()["state"]
    assert len(whole.fills) > 100 and fills["qty"].tolist() == whole.fills.qty.tolist()
    assert state["quoted"] == state["filled"] != [100_000.0]


def test_funding_is_paid_on_what_is_held():
    class Holds(Strategy):
        def schedule(self):
            return Every("10s")

        def decide(self, x, book, orders):
            orders.target(0, 2.0)

    market = a_market(0)
    running = Running(Holds(), market, START, 1000.0)
    running.meet(piece(market.events[0], START - 1, START + S), START + S)
    running.decide(market, START, START + S)
    running.meet(piece(market.events[0], START + S, START + 5 * S), START + 5 * S)
    running.pay(START + 5 * S, [("X:B", 0.01), ("X:A", 0.0004), ("X:A", 0.0006)])
    running.meet(piece(market.events[0], START + 5 * S, START + 6 * S), START + 6 * S)
    assert running.book["qty"].tolist() == [2.0, 0.0]
    assert running.book["funding"][0] == pytest.approx(-2.0 * 0.001 * 100, rel=0.05) and running.book["funding"][1] == 0


def test_events_must_follow_what_was_run():
    market = a_market(0)
    running = Running(Maker(), market, START, 1000.0)
    running.meet(piece(market.events[0], START - 1, START + S), START + 2 * S)
    with pytest.raises(ValueError, match="before the time"):
        running.meet(piece(market.events[0], START + S, START + 3 * S), START + 3 * S)


def test_a_piece_must_be_run_to_its_end():
    market = a_market(0)
    running = Running(Maker(), market, START, 1000.0)
    running.meet(piece(market.events[0], START - 1, START + 2 * S), START + S)
    with pytest.raises(ValueError, match="end of the last"):
        running.meet(piece(market.events[0], START + 2 * S, START + 3 * S), START + 3 * S)


def told(running: Running) -> list[tuple]:
    fills = running.kernel.fills()
    return list(zip(*(fills[c].tolist() for c in ("time", "instrument", "qty", "price", "fee", "order")), strict=True))


@pytest.mark.parametrize("seed", range(4))
def test_another_process_goes_on_where_one_stopped(seed):
    """With the last quotes shown again it does the same; what we took from them is there again."""
    market, ends = a_market(seed), []
    events = market.events[0]
    draw = np.random.default_rng(seed)
    due = START + 10 * S * np.arange(1, 31)
    cuts = set(draw.integers(0, 300 * S, 40) + START)
    for dies in (False, True):
        running, fills, old = Running(Maker(), market, START, 100_000.0, LATENCY), [], 0
        for begin, end in np.lib.stride_tricks.sliding_window_view(np.unique([START - 1, *cuts, *due]), 2):
            running.meet(piece(events, begin, end), end)
            if end in due:
                running.decide(market, end, end)
            if dies and end in cuts:
                fills += told(running)[old:]
                kept = json.loads(json.dumps(running.kept()))
                running = Running(Maker(), market, end, 100_000.0, LATENCY)
                last = [
                    np.flatnonzero((events.time <= end) & (events.kind == QUOTE) & (events.instrument == i))[-2:]
                    for i in range(2)
                ]
                names = ("time", "seen", "instrument", "kind", "side", "price", "size")
                shown = {name: getattr(events, name)[np.sort(np.concatenate(last))] for name in names}
                running.meet(Events(**shown | {"time": np.full(4, end), "seen": np.full(4, end)}), end)
                running.resume(kept, lambda t: market)
                old = len(told(running))
        ends.append((fills + told(running)[old:], running.book["worth"][0], running.book["funding"].tolist()))
    assert len(ends[0][0]) > 100
    assert ends[0] == ends[1]


def test_a_state_of_records_is_kept_too():
    class Records(Maker):
        def state(self, d):
            return super().state(d)._replace(heard=np.zeros((len(d.names), 2), [("times", "f8"), ("last", "?")]))

        def on_order(self, news, x, book, orders, state):
            seen = state.heard[news.instrument, news.what % 2]
            seen.times, seen.last = seen.times + 1, True

    market = a_market(0)
    one, other = (Running(Records(), market, START, 100_000.0) for _ in range(2))
    one.decide(market, START, START)
    one.meet(piece(market.events[0], START - 1, START + 10 * S), START + 10 * S)
    kept = json.loads(json.dumps(one.kept()))
    other.resume(kept, lambda t: market)
    assert other.kept() == one.kept() and max(kept["state"]["heard"]["times"][0]) > 0


class Counts(StatefulStrategy):
    """Wants one more of each with every decision, and after a fill bids for the second far below."""

    def schedule(self):
        return Every("10s")

    def state(self, d):
        return given(calls=np.zeros(len(d.names)))

    def decide(self, x, book, orders, state):
        for i in range(len(book.qty)):
            state.calls[i] += 1
            orders.target(i, 2.0 * state.calls[i])

    def on_fill(self, fill, x, book, orders, state):
        orders.limit(1, 1.0, 50.0)


def test_a_late_instrument_gets_no_orders_and_keeps_its_state():
    market = a_market(0)
    running = Running(Counts(), market, START, 10_000.0)
    running.meet(piece(market.events[0], START - 1, START + S), START + S)
    running.decide(market, START, START + S, late=["X:B"])
    running.meet(piece(market.events[0], START + S, START + 2 * S), START + 2 * S)
    assert running.book["qty"].tolist() == [2.0, 0.0] and running.kept()["state"]["calls"] == [1.0, 0.0]
    assert {order["instrument"] for order in running.orders()} == {"X:B"}, "what a fill calls for goes out"
    running.decide(market, START + S, START + 2 * S)
    running.meet(piece(market.events[0], START + 2 * S, START + 3 * S), START + 3 * S)
    assert running.book["qty"].tolist() == [4.0, 2.0]
