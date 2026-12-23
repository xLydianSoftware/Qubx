"""Every rule of matching on events, with numbers checked by hand. Times are seconds after the start."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, StatefulStrategy, Strategy, simulate
from qx.events import ASK, BID, CLEAR, LEVEL, MARK, QUOTE, TRADE, Events, levels, marks, merge, quotes, rows, trades
from qx.orders import ENDED, REFUSALS, RESTING, depth
from qx.schedule import Every

S = 1_000_000_000
START = pd.Timestamp("2024-01-01").value
X = Instrument("X:A", tick=0.5, lot=1.0, taker=0.001, maker=0.0001)
Y = Instrument("X:B", tick=0.5, lot=1.0, taker=0.0005, maker=0.0002)


def at(*seconds):
    return START + np.array([round(s * S) for s in seconds])


def quote(second, bid, bid_size, ask, ask_size, i=0, delay=0.0):
    return quotes(at(second), [i], [bid], [bid_size], [ask], [ask_size], at(second + delay))


def trade(second, side, price, size, i=0):
    return trades(at(second), [i], [side], [price], [size])


def level(second, side, price, size):
    return levels(at(second), [0], [side], [price], [size])


def run(events, script, **settings):
    return run_events(merge(*events), script, **settings)


def run_events(events, script, on_fill=None, wakes=None, on_order=None, **settings):
    """`script[second](book, orders)` is called at that second; decisions are taken every second."""

    class Scripted(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            if k + 1 in script:
                script[k + 1](book, orders)

        def wakes(self, d):
            return wakes[0] if wakes else {}

    if on_fill:
        Scripted.on_fill = lambda self, fill, x, book, orders: on_fill(fill, book, orders)
    if on_order:
        Scripted.on_order = lambda self, news, x, book, orders: on_order(news, book, orders)
    if wakes:
        Scripted.on_data = lambda self, event, x, book, orders: wakes[1](event, book, orders)
    m = Market((X, Y), events, {})
    return simulate(Scripted(), m, "2024-01-01", "2024-01-01 00:01", **settings, compile=False)


def fills(r):
    return [((f.time.value - START) / S, f.qty, f.price, f.maker) for f in r.fills.itertuples()]


BOOK = quote(0.5, 99, 10, 101, 5)


def test_a_taker_pays_the_ask_it_finds_on_arrival():
    events = [BOOK, quote(1.5, 100, 10, 102, 5)]
    r = run(events, {1: lambda b, o: o.market(0, 2.0)})
    assert fills(r) == [(1.0, 2.0, 101, False)]
    assert r.fills.fee[0] == pytest.approx(-2 * 101 * 0.001)
    assert r.cells.slippage.iloc[:, 0].sum() == pytest.approx(-2.0)  # one over the mid, twice
    assert fills(run(events, {1: lambda b, o: o.market(0, 2.0)}, latency="600ms")) == [(1.6, 2.0, 102, False)]


def test_a_taker_walks_the_book_up_to_its_limit():
    events = [level(0.5, ASK, 101, 5), level(0.5, ASK, 102, 5), level(0.5, ASK, 104, 5), level(0.5, BID, 99, 5)]
    r = run(events, {1: lambda b, o: o.limit(0, 12.0, 102.0)})
    assert fills(r) == [(1.0, 5.0, 101, False), (1.0, 5.0, 102, False)]
    r = run([*events, trade(2.5, -1, 102, 1)], {1: lambda b, o: o.limit(0, 12.0, 102.0)})
    assert fills(r)[2:] == [(2.5, 1.0, 102, True)]  # the rest is the new best bid
    r = run([*events, trade(2.5, -1, 102, 1)], {1: lambda b, o: o.limit(0, 12.0, 102.0, now=True)})
    assert len(r.fills) == 2


def test_what_we_took_is_gone_until_the_data_renews_it():
    buy = lambda b, o: o.market(0, 4.0)
    r = run([BOOK, quote(2.5, 99, 10, 101, 5)], {1: buy, 2: buy, 3: buy})
    assert fills(r) == [(1.0, 4.0, 101, False), (2.0, 1.0, 101, False), (3.0, 4.0, 101, False)]
    assert list(r.refused.why) == ["no liquidity"] and r.refused.qty[0] == 3.0


def test_a_maker_waits_for_its_turn_in_the_queue():
    bid = {1: lambda b, o: o.limit(0, 3.0, 99.0)}
    r = run([BOOK, trade(2.5, -1, 99, 8), trade(3.5, -1, 99, 4), trade(4.5, -1, 99, 4)], bid)
    assert fills(r) == [(3.5, 2.0, 99, True), (4.5, 1.0, 99, True)]
    assert r.fills.fee[0] == pytest.approx(-2 * 99 * 0.0001)


def test_sizes_in_contracts_give_the_same_money_as_in_coins():
    def bought(per_coin):
        sizes = [quote(0.5, 99, 10 * per_coin, 101, 5 * per_coin), trade(2.5, -1, 99, 12 * per_coin)]
        contract = replace(X, multiplier=1 / per_coin)
        market = Market((contract, Y), merge(*sizes), {})

        class Bid(Strategy):
            def schedule(self):
                return Every("1s")

            def decide(self, x, book, orders):
                k = (book.now() - START) // 1_000_000_000 - 1
                if k == 0:
                    orders.limit(0, 3.0 * per_coin, 99.0)

        return simulate(Bid(), market, "2024-01-01", "2024-01-01 00:01", compile=False)

    coins, contracts = bought(1), bought(100)
    # 10 stood before us
    assert coins.fills.qty.tolist() == [2.0] and contracts.fills.qty.tolist() == [200.0]
    assert contracts.fills.fee[0] == pytest.approx(coins.fills.fee[0])
    assert contracts.metrics.price == pytest.approx(coins.metrics.price)


def test_a_trade_through_our_price_fills_no_more_than_it_traded():
    bid = {1: lambda b, o: o.limit(0, 3.0, 99.0)}
    assert fills(run([BOOK, trade(2.5, -1, 98.5, 2)], bid)) == [(2.5, 2.0, 99, True)]
    assert fills(run([BOOK, trade(2.5, 1, 98.5, 2)], bid)) == []  # a buyer does not hit bids


def test_after_a_trade_through_our_price_nobody_stands_before_us():
    bid = {1: lambda b, o: o.limit(0, 5.0, 99.0)}
    assert fills(run([BOOK, trade(2.5, -1, 98.5, 2), trade(3.5, -1, 99, 9)], bid)) == [
        (2.5, 2.0, 99, True),
        (3.5, 3.0, 99, True),
    ]


def test_two_orders_share_a_trade():
    bids = {1: lambda b, o: (o.limit(0, 1.0, 99.0, 1), o.limit(0, 2.0, 99.5, 2))}
    r = run([BOOK, trade(2.5, -1, 99, 12)], bids)
    assert list(r.fills.tag) == [2]  # the better price first; 10 of the other 10 stood before the second
    r = run([BOOK, trade(2.5, -1, 99, 13)], bids)
    assert list(r.fills.tag) == [2, 1]


def test_a_quote_that_comes_to_our_price_fills_no_more_than_its_size():
    ask = {1: lambda b, o: o.limit(0, -9.0, 101.5)}
    came = lambda *quotes: fills(run([BOOK, *(quote(2.5 + k, *q, 103, 1) for k, q in enumerate(quotes))], ask))
    at_ours = lambda time, qty: (time, -qty, 101.5, True)
    assert came((101.5, 2)) == [at_ours(2.5, 2)]
    assert came((101.5, 20)) == [at_ours(2.5, 9)]
    # it stays, it shrinks: nothing new; it grows by 3
    assert came((101.5, 2), (101.5, 2), (101.5, 1), (101.5, 4)) == [at_ours(2.5, 2), at_ours(5.5, 3)]
    # a better one is new; the one behind it may have stood there all the time
    assert came((101.5, 2), (102, 1), (101.5, 6)) == [at_ours(2.5, 2), at_ours(3.5, 1)]
    # it went and came again
    assert came((101.5, 2), (101, 5), (101.5, 2)) == [at_ours(2.5, 2), at_ours(4.5, 2)]


def test_with_the_whole_book_all_levels_down_to_our_price_count():
    book = [level(0.5, BID, 99, 10), level(0.5, ASK, 101, 5)]
    ask = {1: lambda b, o: o.limit(0, -9.0, 101.5)}
    came = [level(2.5, BID, 101.5, 2), level(2.5, BID, 102, 1), level(2.5, BID, 101, 50)]
    assert fills(run([*book, *came], ask)) == [(2.5, -3.0, 101.5, True)]
    # one level goes, another grows by as much: it moved
    moved = [level(3.5, BID, 101.5, 0), level(3.5, BID, 102, 3)]
    assert fills(run([*book, *came, *moved], ask)) == [(2.5, -3.0, 101.5, True)]


def test_a_level_we_took_is_not_new_when_another_changes():
    book = [level(0.5, BID, 99, 10), level(0.5, ASK, 101, 5)]
    buy = {1: lambda b, o: o.limit(0, 9.0, 101.0)}
    r = run([*book, level(2.5, ASK, 102, 7), level(3.5, ASK, 101, 6)], buy)
    assert fills(r) == [(1.0, 5.0, 101, False), (3.5, 1.0, 101, True)]


def test_two_orders_share_what_comes():
    asks = {1: lambda b, o: (o.limit(0, -1.0, 101.0, 1), o.limit(0, -4.0, 101.5, 2))}
    r = run([quote(0.5, 99, 10, 103, 5), quote(2.5, 101.5, 3, 103, 5)], asks)
    assert [(tag, qty) for tag, qty in zip(r.fills.tag, r.fills.qty, strict=True)] == [(1, -1.0), (2, -2.0)]


def test_what_filled_a_resting_order_is_gone_for_our_next_one():
    orders = {1: lambda b, o: o.limit(0, -3.0, 101.5), 3: lambda b, o: o.market(0, -4.0)}
    r = run([BOOK, quote(2.5, 101.5, 5, 102, 1)], orders)
    assert fills(r) == [(2.5, -3.0, 101.5, True), (3.0, -2.0, 101.5, False)]


def test_a_trade_and_what_rests_of_the_same_order_are_two_quantities():
    # a seller of 15: 10 trade with who stood before us, 1 with us, and 4 rest at our price
    bid = {1: lambda b, o: o.limit(0, 9.0, 99.0)}
    r = run([BOOK, trade(2.5, -1, 99, 11), quote(2.6, 98, 1, 99, 4)], bid)
    assert fills(r) == [(2.5, 1.0, 99, True), (2.6, 4.0, 99, True)]


def test_cancels_before_us_count_only_in_the_probabilistic_model():
    events = [BOOK, quote(2.5, 99, 30, 101, 5), quote(3.5, 99, 20, 101, 5), trade(4.5, -1, 99, 8)]
    bid = {1: lambda b, o: o.limit(0, 1.0, 99.0)}
    assert fills(run(events, bid)) == []
    # 10 before us and 20 behind: of 10 cancelled, a third were before us, so 6.67 remain
    assert fills(run(events, bid, queue=1.0)) == [(4.5, 1.0, 99, True)]


def test_an_order_deeper_than_the_quotes_waits_until_its_level_shows():
    events = [BOOK, quote(2.5, 98, 4, 101, 5), trade(3.5, -1, 98, 4), trade(4.5, -1, 98, 1)]
    assert fills(run(events, {1: lambda b, o: o.limit(0, 1.0, 98.0)})) == [(4.5, 1.0, 98, True)]


def test_a_snapshot_does_not_move_us_to_the_front():
    clear = rows(CLEAR, at(2.5, 2.5), [0, 0], [BID, ASK], 0.0, 0.0)
    events = [level(0.5, BID, 99, 10), level(0.5, ASK, 101, 5), clear, level(2.5, BID, 99, 10), trade(3.5, -1, 99, 10)]
    assert fills(run(events, {1: lambda b, o: o.limit(0, 1.0, 99.0)})) == []


@pytest.mark.parametrize("deep", [True, False])
def test_while_the_book_is_unknown_there_are_no_prices_and_no_liquidity(deep):
    tell = (lambda s, bid, n: [level(s, BID, bid, n), level(s, ASK, 101, 5)]) if deep else (
        lambda s, bid, n: [quote(s, bid, n, 101, 5)])  # fmt: skip
    clear = rows(CLEAR, at(2.5, 2.5), [0, 0], [BID, ASK], 0.0, 0.0)
    seen = {}

    def look(b, o):
        seen[len(seen)] = [b.bid[0], b.ask[0], b.bid_size[0], b.mark[0], depth(b, 0, 1, 99.0)]

    def try_all(b, o):
        look(b, o)
        o.market(0, 1.0)

    script = {1: lambda b, o: o.limit(0, 1.0, 99.0), 2: look, 3: try_all, 5: look}
    r = run([*tell(0.5, 99, 10), clear, trade(3.5, -1, 99, 4), *tell(4.5, 99, 7), trade(5.5, -1, 99, 6)], script)
    # the mark stays the last one
    np.testing.assert_equal(
        list(seen.values()), [[99, 101, 10, 100, 10], [np.nan, np.nan, 0, 100, np.nan], [99, 101, 7, 100, 7]]
    )
    assert list(r.refused.why) == ["no liquidity"]
    # 10 stood before us, 4 of them traded meanwhile, 6 trade now
    assert fills(r) == []


def test_an_order_sent_while_the_book_is_unknown_joins_the_end_once_it_is_known():
    clear = rows(CLEAR, at(1.5, 1.5), [0, 0], [BID, ASK], 0.0, 0.0)
    events = [BOOK, clear, trade(2.5, -1, 99, 50), quote(3.5, 99, 7, 101, 5), trade(4.5, -1, 99, 8)]
    assert fills(run(events, {2: lambda b, o: o.limit(0, 3.0, 99.0)})) == [(4.5, 1.0, 99, True)]


def test_post_only_is_refused_when_it_would_take():
    r = run([BOOK], {1: lambda b, o: o.limit(0, 1.0, 101.0, post=True)})
    assert len(r.fills) == 0 and list(r.refused.why) == ["would take"]


def test_an_unchanged_quote_keeps_its_place():
    same = lambda b, o: o.quote(0, 99.0, 2.0, 101.0, 2.0)
    more = lambda b, o: o.quote(0, 99.0, 3.0, 101.0, 2.0)
    events = [BOOK, trade(1.5, -1, 99, 9), quote(1.6, 99, 11, 101, 5), trade(2.5, -1, 99, 2)]
    assert fills(run(events, {1: same, 2: same})) == [(2.5, 1.0, 99, True)]
    assert fills(run(events, {1: same, 2: more})) == []  # a larger quote joins at the end


def test_a_quote_is_sent_again_only_if_it_would_change_something():
    """Resting orders count what is sent and not yet answered, so they show each message."""
    sent = []
    same = lambda b, o: (sent.append(int(b.resting[0])), o.quote(0, 99.0, 2.0, np.nan, 0.0))
    # 99 stands from 1.0 on, half of it trades at 2.6, all is cancelled at 5
    script = {k: same for k in (1, 2, 3, 4, 6, 7)} | {5: lambda b, o: (o.cancel_all(0), same(b, o))}
    events = [quote(0.5, 98, 10, 101, 5), trade(2.6, -1, 98.5, 1)]
    r = run(events, script, latency=("100ms", "1500ms"))
    # sent at 1; at 5 after the cancel; the trade is only heard at 4.1, so it is sent anew at 5 and not at 4
    assert sent == [0, 1, 1, 1, 1, 2, 1]
    assert fills(r) == [(2.6, 1.0, 99, True)]


def test_a_quote_is_withdrawn_after_a_cancel_of_something_else():
    script = {
        1: lambda b, o: o.quote(0, 99.0, 1.0, np.nan, 0.0),
        2: lambda b, o: (o.cancel_tag(0, 7), o.quote(0, np.nan, 0.0, np.nan, 0.0)),
    }
    assert fills(run([BOOK, trade(2.5, -1, 98.5, 5)], script)) == []


def test_quotes_are_replaced_and_withdrawn():
    open_orders = []
    look = lambda b, o: open_orders.append(int(b.resting[0]))
    script = {
        1: lambda b, o: o.quote(0, 98.0, 1.0, 102.0, 1.0),
        2: lambda b, o: (look(b, o), o.quote(0, 98.5, 1.0, np.nan, 1.0)),
        3: lambda b, o: (look(b, o), o.quote(0, 98.5, 0.0, np.nan, 1.0)),
        4: look,
    }
    r = run([BOOK, trade(2.5, 1, 105, 9)], script)
    assert open_orders == [2, 1, 0] and len(r.fills) == 0


def test_a_replaced_quote_can_still_trade_while_the_new_one_travels():
    script = {1: lambda b, o: o.quote(0, 99.0, 1.0, np.nan, 0.0), 2: lambda b, o: o.quote(0, 98.0, 1.0, np.nan, 0.0)}
    events = [BOOK, trade(2.4, -1, 98.5, 1), trade(2.6, -1, 98.5, 1)]
    assert fills(run(events, script, latency="500ms")) == [(2.4, 1.0, 99, True)]


def test_we_see_the_market_and_our_fills_late():
    seen = []
    look = lambda b, o: seen.append((b.bid[0], b.qty[0]))
    events = [quote(0.5, 99, 10, 101, 5, delay=1.0), quote(1.7, 100, 10, 102, 5, delay=1.0)]
    script = {1: look, 2: lambda b, o: (look(b, o), o.market(0, 1.0)), 3: look, 4: look}
    r = run(events, script, latency=("0s", "1500ms"))
    np.testing.assert_equal(seen, [(np.nan, 0.0), (99, 0.0), (100, 0.0), (100, 1.0)])
    assert fills(r) == [(2.0, 1.0, 102, False)]  # the venue had moved on


def test_late_rows_are_seen_in_the_order_they_arrive():
    events = merge(quote(1.0, 1, 1, 2, 1, i=0, delay=5.0), quote(2.0, 3, 1, 4, 1, i=1))
    heard = []
    run([events], {}, wakes=({QUOTE: [0, 1]}, lambda e, b, o: heard.append((e.instrument, (b.now() - START) / S))))
    assert heard == [(1, 2.0), (0, 6.0)]


def test_on_data_hears_only_what_it_asked_for():
    heard = []
    custom = rows(9, at(3.5), [1], 0, 0.25, 7.0)
    wakes = {TRADE: [0], 9: [1], QUOTE: [1]}
    events = [BOOK, trade(1.5, 1, 101, 1), trade(2.5, 1, 101, 1, i=1), custom, quote(4.5, 1, 1, 2, 1, i=1)]
    run(events, {}, wakes=(wakes, lambda e, b, o: heard.append((e.instrument, e.kind, e.price))))
    assert heard == [(0, TRADE, 101.0), (1, 9, 0.25), (1, QUOTE, 2.0)]  # one call per update of the book


def test_a_stop_follows_the_mark():
    script = {1: lambda b, o: o.market(0, 2.0), 2: lambda b, o: o.stop(0, -2.0, 95.0)}
    moves = [quote(3.5, 94, 9, 97, 9), quote(4.5, 93, 9, 96, 9)]
    assert fills(run([BOOK, *moves], script))[1:] == [(4.5, -2.0, 93, False)]
    mark = marks(at(0.5, 5.5), [0, 0], [100.0, 90.0])
    assert fills(run([BOOK, *moves, mark], script))[1:] == [(5.5, -2.0, 93, False)]


class Maker(StatefulStrategy):
    def schedule(self):
        return Every("10s")

    def state(self, d):
        return given(trades=np.full(len(d.names), 0.0))

    def wakes(self, d):
        return {QUOTE: [0, 1], TRADE: [0]}

    def on_data(self, event, x, book, orders, state):
        i = event.instrument
        if event.kind == TRADE:
            state.trades[i] += 1
        else:
            lean = 0.5 * np.sign(book.qty[i])
            orders.quote(i, book.bid[i] - lean, 2.0, book.ask[i] - lean, 2.0)

    def on_fill(self, fill, x, book, orders, state):
        if abs(book.qty[fill.instrument]) > 5:
            orders.target(fill.instrument, 0.0)

    def decide(self, x, book, orders, state):
        if state.trades[0] > 100:
            orders.cancel_all(0)


def test_compiled_and_plain_python_agree():
    rng = np.random.default_rng(0)
    n = 3000
    time, i, mid = at(*np.sort(rng.uniform(0, 60, n))), rng.integers(0, 2, n), 100 + rng.integers(-4, 5, n) / 2
    size = lambda: rng.integers(1, 9, n).astype(float)
    side = rng.choice([-1, 1], n)
    book = quotes(time, i, mid - 0.5, size(), mid + 0.5, size(), time + S // 100)
    m = Market((X, Y), merge(book, trades(time, i, side, mid + side / 2, size())), {})
    terms: dict[str, Any] = {"latency": ("5ms", "5ms"), "queue": 2.0, "report": "1s"}
    run = lambda compiled: simulate(Maker(), m, "2024-01-01", "2024-01-01 00:01", compile=compiled, **terms)
    a, b = run(True), run(False)
    assert len(a.fills) > 100 and a.fidelity == "quotes"
    pd.testing.assert_frame_equal(a.fills, b.fills)
    pd.testing.assert_frame_equal(a.refused, b.refused)
    pd.testing.assert_series_equal(a.equity, b.equity)


def broken(**columns):
    good = merge(quote(1, 99, 1, 101, 1), trade(2, 1, 101, 1))
    return replace(good, **{k: np.asarray(v, getattr(good, k).dtype) for k, v in columns.items()})


@pytest.mark.parametrize(
    ("events", "why"),
    [
        (broken(price=[1.0]), "differ in length"),
        (broken(time=at(2, 1, 3), seen=at(5, 5, 5)), "row 1 is earlier"),
        (broken(time=at(1, 1, 3)), "row 2 was seen before it happened"),
        (broken(seen=at(9, 1, 2)), "row 1 was seen before the one before"),
        (broken(instrument=[0, 0, 2]), "row 2 is of an instrument"),
        (broken(instrument=[0, 0, -1]), "row 2 is of an instrument"),
        (broken(kind=[QUOTE, QUOTE, 40]), "row 2 has a kind"),
        (broken(side=[1, -1, 0]), "row 2 needs a side"),
        (broken(price=[1.0, np.nan, 1.0]), "row 1 has no valid price"),
        (broken(size=[1.0, -1.0, 1.0]), "row 1 has no valid price"),
        (broken(kind=[QUOTE, QUOTE, LEVEL]), "tell the same book twice"),
        (replace(broken(), by_seen=np.array([0, 1])), "differ in length"),
        (replace(broken(), by_seen=np.array([0, 1, 1])), "by_seen"),
        (replace(broken(), by_seen=np.array([7, 0, 1])), "by_seen"),
        (replace(broken(), by_seen=np.array([0, 2, 1])), "by_seen"),
    ],
)
def test_bad_events_raise(events, why):
    with pytest.raises(ValueError, match=why):
        run_events(events, {})


def random_events(rng, n=3000):
    time = np.sort(rng.integers(0, 90, n)) * S + START
    late = time + rng.integers(0, 20, n) * S
    mid, i = 100 + np.cumsum(rng.integers(-1, 2, n)), rng.integers(0, 2, n)
    book = quotes(time, i, mid - 1, rng.integers(1, 9, n), mid + 1, rng.integers(1, 9, n), seen=late)
    took = trades(time, i, rng.choice([-1, 1], n), mid + rng.integers(-2, 3, n), rng.integers(1, 5, n), seen=late)
    return merge(book, took)


def cut(events, *seconds):
    edges = [0, *np.searchsorted(events.time, at(*seconds)), len(events)]
    part = lambda a, b: rows(
        **{f: getattr(events, f)[a:b] for f in ("kind", "time", "instrument", "side", "price", "size", "seen")}
    )
    return [part(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def test_events_in_chunks_are_the_same_events():
    events = random_events(np.random.default_rng(1))

    class Quotes(Strategy):
        def on_data(self, event, x, book, orders):
            i = event.instrument
            orders.quote(i, book.bid[i], 2.0, book.ask[i], 2.0)

        def wakes(self, d):
            return {QUOTE: [0, 1], TRADE: [1]}

    run = lambda prices: simulate(Quotes(), Market((X, Y), prices, {}), "2024-01-01", "2024-01-01 00:02", latency="3s")
    whole = run(events)
    assert len(whole.fills) > 50
    for edges in [(30,), (30, 31, 32, 33, 60), (0, 45, 45, 95)]:
        pd.testing.assert_frame_equal(run(cut(events, *edges)).fills, whole.fills)


def test_chunks_must_follow_one_another():
    events = random_events(np.random.default_rng(2), 50)
    first, second = cut(events, 40)
    for chunks in ([second, first], [first, first]):
        with pytest.raises(ValueError, match="every chunk"):
            run_events(chunks, {})


def test_events_before_the_start_only_build_the_book():
    calls = []

    class Listener(Strategy):
        def on_data(self, event, x, book, orders):
            calls.append((book.now() - START, book.bid[0], book.bid[1]))

        def wakes(self, d):
            return {QUOTE: [0, 1]}

    events = quotes(at(1, 60, 70), [0, 1, 1], [99, 9, 8], 1, [101, 11, 11], 1)
    simulate(Listener(), Market((X, Y), events, {}), "2024-01-01 00:01", "2024-01-01 00:02", compile=False)
    assert calls == [(60 * S, 99.0, 9.0), (70 * S, 99.0, 8.0)]


def delays(*steps):
    """(second, delay) pairs: from that second on, what is sent takes this long."""
    return pd.Series([d for _, d in steps], pd.DatetimeIndex(at(*(t for t, _ in steps))))


def test_a_cancel_never_overtakes_its_order():
    way = delays((0, "5s"), (2.5, "1s"))
    script = {2: lambda b, o: o.limit(0, 1.0, 98), 3: lambda b, o: (o.cancel_all(0), o.market(1, 1.0))}
    events = [BOOK, quote(0.5, 9, 10, 11, 5, i=1), trade(8, -1, 97, 50)]
    # the order arrives at 7 and the cancel with it, not at 4; the other instrument does not wait
    assert fills(run(events, script, latency=way)) == [(4.0, 1.0, 11, False)]
    assert fills(run(events, {2: script[2]}, latency=way)) == [(8.0, 1.0, 98, True)]


def test_an_answer_never_overtakes_the_one_before():
    heard = []
    script = {2: lambda b, o: o.market(0, 1.0), 3: lambda b, o: o.market(0, 2.0), 9: lambda b, o: o.market(0, 1.0)}
    told = lambda fill, b, o: heard.append((fill.qty, (b.now() - START) / S))
    run([BOOK], script, on_fill=told, latency=("0s", delays((0, "5s"), (2.5, "1s"))))
    assert heard == [(1.0, 7.0), (2.0, 7.0), (1.0, 10.0)]


def test_a_delay_that_never_changes_is_a_constant():
    events = random_events(np.random.default_rng(3), 500)
    script = {k: lambda b, o, k=k: o.market(k % 2, 1.0 if k % 3 else -2.0) for k in range(1, 50)}
    constant = run_events(events, script, latency=("700ms", "300ms"))
    same = (delays((0, "700ms"), (9, "700ms")), delays((30, "300ms")))
    assert len(constant.fills) > 30
    pd.testing.assert_frame_equal(run_events(events, script, latency=same).fills, constant.fills)


@pytest.mark.parametrize("way", [delays(), delays((2, "1s"), (1, "1s")), delays((1, None)), "-1s"])
def test_impossible_delays_raise(way):
    with pytest.raises(ValueError, match="rising times"):
        run([BOOK], {}, latency=way)


def test_a_bug_in_the_engine_raises(monkeypatch):
    monkeypatch.setattr("qx.run._plain_loop", lambda *_: -2)
    with pytest.raises(RuntimeError, match="panicked"):
        run([BOOK], {})


def test_a_single_source_needs_no_merge():
    late = quotes(at(1, 2), [0, 1], [99, 9], [5, 5], [101, 11], [5, 5], seen=at(8, 3))
    script = {4: lambda b, o: o.market(1, 1.0), 9: lambda b, o: o.market(0, 1.0)}
    assert fills(run_events(late, script)) == [(4.0, 1.0, 11, False), (9.0, 1.0, 101, False)]
    assert len(run_events(trades(at(1), [0], [1], [100.0], [1.0]), {}).fills) == 0


def test_events_come_back_from_disk(tmp_path):
    events = merge(quote(1.0, 1, 1, 2, 1, delay=5.0), quote(2.0, 3, 1, 4, 1, i=1), marks(at(1.5), [1], [3.0]))
    events.save(tmp_path)
    again = Events.load(tmp_path)
    assert isinstance(again.price, np.memmap)
    np.testing.assert_equal(again.__dict__, events.__dict__)
    assert set(events.kind) == {QUOTE, MARK} and LEVEL not in events.kind


def test_a_stop_leaves_later_targets_right():
    events = [quote(0.5, 99, 50, 101, 50), quote(3.5, 95, 50, 97, 50)]
    script = {
        1: lambda b, o: o.market(0, 10.0),
        2: lambda b, o: o.stop(0, -10.0, 98.0),
        5: lambda b, o: o.target(0, 5.0),
    }
    r = run(events, script)
    assert fills(r) == [(1.0, 10.0, 101, False), (3.5, -10.0, 95, False), (5.0, 5.0, 97, False)]


def heard(events, script, **settings):
    """What the strategy hears of its orders: second, order, what."""
    news = []
    r = run(events, script, on_order=lambda n, b, o: news.append(((b.now() - START) / S, n.order, n.what)), **settings)
    return r, news


def test_a_turn_in_two_fills_ends_the_orders_of_the_old_side_only():
    events = [
        level(0.5, ASK, 101, 5),
        level(0.5, BID, 99, 1),  # the turn is flat after this level
        level(0.5, BID, 98, 5),
        level(4.5, ASK, 101, 0),
        level(4.5, ASK, 103, 5),
    ]
    steps = {
        1: lambda b, o: (o.market(0, 1.0), o.limit(0, -1.0, 110.0, reduce=True)),
        2: lambda b, o: (o.stop(0, 2.0, 102.5), o.market(0, -3.0)),
        3: lambda b, o: resting.append(b.resting[0]),
    }
    resting = []
    r = run([*events, level(5.5, BID, 98, 0), level(5.5, BID, 99, 0), level(5.5, BID, 102, 5)], steps)
    assert fills(r) == [(1.0, 1.0, 101, False), (2.0, -1.0, 99, False), (2.0, -2.0, 98, False), (5.5, 2.0, 103, False)]
    assert resting == [1]


def test_news_of_an_order_that_rests_and_is_cancelled():
    script = {1: lambda b, o: o.limit(0, 1.0, 99), 3: lambda b, o: o.cancel(0, 1)}
    _, news = heard([BOOK], script, latency=("100ms", "200ms"))
    assert news == [(1.3, 1, RESTING), (3.3, 1, ENDED)]


def test_news_of_orders_that_are_refused():
    script = {1: lambda b, o: (o.limit(0, 1.0, 101, post=True), o.limit(0, 1e-9, 99))}
    _, news = heard([BOOK], script, latency=("100ms", "200ms"))
    # what never leaves is known at once
    assert [(at, order, REFUSALS[what]) for at, order, what in news] == [(1.0, 2, "below lot"), (1.3, 1, "would take")]


def test_a_fill_is_no_news_but_what_it_leaves_is():
    events = [BOOK, trade(2, -1, 99, 11)]
    script = {1: lambda b, o: o.limit(0, 3.0, 99), 4: lambda b, o: o.cancel(0, 1)}
    r, news = heard(events, script)
    assert fills(r) == [(2.0, 1.0, 99, True)]
    assert news == [(1.0, 1, RESTING), (4.0, 1, ENDED)]


def test_an_amended_order_keeps_its_id_and_what_is_left_of_it():
    events = [BOOK, trade(2, -1, 99, 11), quote(4, 98, 1, 101, 5), trade(5, -1, 98, 50)]
    script = {1: lambda b, o: o.limit(0, 3.0, 99, 7), 3: lambda b, o: o.amend(0, 1, 98.4)}
    r, news = heard(events, script)
    assert fills(r) == [(2.0, 1.0, 99, True), (5.0, 2.0, 98, True)]
    assert set(r.fills.order) == {1} and set(r.fills.tag) == {7}
    assert news == [(1.0, 1, RESTING), (3.0, 1, RESTING)]


def test_an_amended_order_goes_to_the_end_of_the_queue():
    events = [level(0.5, BID, 99, 10), level(0.5, BID, 98, 4), level(0.5, ASK, 101, 5), trade(4, -1, 98, 5)]
    script = {1: lambda b, o: o.limit(0, 3.0, 99), 3: lambda b, o: o.amend(0, 1, 98)}
    r, _ = heard(events, script)
    assert fills(r) == [(4.0, 1.0, 98, True)]


def test_a_post_only_order_amended_to_where_it_would_take_ends():
    script = {1: lambda b, o: o.limit(0, 3.0, 99, post=True), 3: lambda b, o: o.amend(0, 1, 101)}
    r, news = heard([BOOK], script)
    assert len(r.fills) == 0
    assert [REFUSALS.get(what, what) for _, _, what in news] == [RESTING, "would take"]


@pytest.mark.parametrize("ask, ends", [(100, False), (99.5, True)])
def test_an_order_that_trades_while_its_amend_travels(ask, ends):
    """One of three trades, then the amend arrives: the other two move, or end where a post-only order would take."""
    events = [BOOK, trade(3.2, -1, 99, 11), quote(3.3, 98, 1, ask, 5), trade(5, -1, 98, 50)]
    script = {1: lambda b, o: o.limit(0, 3.0, 99, post=True), 3: lambda b, o: o.amend(0, 1, 99.5)}
    r, news = heard(events, script, latency="500ms")
    assert fills(r) == [(3.2, 1.0, 99, True)] + [(5.0, 2.0, 99.5, True)] * (not ends)
    assert [(at, REFUSALS.get(what, what)) for at, _, what in news] == [
        (1.5, RESTING),
        (3.5, "would take" if ends else RESTING),
    ]
    assert r.refused.qty.tolist() == [2.0] * ends


def test_amending_an_order_that_is_filled_does_nothing():
    events = [BOOK, trade(2, -1, 98, 50)]
    script = {1: lambda b, o: o.limit(0, 3.0, 99), 3: lambda b, o: o.amend(0, 1, 98)}
    r, news = heard(events, script)
    assert len(r.fills) == 1 and news == [(1.0, 1, RESTING)] and list(r.refused.why) == ["no such order"]


def test_the_depth_of_the_book_as_we_see_it():
    seen = {}
    look = lambda second, *asked: {second: lambda b, o: seen.setdefault(second, [depth(b, *a) for a in asked])}
    bids = [level(0.5, BID, price, size) for price, size in ((99, 1), (98, 2), (95, 4))]
    ask = quotes(at(0.5), [1], [99], [1], [101], [3])
    asked = look(1, (0, BID, 99), (0, BID, 95.5), (0, BID, 95), (0, ASK, 200), (1, ASK, 101), (1, ASK, 102))
    run([*bids, ask, level(2.5, BID, 98, 0)], asked | look(3, (0, BID, 95)))
    assert seen[3] == [5.0]
    # of a quote only the best is known
    np.testing.assert_array_equal(seen[1], [1.0, 3.0, 7.0, np.nan, 3.0, np.nan])
