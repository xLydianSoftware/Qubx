"""What an account may hold and when the venue closes it, with numbers checked by hand."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from qx import Cashflows, Instrument, Market, Strategy, simulate
from qx.events import marks, merge, quotes
from qx.orders import LIQUIDATED
from qx.schedule import Every
from test_bars import market
from test_bars import run as run_bars

S = 1_000_000_000
START = pd.Timestamp("2024-01-01").value
TIERS = ((0.0, 0.05), (1000.0, 0.1))
X = Instrument("X:A", tick=0.5, lot=1.0, taker=0.0, tiers=TIERS, liquidation=0.01, maker=0.0002)
Y = replace(X, name="X:B")


def at(*seconds):
    return START + np.array(seconds) * S


def run(script, prices, capital, instruments=(X, Y), on_fill=None, flows=Cashflows(), **settings):  # noqa: B008
    """Both trade at 99 to 101 all the time; `prices` are (second, instrument, mark)."""

    class Scripted(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            if k + 1 in script:
                script[k + 1](book, orders)

    if on_fill:
        Scripted.on_fill = lambda self, fill, x, book, orders: on_fill(fill, book)
    seconds, i, price = zip((0, 0, 100.0), (0, 1, 100.0), *prices, strict=True)
    book = quotes(at(0, 0), [0, 1], 99, 1e6, 101, 1e6)
    m = Market(instruments, merge(book, marks(at(*seconds), i, price)), {}, flows)
    return simulate(
        Scripted(), m, "2024-01-01", "2024-01-01 00:01", capital=capital, report="1s", **settings, compile=False
    )


def closed(r):
    f = r.fills[r.fills.order == LIQUIDATED]
    return [((t.value - START) / S, name, qty, price) for t, name, qty, price in f.iloc[:, :4].itertuples(index=False)]


def test_an_account_is_closed_when_its_equity_falls_below_the_margin():
    # 100 + 10 * (price - 101) < 0.05 * 10 * price, so below 95.79
    r = run({1: lambda b, o: (o.market(0, 10.0), o.limit(0, 5.0, 90.0))}, [(3, 0, 96.0), (5, 0, 95.5)], 100.0)
    assert closed(r) == [(5.0, "X:A", -10.0, 95.5)]
    assert r.equity.iloc[-1] == pytest.approx(100 - 55 - 0.01 * 955)
    assert r.cells.qty.iloc[-1, 0] == 0


def test_its_orders_are_cancelled():
    resting = []
    script = {
        1: lambda b, o: (o.market(0, 10.0), o.limit(0, 5.0, 90.0), o.limit(1, 5.0, 90.0)),
        2: lambda b, o: resting.append((b.resting[0], b.resting[1])),
        6: lambda b, o: resting.append((b.resting[0], b.resting[1])),
    }
    run(script, [(5, 0, 95.0)], 100.0)
    assert resting == [(1, 1), (0, 0)]


def test_a_larger_position_needs_a_larger_share():
    # 20 at 100 need 5% of the first 1,000 and 10% of the second: 150
    buy = {1: lambda b, o: o.market(0, 20.0)}
    assert len(closed(run(buy, [(3, 0, 100.0)], 171.0))) == 0
    assert len(closed(run(buy, [(3, 0, 100.0)], 169.0))) == 1


def test_accounts_stand_for_themselves():
    apart = (replace(X, account="a"), replace(Y, account="b"))
    buy = {1: lambda b, o: (o.market(0, 10.0), o.market(1, 10.0))}
    r = run(buy, [(3, 0, 95.0), (3, 1, 95.0)], {"a": 100.0, "b": 1000.0}, apart)
    assert closed(r) == [(3.0, "X:A", -10.0, 95.0)]
    assert r.cells.qty.iloc[-1, 1] == 10.0


def test_gains_of_one_position_carry_another():
    pair = {1: lambda b, o: (o.market(0, 10.0), o.market(1, -10.0))}
    # 20 lost on the spread, 80 to 100 needed: Y falls first and pays for X
    r = run(pair, [(3, 1, 90.0), (4, 0, 90.0), (5, 1, 80.0), (6, 0, 80.0)], 200.0)
    assert closed(r) == []
    # alone, X at 90 leaves 200 - 110 - 10 = 80 of the 95 needed
    assert closed(run(pair, [(4, 0, 90.0)], 200.0)) == [(4.0, "X:A", -10.0, 90.0), (4.0, "X:B", 10.0, 100.0)]


def test_a_new_position_counts_at_the_price_of_now():
    # a round trip loses 20, and 10 at 101 marked at 100 lose 10: the 50 needed take 80 of capital
    script = {1: lambda b, o: o.market(0, 10.0), 4: lambda b, o: o.market(0, -10.0), 7: lambda b, o: o.market(0, 10.0)}
    prices = [(3, 0, 105.0), (5, 0, 90.0), (6, 0, 100.0)]
    assert closed(run(script, prices, 81.0)) == []
    assert closed(run(script, prices, 79.0)) == [(7.0, "X:A", -10.0, 100.0)]


def test_we_hear_of_it_later():
    heard = []
    script = {1: lambda b, o: o.market(0, 10.0), 6: lambda b, o: heard.append(b.qty[0])}
    told = lambda fill, book: heard.append((fill.order, (book.now() - START) / S))
    run(script, [(5, 0, 95.0)], 100.0, on_fill=told, latency=("0s", "2s"))
    assert heard[1:] == [10.0, (LIQUIDATED, 7.0)]


def test_a_coin_account():
    # 1 + 1000 / 101 - 1000 / price < 0.05 * 1000 / price, so below 96.28
    coin = (replace(X, inverse=True, tiers=((0.0, 0.05),)), Y)
    r = run({1: lambda b, o: o.market(0, 1000.0)}, [(3, 0, 96.5), (5, 0, 96.0)], 1.0, coin)
    assert closed(r) == [(5.0, "X:A", -1000.0, 96.0)]


def test_funding_can_be_the_last_straw():
    # 61 - 10 is one more than the 50 needed; funding takes 2
    flows = Cashflows(at(4), np.array([0]), np.array([0.002]))
    assert closed(run({1: lambda b, o: o.market(0, 10.0)}, [(3, 0, 100.0)], 61.0, flows=flows)) == [
        (4.0, "X:A", -10.0, 100.0)
    ]


def test_bars_reach_the_margin_at_their_low():
    # 100 + 10 * (price - 100) < 0.05 * 10 * price, so below 94.74
    m = market((100, 100, 100, 100), (100, 100, 95, 99), (99, 99, 94, 98), instrument=X)
    r = run_bars(m, {0: lambda b, o: o.market(0, 10.0)}, capital=100.0)
    assert [(f.order, f.qty, f.price) for f in r.fills.itertuples()][1:] == [(LIQUIDATED, -10.0, 94.0)]
    without = replace(m, instruments=(replace(X, tiers=()),))
    assert len(run_bars(without, {0: lambda b, o: o.market(0, 10.0)}, capital=100.0).fills) == 1


FREE = (replace(X, tiers=()), replace(Y, tiers=()))


def refusals(r):
    return [((x.time.value - START) / S, x.instrument, x.qty, x.why) for x in r.refused.itertuples()]


def test_no_more_than_the_leverage():
    # 2 times 1,000, at a mark of 100: 20 fit, and 20 bought at 101 leave 1,960 of room
    script = {1: lambda b, o: o.market(0, 20.0), 3: lambda b, o: o.market(1, 1.0), 5: lambda b, o: o.market(0, -5.0)}
    script[7] = lambda b, o: o.market(1, -4.0)
    r = run(script, [], 1000.0, FREE, leverage=2.0)
    assert refusals(r) == [(3.0, "X:B", 1.0, "beyond the leverage")]
    assert list(r.fills.qty) == [20.0, -5.0, -4.0]
    assert len(run({1: lambda b, o: o.market(0, 21.0)}, [], 1000.0, FREE, leverage=2.0).fills) == 0
    assert len(run({1: lambda b, o: o.market(0, 9999.0)}, [], 1000.0, FREE).fills) == 1


def test_resting_orders_count_on_their_worse_side():
    script = {
        1: lambda b, o: (o.limit(0, 6.0, 90.0), o.limit(0, -8.0, 110.0), o.limit(1, 3.0, 90.0)),
        3: lambda b, o: o.cancel_all(0),
        4: lambda b, o: o.limit(1, 10.0, 90.0),
    }
    r = run(script, [], 1000.0, FREE, leverage=1.0)
    assert refusals(r) == [(1.0, "X:B", 3.0, "beyond the leverage")]
    assert r.cells.qty.iloc[-1].tolist() == [0, 0]


def test_a_position_can_always_be_reduced_but_not_turned():
    # 10 at 101 of 200: at 82 the equity is 10, and 820 are far beyond twice of it
    script = {
        1: lambda b, o: o.market(0, 10.0),
        4: lambda b, o: (o.market(0, -11.0), o.market(0, -4.0), o.limit(0, -6.0, 99.0, reduce=True)),
    }
    r = run(script, [(3, 0, 82.0)], 200.0, FREE, leverage=6.0)
    assert refusals(r) == [(4.0, "X:A", -11.0, "beyond the leverage")]
    assert r.cells.qty.iloc[-1, 0] == 0


def test_without_equity_nothing_opens():
    script = {
        1: lambda b, o: (o.market(0, 10.0), o.limit(1, 1.0, 98.0), o.limit(0, -10.0, 120.0)),
        5: lambda b, o: (o.market(1, 1.0), o.market(0, -5.0)),
    }
    r = run(script, [(3, 0, 80.0)], 100.0, FREE)
    # with 5 left, the sale of 10 that rests at 120 would turn the position
    assert refusals(r) == [
        (3.0, "X:B", 1.0, "no equity"),
        (5.0, "X:B", 1.0, "no equity"),
        (5.0, "X:A", -10.0, "no equity"),
    ]
    assert list(r.fills.qty) == [10.0, -5.0]


def test_leverage_by_account():
    apart = (replace(FREE[0], account="a"), replace(FREE[1], account="b"))
    buy = {1: lambda b, o: (o.market(0, 20.0), o.market(1, 20.0))}
    r = run(buy, [], {"a": 1000.0, "b": 1000.0}, apart, leverage={"a": 1.0})
    assert refusals(r) == [(1.0, "X:A", 20.0, "beyond the leverage")]
    with pytest.raises(ValueError, match="setting for c"):
        run(buy, [], {"a": 1000.0, "b": 1000.0}, apart, leverage={"c": 1.0})


def test_leverage_on_bars_counts_the_last_price():
    # after the bar at 50 the ten are worth 500 of an equity of 500, so nothing more fits
    m = market((100,) * 4, (100,) * 4, (50,) * 4, (50,) * 4, (50,) * 4, instrument=FREE[0])
    script = {0: lambda b, o: o.market(0, 10.0), 2: lambda b, o: o.market(0, 1.0), 3: lambda b, o: o.market(0, -5.0)}
    r = run_bars(m, script, capital=1000.0, leverage=1.0)
    assert list(r.fills.qty) == [10.0, -5.0] and list(r.refused.why) == ["beyond the leverage"]


def test_each_venue_has_its_own_latency():
    venues = (FREE[0], replace(FREE[1], name="Y:B"))
    heard = []
    r = run(
        {1: lambda b, o: (o.market(0, 1.0), o.market(1, 1.0)), 2: lambda b, o: o.market(1, 2.0)},
        [], 1000.0, venues, on_fill=lambda f, b: heard.append((f.instrument, f.qty, (b.now() - START) / S)),
        latency={"X": ("3s", "1s"), "Y": "500ms"},
    )  # fmt: skip
    assert [(t.value - START) / S for t in r.fills.time] == [1.5, 2.5, 4.0]
    assert heard == [(1, 1.0, 1.5), (1, 2.0, 2.5), (0, 1.0, 5.0)]
    with pytest.raises(ValueError, match="no latency for Y"):
        run({}, [], 1000.0, venues, latency={"X": "1s"})
