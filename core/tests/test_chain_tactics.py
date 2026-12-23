"""Hedges, ladders and prices of the position in chains, by hand."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from qx import Frames, Instrument, Market, Panel, Table, chains, simulate
from qx.audit import audit
from qx.chains import (
    FixedLeverage,
    after,
    costs,
    entry_by,
    exchanges,
    exit_by,
    funding,
    hedge,
    iff,
    ladder,
    market,
    position,
    ta,
    take,
    when,
)

DAY = 86400 * 10**9
START = pd.Timestamp("2024-01-01").value
NAMES = ("X:AUSDT", "X:BUSDT", "X:CUSDT")
U = exchanges.perps("X", bars="1d")
A, B, C = (U[name.partition(":")[2]] for name in NAMES)
PAYS = costs(U.fees(maker=0.0, taker=0.0) + funding())
words: Any = chains


def days(close, low=None, high=None, names=NAMES):
    """Daily bars of A, B and C that open at the close before."""
    close = np.asarray(close, float)
    end = START + DAY * np.arange(1, len(close) + 1)
    opened = np.vstack([close[0], close[:-1]])
    lows = np.minimum(opened, close) if low is None else np.minimum(low, np.minimum(opened, close))
    highs = np.maximum(opened, close) if high is None else np.maximum(high, np.maximum(opened, close))
    prices = dict(open=opened, high=highs, low=lows, close=close, volume=np.full(close.shape, 1e6))
    px = Table("ohlc", {k: Panel(v, end, names) for k, v in prices.items()}, start=end - DAY)
    some = tuple(Instrument(n, 0.01, 1e-6, maker=0.0, taker=0.0, quote="USDT") for n in names)
    return Market(some, px, {"ohlc_1D": px})


def run(chain, m, compiled=False):
    stop = str(np.datetime64(int(m.bars.end[-1]), "ns"))
    result = simulate(chain, m, "2024-01-01", stop, capital=1000.0, impact_bps=None, compile=compiled)
    assert not len(result.refused), result.refused
    found = audit(chain, m, "2024-01-02", stop, times=10)
    assert found.empty, found
    return result


def deals(result, name):
    """(days since the start, quantity, price, tag) of each fill."""
    of = result.fills[result.fills.instrument == f"X:{name}USDT"]
    day = [int((t.value - START) // DAY) for t in of.time]
    return list(zip(day, of.qty.round(4).tolist(), of.price.round(4).tolist(), of.tag.astype(str), strict=True))


def random_days(seed=1, rows=60):
    r = np.random.default_rng(seed).normal(0, 0.03, (rows, 3))
    close = 100 * np.exp(np.cumsum(r, axis=0))
    return days(close, close * 0.96, close * 1.04)


def test_days_until_a_date():
    events = pd.DataFrame({"symbol": ["AUSDT", "AUSDT", "BUSDT"], "day": ["2024-01-02", "2024-01-05", "2024-01-01"]})
    m = days(np.full((6, 3), 100.0))
    seen = chains.chain.Reading(m)(U.days_until(events, on="day"))
    assert isinstance(seen, Panel)
    np.testing.assert_array_equal(seen.values[:, 0], [1, 0, 2, 1, 0, np.nan])
    np.testing.assert_array_equal(seen.values[:, 1], [0, *[np.nan] * 5])
    assert np.isnan(seen.values[:, 2]).all()


def test_a_short_of_an_event_is_hedged_until_it_is_closed():
    events = pd.DataFrame({"symbol": ["AUSDT", "BUSDT"], "entry": ["2024-01-02"] * 2, "exit": ["2024-01-06"] * 2})
    short = U.days_until(events, on="entry") == 0
    over = U.days_until(events, on="exit") == 0
    chain = (
        U
        >> entry_by(market(iff(short, -1) * FixedLeverage(0.1, hold_qty=True)))
        >> hedge(C, ratio=0.5)
        >> exit_by(when(over) | when(U.close >= 1.3 * position.open_price))
        >> PAYS
    )
    # B rises by more than 30% over its open at the end of day 4
    a, b, c = [100.0] * 8, [50, 50, 50, 66, 66, 66, 66, 66], [200, 200, 200, 200, 200, 200, 200, 200]
    r = run(chain, days(np.column_stack([a, b, c])))
    assert deals(r, "A") == [(2, -1.0, 100.0, "ENTRY"), (6, 1.0, 100.0, "EXIT")]
    assert deals(r, "B") == [(2, -2.0, 50.0, "ENTRY"), (4, 2.0, 66.0, "EXIT")]
    # half of 200, at 200 apiece, the other way; half of it goes with B
    assert deals(r, "C") == [(2, 0.5, 200.0, "HEDGE"), (4, -0.25, 200.0, "HEDGE"), (6, -0.25, 200.0, "HEDGE")]
    assert "Hedges:" in str(chain) and "position.open_price" in str(chain)


def test_a_ratio_that_changes_is_of_what_is_held_now():
    ratio = iff(C.close > 100, 1.0, 0.0)
    chain = U >> entry_by(market(iff(U.symbol == "AUSDT", 1) * FixedLeverage(0.1, hold_qty=True))) >> hedge(C, ratio)
    c = [100, 100, 125, 125, 100, 100]
    m = days(np.column_stack([[100, 100, 100, 200, 200, 200], [1.0] * 6, c]))
    # held: one A, worth 100 and then 200, against 0.8 and then 1.6 of C
    assert [d[:2] for d in deals(run(chain >> PAYS, m), "C")] == [(3, -0.8), (4, -0.8), (5, 1.6)]
    equity = U >> entry_by(market(iff(U.symbol == "AUSDT", 1) * FixedLeverage(0.1, hold_qty=True)))
    equity = equity >> hedge(C, ratio=0.5, per="equity") >> PAYS
    assert deals(run(equity, m), "C")[0] == (1, -5.0, 100.0, "HEDGE")


@pytest.mark.parametrize("strict", [False, True])
def test_a_price_of_the_position_can_be_met_exactly(strict):
    level = 1.25 * position.open_price
    chain = U >> entry_by(market(iff(U.close == 100, 1) * FixedLeverage(0.1, hold_qty=True)))
    chain = chain >> exit_by(when(U.close > level if strict else U.close >= level)) >> PAYS
    r = run(chain, days(np.column_stack([[100, 100, 125, 126, 126]] * 3)))
    assert [d[0] for d in deals(r, "A")] == [1, 4 if strict else 3]


def test_a_ladder_by_hand():
    first = ladder(U.symbol == "AUSDT", size=0.1, first_below=0.1, adds=[(-0.1, 1.0), (-0.2, 2.0)])
    chain = U >> entry_by(first) >> exit_by(take([1.1 * position.avg_price, 1.05 * position.avg_price]) | after("5d"))
    close = np.column_stack([[100, 100, 95, 95, 95, 95, 95]] * 3)
    low, high = close.copy(), close.copy()
    low[2], low[3], high[4] = 89.0, 80.0, 95.0
    r = run(chain >> PAYS, days(close, low, high))
    # the bid rests at 90 and fills on the third day; its add 10% below at 81 on the fourth; then the average is
    # 85.26, and the take 5% over it, 89.53, is under the open of the fifth, which takes it at that open
    unit = 100.0
    q, more = unit / 90, unit / 81
    found = deals(r, "A")[:3]
    assert [d[3] for d in found] == ["FIRST", "ADD1", "TAKE"]
    assert [d[0] for d in found] == [2, 3, 4]
    assert [d[1] for d in found] == pytest.approx([q, more, -(q + more)], abs=1e-4)
    assert [d[2] for d in found[:2]] == [90, 81]
    assert deals(r, "B") == deals(r, "C") == []


def test_free_places_go_to_the_highest_rank():
    low = np.full((6, 3), 100.0)
    low[2:4] = 80
    buy = ladder(U.close > 0, size=0.1, first_below=0.1)
    ranks = iff(U.symbol == "BUSDT", 2, iff(U.symbol == "CUSDT", 1))
    for most, who in ((1, "B"), (2, "BC"), (3, "ABC")):
        chain = U >> entry_by(buy, max_entries=most, rank_by=ranks) >> exit_by(after("30d")) >> PAYS
        r = run(chain, days(np.full((6, 3), 100.0), low))
        assert "".join(sorted({n[2] for n in r.fills.instrument})) == who


def test_parts_are_sold_and_the_adds_shrink():
    low = np.full((9, 3), 100.0)
    low[1], low[6] = 89.0, 70.0
    buy = ladder(U.symbol == "AUSDT", size=0.1, first_below=0.1, adds=[(-0.1, 1.0)])
    chain = U >> entry_by(buy) >> exit_by(after("2d", part=0.5) | after("7d")) >> PAYS
    q, more = 100 / 90, 100 / 81
    found = deals(run(chain, days(np.full((9, 3), 100.0), low)), "A")
    assert [(d[0], d[3]) for d in found] == [(1, "FIRST"), (3, "EXIT"), (6, "ADD1"), (8, "EXIT")]
    left = q / 2 + more / 2
    assert [d[1] for d in found] == pytest.approx([q, -q / 2, more / 2, -left], abs=1e-3)


def test_compiled_is_the_same():
    c = U.close
    atr = ta.atr(U.ohlc(), 5, "rma")
    dip = ladder(c < c.lag("1d"), size=0.1, first_below=0.5 * atr / c, adds=[(-0.03, 1.0)], compound=True)
    ladders = U >> entry_by(dip, max_entries=2, rank_by=atr / c)
    ladders = ladders >> exit_by(take(c + 0.5 * atr) | after("2d", part=0.3) | after("10d")) >> PAYS
    side = iff(c > c.lag("3d"), 1, -1)
    hedged = U >> entry_by(market(side * FixedLeverage(0.2, hold_qty=True))) >> hedge(C)
    hedged = hedged >> exit_by(after("4d") | when(c >= 1.02 * position.avg_price)) >> PAYS
    for chain in (ladders, hedged):
        plain, fast = (run(chain, random_days(), compiled).fills for compiled in (False, True))
        assert len(plain) > 10
        pd.testing.assert_frame_equal(plain, fast)


def test_what_does_not_go_together_is_said():
    buy, long = ladder(U.close > 1, 0.1, 0.1), market(1.0 * FixedLeverage(1.0))
    for write, what in (
        (lambda: U >> entry_by(long) >> exit_by(take(U.close)), "go with entry_by.ladder"),
        (lambda: U >> entry_by(buy) >> hedge(C), "not with a ladder"),
        (lambda: U >> entry_by(long) >> hedge(U), "takes one instrument"),
        (lambda: position.age, "it has: open_price, avg_price"),
        (lambda: words.ta.macd, "it has: atr"),
        (lambda: ladder(U.close > 1, 0.1, 0.1, adds=[(0.1, 1.0)]), "below the first price"),
    ):
        with pytest.raises((AttributeError, TypeError, ValueError), match=what):
            write()


def test_a_day_of_stocks_is_a_session():
    dates = pd.bdate_range("2024-01-02", "2024-02-09").difference([pd.Timestamp("2024-01-15")])
    close = 100.0 + np.arange(len(dates))
    frame = pd.DataFrame({"time": dates, "instrument": "NASDAQ:S", "open": close, "high": close + 1, "low": close - 1})
    frame = frame.assign(close=close, volume=1e6)
    stocks = exchanges.stocks("NASDAQ", "XNAS", prices="mine:daily", tick_size=0.01, lot_size=1.0)[["S"]]
    start = stocks.close == 102 + stocks.close.count("1d") - 1
    chain = stocks >> entry_by(market(iff(start, 1) * FixedLeverage(0.5))) >> exit_by(after("10d"))
    chain = chain >> costs(stocks.fees(maker=0.0, taker=0.0))
    r = chain.run(impact=None, sources={"mine": Frames({"daily": frame}, "1D")}).simulate("2024-01-04", "2024-02-08")
    # decided after the third session, bought at the fourth's open, sold at the open of the one after ten more
    assert r.fills.price.tolist() == [103.0, 113.0]
