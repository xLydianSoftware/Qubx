"""Every rule of the bar engine, with numbers checked by hand."""

from dataclasses import dataclass, replace
from typing import ClassVar

import numba
import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Cashflows, Instrument, Market, Panel, Strategy, Table, bars, simulate
from qx.schedule import Every

MIN = pd.Timedelta("1min").value
START = pd.Timestamp("2024-01-01").value
NO_FLOWS = Cashflows()
BTC = Instrument("X:BTC", tick=0.5, lot=0.1, taker=0.001, maker=0.0001)


def market(*rows, instrument=BTC, cashflows=NO_FLOWS):
    """One-minute bars from (open, high, low, close) rows; None is a minute without trading."""
    cells = np.array([r or (np.nan,) * 4 for r in rows], dtype=float)
    begin = START + MIN * np.arange(len(rows))
    names = (instrument.name,)
    columns = {c: Panel(cells[:, [j]], begin + MIN, names) for j, c in enumerate(("open", "high", "low", "close"))}
    px = Table("ohlc", columns, start=begin)
    return Market((instrument,), px, {"px": px}, cashflows)


def run(m, steps, on_fill=None, stop=None, report="1min", **settings):
    """`steps[k]` is called at the end of minute `k + 1` with (book, orders)."""

    class Scripted(Strategy):
        def data(self):
            return {"px": bars("1min")}

        def schedule(self):
            return Every("1min")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 60_000_000_000 - 1
            if k in steps:
                steps[k](book, orders)

    if on_fill:
        Scripted.on_fill = lambda self, fill, x, book, orders: on_fill(fill, book, orders)
    stop = stop or str(pd.Timestamp(m.prices.end[-1]))
    return simulate(Scripted(), m, "2024-01-01", stop, report=report, **settings, compile=False)


def fills(r):
    return [(int((f.time.value - START) // 1e9), f.qty, f.price) for f in r.fills.itertuples()]


FLAT = (100, 100, 100, 100)


def test_market_order_fills_at_the_next_open_or_the_last_close():
    m = market(FLAT, (101, 103, 101, 102))
    buy = {0: lambda b, o: o.market(0, 1.0)}
    assert fills(run(m, buy)) == [(60, 1.0, 101)]
    assert fills(run(m, buy, latency=None)) == [(60, 1.0, 100)]
    assert fills(run(m, buy, latency="1s")) == [(61, 1.0, 101)]


class Inside(Strategy):
    """Buys 10 minutes into the second of three hours, and writes down the mark every 10 minutes."""

    def schedule(self):
        return Every("10min")

    marks: ClassVar[list] = []

    def decide(self, x, book, orders):
        k = (book.now() - START) // (10 * 60_000_000_000) - 1
        Inside.marks.append(book.mark[0])
        if k == 6:
            orders.market(0, 1.0)


@pytest.mark.parametrize("latency", [None, "0s", "1s"])
def test_what_is_decided_inside_a_bar_knows_nothing_of_its_low_and_high(latency):
    cells = np.array([(100, 101, 99, 100), (100, 120, 90, 110), (110, 110, 110, 110)], dtype=float)
    end = START + 60 * MIN * np.arange(1, 4)
    columns = {c: Panel(cells[:, [j]], end, (BTC.name,)) for j, c in enumerate(("open", "high", "low", "close"))}
    px = Table("ohlc", columns, start=end - 60 * MIN)
    Inside.marks.clear()
    r = simulate(Inside(), Market((BTC,), px, {}), "2024-01-01", "2024-01-01 03:00", latency=latency, compile=False)
    assert fills(r) == [(7200, 1.0, 110)]  # the close, not the low that comes first in a bar that rises
    assert Inside.marks[5:12] == [100, 100, 100, 100, 100, 100, 110]


def days(rng, n=3000):
    """Daily bars of a random walk of 5-minute steps: whatever is done with them earns nothing on average."""
    path = 100 * np.exp(np.cumsum(rng.normal(0, 0.02 / np.sqrt(288), n * 288))).reshape(n, 288)
    opens = np.append(100, path[:-1, -1])
    cells = np.array([opens, np.maximum(opens, path.max(1)), np.minimum(opens, path.min(1)), path[:, -1]]).T
    end = START + 1440 * MIN * np.arange(1, n + 1)
    columns = {c: Panel(cells[:, [j]], end, ("X:W",)) for j, c in enumerate(("open", "high", "low", "close"))}
    px = Table("ohlc", columns, start=end - 1440 * MIN)
    return Market((Instrument("X:W", tick=1e-6, lot=1e-6, maker=0.0, taker=0.0),), px, {"px": px})


@dataclass(frozen=True)
class Hourly(Strategy):
    """Long for a day at a time, and at 10:00 it does something about its orders."""

    what: int  # 0: sets a stop, 1: cancels its stop, 2: cancels its take

    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        hour, p = (book.now() // 3_600_000_000_000) % 24, book.mark[0]
        if hour == 0:
            orders.cancel_all(0)
            orders.target(0, 1000 / p)
            if self.what:
                orders.stop(0, -1000 / p, p * 0.98, 1)
                orders.limit(0, -1000 / p, p * 1.02, 2, True)
        if hour == 10 and self.what == 0 and book.qty[0] > 0:
            orders.stop(0, -book.qty[0], p * 0.999)
        if hour == 10 and self.what:
            orders.cancel_tag(0, self.what)


@pytest.mark.parametrize("what", [0, 1, 2])
def test_orders_changed_inside_a_bar_earn_nothing_on_a_random_walk(what):
    m = days(np.random.default_rng(1))
    r = simulate(Hourly(what), m, "2024-01-01", str(pd.Timestamp(m.prices.end[-1])), report="1D", compile=False)
    gains = r.equity.diff().dropna().to_numpy().ravel()
    assert len(r.fills) > 3000
    assert abs(gains.mean() / gains.std() * np.sqrt(len(gains))) < 3


class Woken(Strategy):
    """No decisions: buys 1 at each row of its stream."""

    def wakes(self, d):
        return {"news": None}

    def on_data(self, event, x, book, orders):
        orders.market(0, 1.0)


def woken():
    m = market(FLAT, FLAT, FLAT, FLAT)
    news = Table("news", {"n": Panel(np.ones((2, 1)), START + MIN * np.array([1, 3]), (BTC.name,))})
    return replace(m, data={"px": m.prices, "news": news})


def test_costs_need_no_decisions():
    r = simulate(Woken(), woken(), "2024-01-01", "2024-01-01 00:04", spread_bps=100.0, compile=False)
    assert fills(r) == [(60, 1.0, 101), (180, 1.0, 101)]
    spread = Panel(np.array([[100.0], [200.0]]), START + MIN * np.array([1, 2]), (BTC.name,))
    r = simulate(Woken(), woken(), "2024-01-01", "2024-01-01 00:04", spread_bps=spread, compile=False)
    assert fills(r) == [(60, 1.0, 101), (180, 1.0, 102)]

    late = Panel(spread.values, spread.end + MIN, spread.instruments)
    r = simulate(Woken(), woken(), "2024-01-01", "2024-01-01 00:04", spread_bps=late, compile=False)
    assert fills(r) == [(180, 1.0, 102)] and list(r.refused.why) == ["no spread or impact"]


def test_signals_need_decisions():
    class Signalled(Woken):
        def signals(self, d):
            return given(side=d.px.close)

    with pytest.raises(ValueError, match="say in schedule"):
        simulate(Signalled(), woken(), "2024-01-01", "2024-01-01 00:04")


@dataclass(frozen=True)
class Allowed(Strategy):
    def schedule(self):
        return Every("1min")

    def signals(self, d):
        close = d.px.close
        up = close > 100
        return given(up=up, late=Panel(up[2:], close.end[2:], close.instruments))

    def decide(self, x, book, orders):
        if x.up[0] and not x.late[0]:
            orders.target(0, 1.0)
        elif x.late[0] & x.up[0]:
            orders.target(0, 2.0)


@pytest.mark.parametrize("compile", [True, False])
def test_true_and_false_reach_the_decision_as_such_and_unknown_is_false(compile):
    m = market(FLAT, *[(101, 101, 101, 101)] * 3)
    r = simulate(Allowed(), replace(m, data={"px": m.prices}), "2024-01-01", "2024-01-01 00:04", compile=compile)
    assert [(t, q) for t, q, _ in fills(r)] == [(120, 1.0), (180, 1.0)]


def test_resting_limit_fills_at_its_price_when_traded_through():
    buy = {0: lambda b, o: o.limit(0, 1.0, 99.0)}
    r = run(market(FLAT, (100, 100, 98, 99)), buy)
    assert fills(r) == [(100, 1.0, 99)]  # the bar fell, so its low is the second extreme
    assert r.fills.maker[0] and r.fills.fee[0] == pytest.approx(-99 * 0.0001)
    assert fills(run(market(FLAT, (100, 100, 99, 99)), buy)) == []  # touched, not traded through


def test_marketable_limit_takes_the_price_and_not_its_limit():
    r = run(market(FLAT, (100, 101, 99, 100)), {0: lambda b, o: o.limit(0, 1.0, 105.0)})
    assert fills(r) == [(60, 1.0, 100)]
    assert not r.fills.maker[0]


@pytest.mark.parametrize("between", [(), (None,)])
def test_a_resting_limit_that_the_open_gaps_through_fills_at_the_open(between):
    m = market(FLAT, *between, (90, 96, 89, 95))
    r = run(m, {0: lambda b, o: o.limit(0, 1.0, 95.0)})
    assert fills(r) == [(60 + 60 * len(between), 1.0, 90)]  # nobody traded at 95 before
    assert r.fills.maker[0]
    r = run(market(FLAT, *between, (110, 111, 99, 100)), {0: lambda b, o: o.limit(0, -1.0, 105.0)})
    assert fills(r) == [(60 + 60 * len(between), -1.0, 110)]


def test_stop_fills_at_its_price_on_a_path_and_at_the_price_after_a_jump():
    steps = {0: lambda b, o: o.market(0, 1.0), 1: lambda b, o: o.stop(0, -1.0, 97.0)}
    path = market(FLAT, FLAT, (100, 100, 95, 96))
    assert fills(run(path, steps))[1] == (160, -1.0, 97)
    jump = market(FLAT, FLAT, (94, 95, 93, 94))
    assert fills(run(jump, steps))[1] == (120, -1.0, 94)


def test_stop_beyond_the_market_on_arrival_sells_at_the_market():
    steps = {0: lambda b, o: o.market(0, 1.0), 1: lambda b, o: o.stop(0, -1.0, 105.0)}
    r = run(market(FLAT, FLAT, (100, 100, 98, 99)), steps, latency="21s")
    assert fills(r)[1] == (180, -1.0, 99)  # it arrives inside a bar, so it meets the close


def test_reduce_orders_never_open_and_die_when_flat():
    m = market(FLAT, FLAT, FLAT, (100, 110, 90, 100), (100, 110, 90, 100))
    steps = {
        0: lambda b, o: o.market(0, 1.0),
        1: lambda b, o: (o.limit(0, -5.0, 105.0, reduce=True), o.stop(0, -5.0, 85.0), o.market(0, -1.0)),
        2: lambda b, o: resting.append(b.resting[0]),
    }
    resting = []
    r = run(m, steps)
    assert fills(r) == [(60, 1.0, 100), (120, -1.0, 100)]
    assert resting == [0]


def test_reduce_order_is_cut_to_the_position():
    m = market(FLAT, FLAT, (100, 110, 100, 110))
    steps = {0: lambda b, o: o.market(0, 1.0), 1: lambda b, o: o.limit(0, -5.0, 105.0, reduce=True)}
    assert fills(run(m, steps))[1] == (160, -1.0, 105)


def test_a_position_that_turns_ends_the_orders_that_reduced_it_and_keeps_those_of_the_new_side():
    m = market(FLAT, FLAT, FLAT, FLAT, (100, 110, 100, 110))
    steps = {
        0: lambda b, o: (o.market(0, 1.0), o.limit(0, -1.0, 105.0, reduce=True)),
        1: lambda b, o: (o.market(0, -2.0), o.limit(0, 1.0, 95.0, reduce=True)),
        2: lambda b, o: (resting.append(b.resting[0]), o.market(0, 2.0)),
        3: lambda b, o: resting.append(b.resting[0]),
    }
    resting = []
    assert fills(run(m, steps)) == [(60, 1.0, 100), (120, -2.0, 100), (180, 2.0, 100)]
    assert resting == [1, 0]


def test_a_cancel_or_an_amend_that_finds_no_order_is_told():
    steps = {
        0: lambda b, o: (o.limit(0, 1.0, 90.0), o.limit(0, 1.0, 100.0)),
        1: lambda b, o: (o.cancel(0, 1), o.cancel(0, 2), o.amend(0, 7, 95.0), o.cancel_all(0), o.cancel_tag(0, 3)),
    }
    r = run(market(FLAT, FLAT, FLAT), steps)
    assert len(r.fills) == 1  # the second one, so that its cancel comes too late
    assert r.refused.tag.tolist() == [2, 7] and set(r.refused.why) == {"no such order"}
    np.testing.assert_array_equal(r.refused.price, [np.nan, 95.0])


def test_target_counts_orders_on_the_way():
    m = market(FLAT, FLAT, FLAT, FLAT, FLAT)
    aim = lambda b, o: o.target(0, 3.0)  # noqa: E731
    assert fills(run(m, {0: aim, 1: aim, 2: aim}, latency="90s")) == [(180, 3.0, 100)]


def test_funding_is_paid_by_longs_on_the_mark():
    flow = Cashflows(np.array([START + 2 * MIN]), np.array([0]), np.array([0.01]))
    m = market(FLAT, (100, 110, 100, 110), (120, 120, 120, 120), cashflows=flow)
    r = run(m, {0: lambda b, o: o.market(0, 2.0)})
    assert r.cells.funding.iloc[:, 0].sum() == pytest.approx(-0.01 * 2 * 110)  # the close, before the next open


def test_funding_inside_a_bar_is_paid_on_its_open():
    flow = Cashflows(np.array([START + MIN + MIN // 2]), np.array([0]), np.array([0.01]))
    m = market(FLAT, (100, 130, 80, 110), (120, 120, 120, 120), cashflows=flow)
    r = run(m, {0: lambda b, o: o.market(0, 2.0)})
    assert r.cells.funding.iloc[:, 0].sum() == pytest.approx(-0.01 * 2 * 100)  # not on the low of 80, met before


def test_flows_and_bars_that_do_not_fit_raise():
    flow = Cashflows(np.array([START + MIN]), np.array([3]), np.array([0.01]))
    with pytest.raises(ValueError, match="instrument the market does not have"):
        run(market(FLAT, FLAT, cashflows=flow), {})
    m = market(FLAT, FLAT)
    with pytest.raises(ValueError, match="not 2 times x 2 instruments"):
        run(replace(m, instruments=(BTC, BTC)), {})


def test_a_round_trip_without_price_pnl_still_pays_its_fees():
    steps = {0: lambda b, o: o.market(0, 1.0), 1: lambda b, o: o.market(0, -1.0)}
    r = run(market(FLAT, FLAT, FLAT, FLAT), steps)
    assert r.equity.iloc[-1] == pytest.approx(100_000 - 2 * 100 * 0.001)


def test_nothing_happens_after_the_stop():
    m = market(FLAT, FLAT, FLAT)
    assert fills(run(m, {1: lambda b, o: o.market(0, 1.0)}, latency="1s", stop="2024-01-01 00:02")) == []


def test_answers_take_their_time():
    seen = []
    m = market(FLAT, FLAT, FLAT, FLAT)
    steps = {0: lambda b, o: o.market(0, 1.0), 1: lambda b, o: seen.append((b.qty[0], b.resting[0]))}
    steps[2] = lambda b, o: seen.append((b.qty[0], b.resting[0]))
    r = run(m, steps, latency=("0s", "90s"))
    assert fills(r) == [(60, 1.0, 100)]
    assert seen == [(0.0, 1), (1.0, 0)]


def test_cancels_travel_as_long_as_orders():
    m = market(FLAT, FLAT, (100, 100, 90, 95), (100, 100, 90, 95))
    steps = {0: lambda b, o: o.limit(0, 1.0, 97.0, 7), 1: lambda b, o: o.cancel_tag(0, 7)}
    assert fills(run(m, steps, latency="0s")) == []
    assert fills(run(m, steps, latency="50s")) == [(160, 1.0, 97)]


def test_an_unknown_instrument_raises():
    with pytest.raises(IndexError, match="does not exist"):
        run(market(FLAT, FLAT), {0: lambda b, o: o.market(5, 1.0)})


def test_a_report_shows_the_close_and_not_the_next_open():
    r = run(market(FLAT, (101, 103, 101, 102), (110, 110, 110, 110)), {0: lambda b, o: o.market(0, 1.0)})
    assert list(r.cells.qty.iloc[:, 0]) == [0.0, 1.0, 1.0]
    np.testing.assert_allclose(r.equity, np.array([100_000, 100_001, 100_009]) - np.array([0, 1, 1]) * 101 * 0.001)


def test_an_order_without_a_number_is_refused():
    r = run(market(FLAT, FLAT), {0: lambda b, o: (o.market(0, np.nan), o.limit(0, 1.0, np.nan))})
    assert list(r.refused.why) == ["invalid quantity", "invalid price"]
    assert np.isfinite(r.equity).all()


def test_spread_is_paid_by_takers_and_never_beyond_a_limit():
    m = market(FLAT, FLAT)
    r = run(m, {0: lambda b, o: (o.market(0, 1.0), o.limit(0, 1.0, 100.5))}, spread_bps=100.0)
    assert list(r.fills.price) == [101.0, 100.5]
    assert r.cells.slippage.iloc[:, 0].sum() == pytest.approx(-1.5)


def test_an_inverse_contract_earns_coin():
    perp = Instrument("X:BTC", tick=0.5, lot=1.0, multiplier=10.0, inverse=True, taker=0.0, maker=0.0002)
    m = market(FLAT, (100, 125, 100, 125), (125, 125, 125, 125), instrument=perp)
    r = run(m, {0: lambda b, o: o.market(0, 100.0)}, capital=1000.0)
    assert r.equity.iloc[-1] == pytest.approx(1000 + 1000 * (1 / 100 - 1 / 125))


def test_orders_sent_from_on_fill_are_not_nested():
    m = market(FLAT, FLAT, FLAT)
    seen = []

    def flip(fill, book, orders):
        seen.append((fill.qty, book.qty[0]))
        if len(seen) < 3:
            orders.market(0, -2 * fill.qty)

    run(m, {0: lambda b, o: o.market(0, 1.0)}, on_fill=flip)
    assert seen == [(1.0, 1.0), (-2.0, -1.0), (4.0, 3.0)]


@dataclass(frozen=True)
class TwoBuys(Strategy):
    """Sizes whose sum in floats is not a whole number of lots, then flat."""

    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        k = (book.now() - START) // 60_000_000_000 - 1
        if k == 0:
            orders.market(0, 0.2)
            orders.market(0, 0.5)
        else:
            orders.target(0, 0.0)


def test_a_flat_position_has_nothing_left_to_close():
    end = START + MIN * np.arange(1, 5)
    flat = Panel(np.full((4, 1), 100.0), end, ("X:A",))
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), flat), start=end - MIN)
    market = Market((Instrument("X:A", 0.01, 0.1, taker=0.0005, maker=0.0002),), px, {})
    result = simulate(TwoBuys(), market, "2024-01-01", pd.Timestamp(end[-1]), latency=None)
    assert len(result.fills) == 3
    assert len(result.refused) == 0


@dataclass(frozen=True)
class OneOfTwo(Strategy):
    """Bids on both instruments; the first fill cancels the other bid."""

    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        k = (book.now() - START) // 60_000_000_000 - 1
        if k == 0:
            orders.limit(0, 1.0, 95.0)
            orders.limit(1, 1.0, 95.0)

    def on_fill(self, fill, x, book, orders):
        orders.cancel_all(1 - fill.instrument)


@pytest.mark.parametrize(("latency", "fills"), [(None, 1), ("0s", 2)])
def test_a_cancel_saves_an_order_filled_at_the_same_time_only_when_orders_act_at_once(latency, fills):
    end = START + MIN * np.arange(1, 4)
    falls = Panel(np.array([[100.0, 100.0], [90.0, 90.0], [90.0, 90.0]]), end, ("X:A", "X:B"))
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), falls), start=end - MIN)
    market = Market(
        (
            Instrument("X:A", 0.01, 0.1, taker=0.0005, maker=0.0002),
            Instrument("X:B", 0.01, 0.1, taker=0.0005, maker=0.0002),
        ),
        px,
        {},
    )
    result = simulate(OneOfTwo(), market, "2024-01-01", pd.Timestamp(end[-1]), latency=latency)
    assert len(result.fills) == fills


def two_coins() -> Market:
    end = START + MIN * np.arange(1, 4)
    price = Panel(np.full((3, 2), 100.0), end, ("X:A", "X:B"))
    px = Table("ohlc", {c: price for c in ("open", "high", "low", "close")}, start=end - MIN)
    return Market(
        tuple(Instrument(n, 0.01, 0.1, taker=0.0005, maker=0.0002) for n in price.instruments), px, {"px": px}
    )


def buy_both(book, orders):
    orders.market(0, 1.0)
    orders.market(1, 1.0)


@pytest.mark.parametrize("cost", ["spread_bps", "impact_bps"])
def test_each_instrument_has_costs_of_its_own(cost):
    # by name, so the order of the columns does not matter; the impact of 100 traded is 10 times the number
    bps = np.array([[200.0, 100.0]]) / (10.0 if cost == "impact_bps" else 1.0)
    r = run(two_coins(), {0: buy_both}, **{cost: Panel(bps, np.array([START]), ("X:B", "X:A"))})
    assert dict(zip(r.fills.instrument, r.fills.price, strict=True)) == pytest.approx({"X:A": 101.0, "X:B": 102.0})


@pytest.mark.parametrize("cost", ["spread_bps", "impact_bps"])
def test_no_order_takes_at_an_unknown_cost(cost):
    unknown = Panel(np.array([[1.0, np.nan]]), np.array([START]), ("X:A", "X:B"))
    steps = {0: lambda b, o: (buy_both(b, o), o.limit(1, 1.0, 105.0))}
    r = run(two_coins(), steps, **{cost: unknown})
    assert list(r.fills.instrument) == ["X:A"]
    assert list(r.refused.instrument) == ["X:B", "X:B"] and set(r.refused.why) == {"no spread or impact"}
    assert np.isfinite(r.equity).all()


def test_a_stop_that_is_reached_on_arrival_leaves_later_targets_right():
    m = market(*[(100, 100, 100, 100)] * 8)
    steps = {0: lambda b, o: o.market(0, 10.0), 2: lambda b, o: o.stop(0, -10.0, 101.0), 4: lambda b, o: o.target(0, 5)}
    r = run(m, steps)
    assert fills(r) == [(60, 10.0, 100), (180, -10.0, 100), (300, 5.0, 100)] and not len(r.refused)


def test_a_strategy_with_signals_hears_nothing_before_its_first_decision():
    heard = []

    class Early(Woken):
        def schedule(self):
            return Every("2min")

        def signals(self, d):
            return given(close=d.px.close)

        def decide(self, x, book, orders):
            heard.append(("decide", x.close[0]))

        def on_data(self, event, x, book, orders):
            heard.append((event.row, x.close[0]))

    m = market(*[(price,) * 4 for price in (100, 101, 102, 103)])
    news = Table("news", {"n": Panel(np.ones((4, 1)), m.prices.end, (BTC.name,))})
    m = replace(m, data={"px": m.prices, "news": news})
    simulate(Early(), m, "2024-01-01", "2024-01-01 00:04", compile=False)
    assert heard == [("decide", 101.0), (2, 101.0), (3, 101.0), ("decide", 103.0)]


@pytest.mark.parametrize("mark", [lambda f: f, numba.njit])
def test_reading_outside_an_array_raises(mark):
    class Beyond(Strategy):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            return given(close=d.px.close)

        @mark
        def decide(self, x, book, orders):
            orders.market(0, x.close[len(x.close)])

    with pytest.raises(IndexError, match="out of bounds"):
        simulate(Beyond(), market(FLAT, FLAT), "2024-01-01", "2024-01-01 00:02")


@numba.njit
def the_next(close, k):
    return close[k + 1]


@numba.njit
def through_another(close, k):
    return the_next(close, k)


def test_a_helper_that_reads_outside_an_array_raises():
    class Beyond(Strategy):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            return given(close=d.px.close)

        def decide(self, x, book, orders):
            orders.market(0, through_another(x.close, len(x.close) - 1))

    with pytest.raises(IndexError, match="out of bounds"):
        simulate(Beyond(), market(FLAT, FLAT), "2024-01-01", "2024-01-01 00:02")


@pytest.mark.parametrize("rows", [2, 3])
def test_an_array_that_lost_its_times_is_an_error(rows):
    class Lost(Strategy):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            # a row per bar, or per decision
            return given(up=np.where(d.px.close > 0, 1.0, 0.0)[:rows])

        def decide(self, x, book, orders):
            pass

    with pytest.raises(ValueError, match="'up' is an array with a row for each"):
        simulate(Lost(), market(FLAT, FLAT, FLAT), "2024-01-01", "2024-01-01 00:02")
