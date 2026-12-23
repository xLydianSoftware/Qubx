"""Who may be opened, and what becomes of a position whose instrument leaves: hand-checked, and the same live."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, Panel, Strategy, Table, bars, simulate
from qx.orders import LEFT
from qx.schedule import Every

MIN = 60 * 10**9
START = pd.Timestamp("2024-01-01").value
NAMES = ("X:A", "X:B")
A = 0


def market(minutes=9, out=(3, 9)):
    """Flat at 100. A is no member in the rows of `out`, B always is."""
    end = START + MIN * np.arange(1, minutes + 1)
    price = Panel(np.full((minutes, 2), 100.0), end, NAMES)
    member = np.ones((minutes, 2), bool)
    member[slice(*out), A] = False
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), price), start=end - MIN)
    coins = tuple(Instrument(name, tick=0.5, lot=0.1, maker=0.0, taker=0.0) for name in NAMES)
    return Market(coins, px, {"px": px, "who": Table("who", {"in_it": Panel(member, end, NAMES)})})


@dataclass(frozen=True)
class Scripted(Strategy):
    how: str

    def data(self):
        return {"px": bars("1min")}

    def schedule(self):
        return Every("1min")

    def members(self, d):
        return d.who.in_it

    def leaves(self):
        return self.how


def run(how, steps, m=None, compile=False, **settings):
    """`steps[k]` is called at the end of minute `k` with (book, orders)."""

    class Steps(Scripted):
        def decide(self, x, book, orders):
            k = (book.now() - START) // MIN
            if k in steps:
                steps[k](book, orders)

    m = m or market()
    stop = str(pd.Timestamp(m.prices.end[-1]))
    return simulate(Steps(how), m, "2024-01-01", stop, compile=compile, **settings)


def fills(r):
    return [(int((f.time.value - START) // MIN), f.qty) for f in r.fills.itertuples() if f.instrument == "X:A"]


def refused(r):
    return [(int((f.time.value - START) // MIN), f.why) for f in r.refused.itertuples()]


BUY = {1: lambda b, o: o.target(A, 5.0)}


def test_close_closes_at_the_decision_that_sees_it_leave():
    r = run("close", BUY)
    assert fills(r) == [(1, 5.0), (4, -5.0)]
    assert r.fills.tag.tolist() == [0, LEFT]
    assert refused(r) == []  # it had no order to cancel


def test_wait_and_change_leave_a_position_alone():
    assert fills(run("wait", BUY)) == fills(run("change", BUY)) == [(1, 5.0)]


@pytest.mark.parametrize(
    ("wish", "wait", "change"),
    [
        (5.0, [], []),  # what it has
        (3.0, [(5, -2.0)], [(5, -5.0)]),
        (0.0, [(5, -5.0)], [(5, -5.0)]),
        (-4.0, [(5, -5.0)], [(5, -5.0)]),  # closed and not turned
        (8.0, [], [(5, -5.0)]),
    ],
)
def test_a_wish_for_what_has_left(wish, wait, change):
    steps = BUY | {5: lambda b, o: o.target(A, wish)}
    for how, then in (("wait", wait), ("change", change)):
        r = run(how, steps)
        assert fills(r) == [(1, 5.0), *then]
        assert refused(r) == ([(5, "not in the universe")] if (how, wish) == ("wait", 8.0) else [])


@pytest.mark.parametrize("how", ["close", "wait", "change"])
def test_who_is_no_member_is_not_opened(how):
    steps = {
        4: lambda b, o: o.market(A, 1.0),
        5: lambda b, o: o.limit(A, 1.0, 101.0),
        6: lambda b, o: o.target(A, -2.0),
        7: lambda b, o: o.target(1, 2.0),
    }
    r = run(how, steps)
    assert fills(r) == [] and len(r.fills) == 1
    assert refused(r) == [(k, "not in the universe") for k in (4, 5, 6)]


def test_a_market_order_that_would_turn_it_only_closes_it():
    r = run("wait", BUY | {5: lambda b, o: o.market(A, -9.0)})
    assert fills(r) == [(1, 5.0), (5, -5.0)]


def test_who_is_back_is_a_member_like_any_other():
    m = market(out=(3, 5))
    assert fills(run("wait", BUY | {7: lambda b, o: o.target(A, 8.0)}, m)) == [(1, 5.0), (7, 3.0)]


@pytest.mark.parametrize(("how", "left"), [("close", 0), ("wait", 1), ("change", 1)])
def test_an_entry_that_rests_ends_and_a_stop_stays(how, left):
    seen = []

    def rest(book, orders):
        orders.limit(A, 1.0, 90.0)
        orders.stop(A, -5.0, 80.0)

    steps = BUY | {
        2: rest,
        3: lambda b, o: seen.append(int(b.resting[A])),
        7: lambda b, o: seen.append(int(b.resting[A])),
    }
    assert refused(run(how, steps)) == []
    assert seen == [2, left]


def test_an_entry_that_fills_on_its_way_out_is_closed_too():
    """Bought by an order that was sent while it was a member, and arrives later."""
    r = run("close", {3: lambda b, o: o.market(A, 2.0)}, latency="80s")
    assert sum(qty for _, qty in fills(r)) == 0 and len(fills(r)) == 2


@pytest.mark.parametrize("how", ["close", "wait", "change"])
def test_compiled_does_the_same(how):
    @dataclass(frozen=True)
    class Turns(Scripted):
        def signals(self, d):
            side = np.sign(np.random.default_rng(2).normal(size=d.px.close.shape))
            return given(want=d.px.close.like(np.round(3 * side)))

        def decide(self, x, book, orders):
            for i in range(len(book.qty)):
                orders.target(i, x.want[i])

    m = market(60, (20, 40))
    a, b = (simulate(Turns(how), m, "2024-01-01", "2024-01-01 01:00", compile=c) for c in (True, False))
    pd.testing.assert_frame_equal(a.fills, b.fills)
    pd.testing.assert_frame_equal(a.refused, b.refused)
    out = a.fills[(a.fills.instrument == "X:A") & a.fills.time.between("2024-01-01 00:22", "2024-01-01 00:39")]
    assert len(out) <= 1


def test_members_are_true_or_false_and_policies_have_names():
    class Numbers(Scripted):
        def members(self, d):
            return d.px.close

        def decide(self, x, book, orders):
            pass

    with pytest.raises(TypeError, match="True and False"):
        simulate(Numbers("wait"), market(), "2024-01-01", "2024-01-01 00:05")
    with pytest.raises(ValueError, match="'later'; it can be close, wait, change"):
        run("later", {})
