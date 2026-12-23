"""How many messages an account may send, with numbers counted by hand."""

import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Limits, Market, Strategy, simulate
from qx.events import merge, quotes, trades
from qx.schedule import Every

START = pd.Timestamp("2024-01-01").value
S = 1_000_000_000
FOUR = tuple(Instrument(f"X:{name}", tick=1.0, lot=1.0, taker=0.0005, maker=0.0002) for name in "ABCD")
STOOD = quotes(np.full(4, START), np.arange(4), 99.0, 50.0, 101.0, 50.0)


def run(script, limits, events=STOOD, instruments=FOUR, capital=1e5, **settings):
    """`script[second](book, orders)` is called at that second."""

    class Scripted(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            if k + 1 in script:
                script[k + 1](book, orders)

    market = Market(instruments, events, {})
    return simulate(
        Scripted(),
        market,
        "2024-01-01",
        "2024-01-01 00:00:20",
        capital=capital,
        limits=limits,
        **settings,
        compile=False,
    )


def refused(r):
    return [((x.time.value - START) // S, x.instrument[2:], x.why) for x in r.refused.itertuples()]


def buy(*which):
    return lambda b, o: [o.market(i, 1.0) for i in which]


def test_orders_beyond_the_allowance_are_refused_until_it_fills_up():
    left = []
    look = lambda b, o: left.append(b.orders_left[0])
    # two at once, one more every two seconds
    r = run({1: buy(0, 1, 2), 2: buy(3), 3: buy(3, 3), 4: look, 5: look, 9: look}, Limits(orders=(2, 0.5)))
    assert refused(r) == [(1, "C", "too many messages"), (2, "D", "too many messages"), (3, "D", "too many messages")]
    assert r.fills.qty.sum() == 3
    assert left == [0, 1, 2]


def test_a_cancel_always_goes_and_uses_up_the_allowance():
    script = {
        1: lambda b, o: o.limit(0, 1.0, 98.0),
        2: lambda b, o: (o.cancel_all(0), o.market(1, 1.0)),
    }
    events = merge(STOOD, trades([START + 3 * S], [0], [-1], [97.0], [9.0]))
    r = run(script, Limits(orders=(1, 1)), events)
    assert len(r.fills) == 0
    assert refused(r) == [(2, "B", "too many messages")]


def test_a_quote_that_is_refused_leaves_the_old_one_standing():
    quote = lambda price: lambda b, o: o.quote(0, price, 1.0, np.nan, 0.0)
    withdraw = lambda b, o: o.quote(0, np.nan, 0.0, np.nan, 0.0)
    fall = trades([START + 3 * S], [0], [-1], [97.0], [9.0])
    limits = Limits(orders=(9, 9), quotes=(1, 0.1), batch=4)
    r = run({1: quote(98.0), 2: quote(95.0)}, limits, merge(STOOD, fall))
    assert refused(r) == [(2, "A", "too many messages")]
    assert list(r.fills.price) == [98.0]  # it wanted to be at 95 by then
    assert len(run({1: quote(98.0), 2: withdraw}, limits, merge(STOOD, fall)).fills) == 0


def test_quotes_travel_in_messages_and_what_does_not_change_costs_nothing():
    left = []

    def all_four(away):
        def write(b, o):
            left.append(b.quotes_left[0])
            for i in range(4):
                o.quote(i, 99.0 - away, 1.0, 101.0 + away, 1.0)

        return write

    # three instruments a message: four instruments take two messages, of the three there are
    script = {1: all_four(1), 2: all_four(1), 3: all_four(2)}
    r = run(script, Limits(orders=(1, 1), quotes=(3, 0.01), batch=3))
    assert left == [9, 3, 3]
    assert refused(r) == [(3, "D", "too many messages")] * 2


def test_without_quote_messages_each_side_is_an_order():
    two = lambda b, o: [o.quote(i, 98.0, 1.0, 102.0, 1.0) for i in range(2)]
    r = run({1: two}, Limits(orders=(3, 1)))
    assert refused(r) == [(1, "B", "too many messages")]


def test_limits_are_per_account():
    instruments = tuple(
        Instrument(i.name, tick=1.0, lot=1.0, account=a, taker=0.0005, maker=0.0002)
        for i, a in zip(FOUR, "aabb", strict=True)
    )
    capital = {"a": 1e5, "b": 1e5}
    r = run({1: buy(0, 1, 2, 3)}, {"a": Limits(orders=(1, 1))}, instruments=instruments, capital=capital)
    assert refused(r) == [(1, "B", "too many messages")]
    with pytest.raises(ValueError, match="no capital"):
        run({}, {"c": Limits(orders=(1, 1))})
    with pytest.raises(ValueError, match="positive"):
        Limits(orders=(0, 1))
