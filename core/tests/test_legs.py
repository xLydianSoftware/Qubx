from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from cross_maker import CrossMaker, made_up
from qx import Instrument, Market, Strategy, simulate
from qx.events import merge, quotes, trades
from qx.legs import unhedged
from qx.schedule import Every

START = pd.Timestamp("2024-01-01").value
MS = 1_000_000
A = Instrument("A:X", tick=1.0, lot=1.0, account="a", taker=0.0005, maker=0.0002)
B = Instrument("B:X", tick=1.0, lot=1.0, account="b", taker=0.0005, maker=0.0002)


def at(*milliseconds):
    return START + np.array(milliseconds) * MS


def test_the_time_open_is_the_way_back_and_the_way_there():
    class Leg(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            if k == 0:
                orders.limit(0, 10.0, 99.0)

        def on_fill(self, fill, x, book, orders):
            if fill.instrument == 0:
                orders.market(1, -fill.qty)

    # 3 trade at 2,000 ms and 7 at 2,050; the hedges arrive 20 + 30 ms after each, the first as the second leg opens
    events = merge(
        quotes(at(0, 0), [0, 1], [99, 98], [2, 50], [101, 102], [50, 50]),
        trades(at(2000, 2040, 5000), [0, 0, 0], [-1, -1, -1], [99, 99, 99], [5, 4, 9]),
    )
    r = simulate(
        Leg(), Market((A, B), events, {}), "2024-01-01", "2024-01-01 00:00:10",
        capital={"a": 1e4, "b": 1e4}, latency={"A": ("10ms", "20ms"), "B": ("30ms", "5ms")},
        compile=False,
    )  # fmt: skip
    open_ = unhedged(r, {"A:X": 1.0, "B:X": 1.0})
    assert list(open_.start) == [pd.Timestamp(t) for t in at(2000, 5000)]
    assert list(open_.seconds) == pytest.approx([0.090, 0.050])
    assert list(open_.largest) == [7.0, 3.0]  # 3, then 7 with the next 4, then 4 once the first hedge is there
    assert list(open_.coin_seconds) == pytest.approx([3 * 0.04 + 7 * 0.01 + 4 * 0.04, 3 * 0.05])
    assert list(unhedged(r, {"A:X": 1.0, "B:X": 1.0}, tolerance=3.0).seconds) == pytest.approx([0.050])


def test_a_leg_that_is_never_hedged_is_open_to_the_end():
    class Lone(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            if k == 3:
                orders.market(0, -2.0)

    events = quotes(at(0, 0), [0, 1], 99, 50, 101, 50)
    run = lambda s: simulate(s, Market((A, B), events, {}), "2024-01-01", "2024-01-01 00:00:10", {"a": 1e4, "b": 1e4})
    open_ = unhedged(run(Lone()), {"A:X": 0.5, "B:X": 1.0})
    assert (open_.seconds[0], open_.largest[0], open_.coin_seconds[0]) == (6.0, -1.0, 6.0)
    Lone.schedule = lambda self: Every("1min")
    assert len(unhedged(run(Lone()), {"A:X": 1.0, "B:X": 1.0})) == 0


def test_the_example_is_hedged_one_way_back_and_one_there():
    m = made_up(seconds=600)
    maker = CrossMaker(pairs=(("SLOW:ETH", "FAST:ETH"),))
    settings: dict[str, Any] = {
        "capital": {"fast": 2e4, "slow": 2e4},
        "latency": {"FAST": ("5ms", "5ms"), "SLOW": ("60ms", "60ms")},
    }
    r = simulate(maker, m, "2026-01-05", "2026-01-05 00:10", **settings)
    open_ = unhedged(r, {"FAST:ETH": 1.0, "SLOW:ETH": 1.0}, tolerance=0.0101)
    assert len(open_) > 50
    assert open_.seconds.median() == pytest.approx(0.065)
    # refused on the other venue for want of money, the leg stays open and the report says so
    poor = replace(maker, size=50_000.0, limit=100_000.0)
    r = simulate(poor, m, "2026-01-05", "2026-01-05 00:10", leverage={"fast": 0.1}, **settings)
    assert (r.refused.why == "beyond the leverage").any()
    assert unhedged(r, {"FAST:ETH": 1.0, "SLOW:ETH": 1.0}, tolerance=0.0101).seconds.max() > 100
