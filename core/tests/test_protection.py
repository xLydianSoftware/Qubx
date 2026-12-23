"""A venue withdraws the quotes of an account that trade too much at once. Numbers are counted by hand."""

import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Limits, Market, Panel, Protection, Strategy, Table, simulate
from qx.events import merge, quotes, trades
from qx.schedule import Every

START = pd.Timestamp("2024-01-01").value
S = 1_000_000_000
THREE = tuple(Instrument(f"X:{name}", tick=1.0, lot=1.0, taker=0.0005, maker=0.0002) for name in "ABC")
STOOD = quotes(np.full(3, START), np.arange(3), 99.0, 50.0, 101.0, 50.0)


def sold(second, i, size=1.0):
    """Someone sells below our bids at 98."""
    return trades([START + round(second * S)], [i], [-1], [97.0], [size])


def run(events, first, script=None, instruments=THREE, capital=1e5, **settings):
    """Bids 98 for `first` on all three at second 1, then does what `script[second](book, orders)` says."""
    seen = {}

    def bid(b, o):
        for i in range(3):
            o.quote(i, 98.0, first, np.nan, 0.0)

    script = {1: bid} | (script or {})

    class Quoter(Strategy):
        def schedule(self):
            return Every("1s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // 1_000_000_000 - 1
            seen[k + 1] = (book.resting.tolist(), book.quotes_left.tolist())
            if k + 1 in script:
                script[k + 1](book, orders)

    market = Market(instruments, merge(STOOD, *events), {})
    r = simulate(Quoter(), market, "2024-01-01", "2024-01-01 00:00:20", capital=capital, **settings, compile=False)
    traded = list(zip((r.fills.time.astype(int) - START) / S, r.fills.instrument.str[2:], r.fills.qty, strict=True))
    refused = list(
        zip((r.refused.time.astype(int) - START) // S, r.refused.instrument.str[2:], r.refused.why, strict=True)
    )
    return traded, refused, seen


BURST = [sold(2.5, 0), sold(2.6, 1), sold(2.7, 2)]


def test_the_quotes_that_did_not_trade_yet_are_withdrawn():
    assert len(run(BURST, 1.0)[0]) == 3
    traded, _, seen = run(BURST, 1.0, protection=Protection(2.0, within="1s", frozen="3s"))
    assert traded == [(2.5, "A", 1.0), (2.6, "B", 1.0)]
    assert seen[2] == ([1, 1, 1], [np.inf])
    assert seen[3] == ([0, 0, 0], [0.0])
    assert seen[5][1] == [0.0] and seen[6][1] == [np.inf]


def test_trades_further_apart_do_not_count_together():
    apart = [sold(2.5, 0), sold(3.6, 1), sold(4.7, 2)]
    assert len(run(apart, 1.0, protection=Protection(2.0, within="1s"))[0]) == 3


def test_no_quote_is_taken_until_the_time_is_over():
    again = lambda b, o: o.quote(2, 98.0, 1.0, np.nan, 0.0)
    order = lambda b, o: o.limit(1, 1.0, 98.0)
    late = [sold(4.5, 1), sold(5.5, 2), sold(7.5, 2)]
    script = {3: again, 4: order, 6: again}
    traded, refused, _ = run(BURST + late, 1.0, script, protection=Protection(2.0, frozen="3s"))
    assert refused == [(3, "C", "frozen by the protection")]
    # an order that is no quote is taken, and rests through it
    assert traded[2:] == [(4.5, "B", 1.0), (7.5, "C", 1.0)]


def test_we_hear_of_it_with_the_trade():
    seen = run(BURST, 1.0, latency=("0s", "2s"), protection=Protection(2.0, frozen="3s"))[2]
    assert [seen[k][1][0] for k in (3, 4, 5, 6)] == [np.inf, np.inf, 0.0, np.inf]


def test_it_is_the_account_that_is_protected():
    instruments = tuple(
        Instrument(i.name, tick=1.0, lot=1.0, account=a, taker=0.0005, maker=0.0002)
        for i, a in zip(THREE, "aab", strict=True)
    )
    capital = {"a": 1e5, "b": 1e5}
    settings = {"instruments": instruments, "capital": capital}
    traded, _, seen = run([BURST[0], BURST[2]], 1.0, protection=Protection(1.0, frozen="9s"), **settings)
    assert traded == [(2.5, "A", 1.0), (2.7, "C", 1.0)]
    traded, _, seen = run([BURST[0], BURST[2]], 1.0, protection={"a": Protection(1.0, frozen="9s")}, **settings)
    assert seen[3] == ([0, 0, 0], [0.0, np.inf])


def test_with_message_limits_the_allowance_comes_back_after_it():
    limits = Limits(orders=(9, 9), quotes=(5, 1))
    seen = run(BURST, 1.0, limits=limits, protection=Protection(2.0, frozen="3s"))[2]
    assert [seen[k][1][0] for k in (2, 3, 6)] == [3, 0, 5]


def test_what_makes_no_sense_raises():
    with pytest.raises(ValueError, match="positive"):
        Protection(0.0)
    end = START + 60 * S * np.arange(1, 4)
    flat = Panel(np.full((3, 3), 100.0), end, tuple(i.name for i in THREE))
    bars = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), flat), start=end - 60 * S)

    with pytest.raises(ValueError, match="needs events"):
        simulate(Strategy(), Market(THREE, bars, {}), "2024-01-01", "2024-01-01 00:02", protection=Protection(1.0))
