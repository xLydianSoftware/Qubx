import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, Panel, Strategy, Table, bars, simulate
from qx.schedule import Every


class Nothing(NamedTuple):
    pass


class Waits(NamedTuple):
    qty: float
    resting: float


def market(rows: int, n: int, every: str = "1min", seed: int = 0) -> Market:
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(every).value
    end = pd.Timestamp("2024-01-01").value + step * np.arange(1, rows + 1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (rows, n)), axis=0))
    open_ = np.vstack([np.full(n, 100.0), close[:-1]])
    wick = np.abs(rng.normal(0, 5e-4, (rows, n)))
    names = tuple(f"X:C{i}" for i in range(n))
    columns = {
        "open": open_, "high": np.maximum(open_, close) * (1 + wick),
        "low": np.minimum(open_, close) * (1 - wick), "close": close,
    }  # fmt: skip
    px = Table("ohlc", {k: Panel(v, end, names) for k, v in columns.items()}, start=end - step)
    return Market(tuple(Instrument(x, 0.01, 0.001, taker=0.0005, maker=0.0002) for x in names), px, {"px": px})


@dataclass(frozen=True)
class Cross(Strategy):
    fast: int = 30
    slow: int = 240

    def data(self):
        return {"px": bars("1min")}

    def schedule(self):
        return Every("1min")

    def signals(self, d):
        ema = lambda span: d.px.close.like(d.px.close.frame().ewm(span=span, adjust=False).mean().to_numpy())
        return given(side=d.px.close.like(np.where(ema(self.fast) > ema(self.slow), 1.0, -1.0)))

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            if book.qty[i] * x.side[i] <= 0:
                orders.target(i, x.side[i] * 1000.0 / book.mark[i])


def test_compiled_and_plain_python_agree():
    m = market(2000, 3)
    a, b = (simulate(Cross(), m, "2024-01-01", "2024-01-02 09:20", compile=c) for c in (True, False))
    assert len(a.fills) > 20
    pd.testing.assert_frame_equal(a.fills, b.fills)
    pd.testing.assert_series_equal(a.equity, b.equity)


def test_a_parameter_may_be_called_like_an_order_method():
    @dataclass(frozen=True)
    class Named(Strategy):
        target: float = 5.0
        stop: float = 0.1

        def schedule(self):
            return Every("1h")

        def decide(self, x, book, orders):
            orders.target(0, self.target)
            orders.stop(0, -self.target, book.mark[0] * (1 - self.stop))

    r = simulate(Named(), market(200, 1), "2024-01-01", "2024-01-01 03:00")
    assert list(r.fills.qty) == [5.0]


def test_equity_is_the_sum_of_its_parts():
    m = market(3000, 3)
    r = simulate(Cross(), m, "2024-01-01", "2024-01-03", report="1h", spread_bps=1.0)
    np.testing.assert_allclose(r.equity, 100_000 + r.pnl().sum(axis=1).cumsum(), rtol=1e-12)


@dataclass(frozen=True)
class Bid(Strategy):
    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        if book.now() == 1_704_067_260 * 10**9:  # the first
            orders.limit(0, 1.0, 50.0)


def test_nothing_happens_after_the_end():
    end = pd.Timestamp("2024-01-01").value + pd.Timedelta("1min").value * np.arange(1, 5)
    fell = Panel(np.array([[100.0], [100.0], [100.0], [40.0]]), end, ("X:A",))
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), fell), start=end - pd.Timedelta("1min").value)
    m = Market((Instrument("X:A", 0.01, 0.001, taker=0.0005, maker=0.0002),), px, {})
    fills = lambda stop: len(simulate(Bid(), m, "2024-01-01", stop, report="1min").fills)
    assert fills("2024-01-01 00:03") == 0
    assert fills("2024-01-01 00:04") == 1


@pytest.mark.parametrize("rows", [144_000])
def test_speed(rows):
    m = market(rows, 10)
    simulate(Cross(), m, "2024-01-01", "2024-01-02")
    t = time.perf_counter()
    r = simulate(Cross(), m, "2024-01-01", "2024-04-10")
    print(f"\n{rows * 10:,} bars, {len(r.fills)} fills in {time.perf_counter() - t:.3f} s")


def test_a_target_on_its_way_is_not_sent_again():
    class Holds(Strategy[Nothing]):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            return Nothing()

        def shows(self, x, book) -> Waits:
            return Waits(book.qty[0], book.resting[0])

        def decide(self, x, book, orders):
            orders.target(0, 2.0)

    r = simulate(Holds(), market(20, 1), "2024-01-01", "2024-01-01 00:10", latency="150s")
    assert r.fills.qty.tolist() == [2.0]
    assert r.shown.resting.tolist()[:5] == [0, 1, 1, 0, 0]
    assert r.shown.qty.tolist()[:5] == [0, 0, 0, 2, 2]


def test_columns_that_are_no_instruments_are_an_error():
    class Pairs(Strategy):
        def signals(self, d):
            return Of(d.px.close.baskets({"0/1": {"X:C0": 1, "X:C1": -1}, "1/2": {"X:C1": 1, "X:C2": -1}}))

        def schedule(self):
            return Every("1min")

        def decide(self, x, book, orders):
            pass

    class Of(NamedTuple):
        z: Panel

    with pytest.raises(ValueError, match="'z' has columns such as '0/1', and none is an instrument"):
        simulate(Pairs(), market(20, 3), "2024-01-01", "2024-01-01 00:10")
