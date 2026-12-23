from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, Panel, Strategy, Table, simulate, tactics
from qx.schedule import Every

MINUTE = pd.Timedelta("1min").value

START = pd.Timestamp("2024-01-01").value


def run(strategy: Strategy, closes: list[float]):
    """One instrument whose bars open and close at the same price; orders fill at the price they were decided on."""
    end = pd.Timestamp("2024-01-01").value + MINUTE * np.arange(1, len(closes) + 1)
    flat = Panel(np.array(closes)[:, None], end, ("X:A",))
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), flat), start=end - MINUTE)
    market = Market((Instrument("X:A", 0.01, 0.001, taker=0, maker=0),), px, {"px": px})
    stop = pd.Timestamp(end[-1])
    return simulate(strategy, market, "2024-01-01", stop, latency=None, report="1min")


@dataclass(frozen=True)
class Turn(Strategy):
    """Long at the first close, short at the third, each with a stop 10 and a take 20 away."""

    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        k = (book.now() - START) // 60_000_000_000 - 1
        if k in (0, 2):
            side = 1.0 if k == 0 else -1.0
            price = book.mark[0]
            tactics.enter(orders, 0, side, price - 10 * side, price + 20 * side)


def trades(result) -> list[tuple]:
    return list(result.fills[["qty", "price", "tag"]].itertuples(index=False, name=None))


def test_enter_reverses_and_replaces_the_stop_and_the_take():
    opened = [(1.0, 100.0, tactics.ENTRY), (-2.0, 101.0, tactics.ENTRY)]
    # the long's stop at 90 and take at 120 are gone: only the short's 111 and 81 count
    assert trades(run(Turn(), [100, 100, 101, 89, 88])) == opened
    assert trades(run(Turn(), [100, 100, 101, 80, 120])) == [*opened, (1.0, 80.0, tactics.TAKE)]
    assert trades(run(Turn(), [100, 100, 101, 112, 80])) == [*opened, (1.0, 112.0, tactics.STOP)]


def column(d, values):
    """One value a decision."""
    return d.px.close.like(np.array(values)[:, None])


@dataclass(frozen=True)
class Hold(Strategy):
    """Half of the equity, within a band of a tenth of it; out at the end."""

    def schedule(self):
        return Every("1min")

    def signals(self, d):
        weight, band = [0.5, 0.5, 0.5, 0.5, np.nan], [np.nan, 0.1, 0.1, np.nan, 0.1]
        return given(weight=column(d, weight), band=column(d, band))

    def decide(self, x, book, orders):
        tactics.rebalance(orders, book, x.weight, x.band)


class OneBand(Hold):
    def decide(self, x, book, orders):
        tactics.rebalance(orders, book, x.weight, 0.1)


def test_one_band_is_for_all_instruments():
    fills = trades(run(OneBand(), [100, 110, 200, 200, 200]))
    assert fills == [(500.0, 100.0, 0), (-125.0, 200.0, 0), (-375.0, 200.0, 0)]


class Short(Hold):
    def signals(self, d):
        return given(weight=column(d, [-1.0] * 5), band=column(d, [np.inf] * 5))

    def decide(self, x, book, orders):
        if book.qty[0] == 0:
            orders.target(0, -1000.0)


@pytest.mark.parametrize("after", [250.0, 50.0])
def test_a_run_that_lost_all_is_ruined_also_when_it_comes_back(after):
    result = run(Short(), [100, 110, 250, after, after])
    m = result.metrics
    assert (m.return_pa, m.max_drawdown) == (-1, -1) and np.isnan(m.sharpe)
    # 100,000 and 90,000 were left before, with 1,000 held at 100 and 110
    assert m.leverage == pytest.approx((1 + 110 / 90) / 2)
    assert result.ruined == pd.Timestamp("2024-01-01 00:03") and "ruined       on 2024-01-01 00:03:00" in repr(result)


def test_rebalance_trades_outside_the_band_and_closes_without_a_weight():
    fills = trades(run(Hold(), [100, 110, 200, 200, 200]))
    # 500 units at 100. At 110 the weight is 0.524: kept. At 200 it is 0.667 of 150,000: back to 375 units
    assert fills == [(500.0, 100.0, 0), (-125.0, 200.0, 0), (-375.0, 200.0, 0)]


@dataclass(frozen=True)
class Dips(Strategy):
    """Buys at the first close with two rungs under it, and sells all of it three minutes after the first buy."""

    levels: tuple[float, ...] = (-0.1, -0.2)
    sizes: tuple[float, ...] = (1.0, 2.0)

    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        k = (book.now() - START) // 60_000_000_000 - 1
        if k == 0:
            orders.market(0, 1.0, tactics.ENTRY)
            tactics.ladder(orders, 0, book.mark[0], 100.0, self.levels, self.sizes, 10)
        elif tactics.age(book, 0) >= 3 * MINUTE:
            tactics.close(orders, 0, tactics.STOP)


def test_ladder_fills_rung_by_rung_and_age_counts_from_the_first_buy():
    filled = trades(run(Dips(), [100, 85, 75, 75, 75, 60]))
    assert [tag for *_, tag in filled] == [tactics.ENTRY, 10, 11, tactics.STOP]
    assert [qty for qty, *_ in filled] == [1.0, 1.111, 2.5, -4.611]


@dataclass(frozen=True)
class Patient(Hold):
    """The same, trading at most 30,000 at a time."""

    def signals(self, d):
        most = [30_000.0, 30_000, 30_000, 30_000, np.nan, 30_000]
        weight = column(d, [0.5, 0.5, 0.5, np.nan, np.nan, np.nan])
        return given(weight=weight, band=np.zeros(1), most=column(d, most))

    def decide(self, x, book, orders):
        tactics.rebalance(orders, book, x.weight, x.band, x.most)


def test_rebalance_spreads_a_large_trade_over_decisions():
    fills = trades(run(Patient(), [100] * 6))
    # half of 100,000 takes two steps, and so does closing it; without a known limit nothing trades
    assert fills == [(300.0, 100.0, 0), (200.0, 100.0, 0), (-300.0, 100.0, 0), (-200.0, 100.0, 0)]


@dataclass(frozen=True)
class Rungs(Strategy):
    sizes: tuple[float, ...] = (1.0, 1.0)

    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        tactics.ladder(orders, 0, book.mark[0], 1000.0, np.array([-0.01, -0.02, -0.03]), self.sizes, 1)


def test_a_ladder_needs_a_size_for_every_level():
    with pytest.raises(ValueError, match="as many sizes as levels"):
        run(Rungs(), [100, 90])
