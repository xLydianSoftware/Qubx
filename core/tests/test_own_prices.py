"""Prices of one's own fill the orders of a `Run`, without a lake and without a venue that lists the instruments."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest
import qx
from given import given
from qx import Frames, Instrument, Stream
from qx.data import instruments, lake

START, STOP = "2024-01-30", "2024-02-03"
COINS = (
    Instrument("MINE:A", tick=0.01, lot=0.001, maker=0.0001, taker=0.001),
    Instrument("MINE:B", tick=0.01, lot=0.001, maker=0.0001, taker=0.001),
)


@pytest.fixture(autouse=True)
def alone(tmp_path, monkeypatch):
    """Neither the lake nor the instrument service can be asked."""

    def ask(*args):
        raise AssertionError("asked the network")

    monkeypatch.setenv("QX_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(lake, "list_tables", ask)
    monkeypatch.setattr(instruments, "_snapshot", ask)


def prices(every="1h", start="2023-12-01") -> pd.DataFrame:
    times = pd.date_range(start, STOP, freq=every, inclusive="left")
    opened = 100.0 + np.arange(len(times) * 2)
    return pd.DataFrame(
        {"time": times.repeat(2), "instrument": ["MINE:A", "MINE:B"] * len(times), "open": opened, "high": opened + 1}
        | {"low": opened - 1, "close": opened + 0.5, "volume": 1e6 + opened}
    )


def mine(stamps="1h", **tables):
    return {"mine": Frames(tables or {"prices": prices()}, stamps)}


@dataclass(frozen=True)
class Buyer(qx.Strategy):
    every: str = "1h"

    def data(self):
        return {"px": Stream("mine:prices", self.every)}

    def schedule(self):
        return qx.Every("1D")

    def signals(self, d):
        return given(close=d.px.close)

    def decide(self, x, book, orders):
        orders.market(0, 1.0)


RUN = qx.Run(Buyer(), COINS, impact=None, fills="px", sources=mine())


def test_a_stream_of_ones_own_fills_orders_and_pays_the_fees_said():
    result = RUN.simulate(START, STOP)
    assert result.fidelity == "bars" and len(result.fills) == 3
    at = prices().set_index(["time", "instrument"]).open
    assert result.fills.price.tolist() == [at[t, "MINE:A"] for t in result.fills.time]
    np.testing.assert_allclose(result.fills.fee, -0.001 * result.fills.price)
    assert np.isfinite(result.equity).all()


def test_a_run_by_name_is_the_market_built_by_hand():
    px = RUN.market(START, STOP).data["px"]
    by_hand = qx.simulate(Buyer(), qx.Market(COINS, px, {"px": px}), START, STOP)
    pd.testing.assert_frame_equal(RUN.simulate(START, STOP).fills, by_hand.fills)


def test_a_table_that_is_no_stream_fills_orders_on_its_own_rows():
    sources = mine({"prices": "1h", "minutes": "1min"}, prices=prices(), minutes=prices("1min", START))
    market = replace(RUN, fills="mine:minutes", sources=sources).market(START, STOP)
    assert set(market.bars.end - market.bars.starts) == {60 * 10**9}
    assert set(market.px.end - market.px.start) == {3600 * 10**9}


def test_prices_add_up_to_longer_bars():
    px = RUN.market(START, STOP).px
    days = replace(RUN, strategy=Buyer("1D")).market(START, STOP).px
    np.testing.assert_array_equal(days.high.values[0], px.high.values[:24].max(axis=0))
    np.testing.assert_array_equal(days.open.values[0], px.open.values[0])
    np.testing.assert_array_equal(days.volume.values[0], px.volume.values[:24].sum(axis=0))


def test_impact_is_measured_on_the_volume_of_these_prices():
    dear = replace(RUN, impact=1.0).simulate(START, STOP)
    assert (dear.fills.slippage < 0).all() and not len(dear.refused)
    silent = replace(RUN, impact=1.0, sources=mine(prices=prices().drop(columns="volume")))
    with pytest.raises(LookupError, match=r"no column 'volume'.*impact=None"):
        silent.simulate(START, STOP)


def test_check_and_sweep_take_them_too():
    assert RUN.check(START, STOP)["fills"] == 3
    assert RUN.sweep({"every": ["1h", "2h"]}, START, STOP).fills.tolist() == [3, 3]


def test_events_of_ones_own_fill_orders():
    seconds = pd.date_range(START, periods=100, freq="1s")
    trades = pd.DataFrame({"time": seconds, "instrument": "MINE:A", "side": 1, "price": 100.0, "size": 5.0})
    quotes = pd.DataFrame({"time": seconds, "instrument": "MINE:A"} | dict.fromkeys(("bid_amount", "ask_amount"), 9.0))
    quotes = quotes.assign(bid_price=99.0, ask_price=101.0)

    class AtOnce(Buyer):
        def data(self):
            return {}

        def schedule(self):
            return qx.Every("10s")

        def signals(self, d):
            return given()

    sources = mine("end", trades=trades, quotes=quotes)
    run = qx.Run(AtOnce(), COINS[:1], fills=("mine:quotes", "mine:trades"), sources=sources)
    result = run.simulate(START, "2024-01-30 00:01")
    assert result.fidelity == "quotes" and set(result.fills.price) == {101.0}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fills": None}, "fills='px' or fills='mine:prices'"),
        ({"fills": "p"}, "'p' is no length of bars .* none of the streams: px"),
        ({"fills": "mine:price"}, "'mine' has no table 'price'; near: prices"),
        ({"sources": mine("end"), "fills": "mine:prices"}, "has rows and no bars.*stamps='1h'"),
        (
            {"sources": mine(prices=prices().drop(columns="high"))},
            "'px' needs open, high, low and close; it lacks high",
        ),
        ({"universe": [Instrument("MINE:A", 0.01, 0.001)]}, r"MINE:A has no maker, taker: write Instrument\('MINE:A'"),
        ({"universe": [replace(COINS[0], tick=0.0)]}, "MINE:A has no tick"),
        ({"universe": [replace(COINS[0], name="A")]}, "called EXCHANGE:SYMBOL, such as 'MINE:A', not 'A'"),
    ],
)
def test_what_is_unknown_is_an_error_that_says_what_to_write(change, message):
    with pytest.raises((ValueError, LookupError), match=message):
        replace(RUN, **change).simulate(START, STOP)


def test_a_name_that_no_venue_lists_says_how_to_give_it(monkeypatch):
    monkeypatch.setattr(instruments, "_download", lambda: {"VENUE": []})
    with pytest.raises(LookupError, match=r"no instruments on 'MINE'; exchanges: VENUE.*qx.Instrument\('MINE:"):
        replace(RUN, universe=["MINE:A"]).simulate(START, STOP)


@pytest.mark.parametrize("change", [{}, {"universe": ["BINANCE.UM:AUSDT"]}])
def test_paper_has_no_prices_of_ones_own(change, tmp_path):
    with pytest.raises(ValueError, match="paper trading"):
        replace(RUN, **change).paper(str(tmp_path / "paper.db"), "1h")


def test_such_a_run_is_kept_in_a_file(tmp_path):
    prices().to_parquet(tmp_path / "prices.parquet")
    run = replace(RUN, sources={"mine": qx.Parquet(tmp_path, "1h")})
    run.save(tmp_path / "run.yaml")
    again = qx.Run.load(tmp_path / "run.yaml")
    assert again == run
    pd.testing.assert_frame_equal(again.simulate(START, STOP).fills, run.simulate(START, STOP).fills)
