import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Market, Panel, Table, audit, bars, simulate, sweep, tactics
from qx.chain import Chain, after, limits, market, risk, share, stop, take, when
from test_engine import Cross
from test_engine import market as random_market

NAN = np.nan
START = "2024-01-01"
MINUTE = pd.Timedelta("1min").value


def trades(closes, signal, **stages) -> list[tuple]:
    """The fills (coin, quantity, price) of a chain on coins whose bars open and close at one price."""
    closes = np.array(closes, float).reshape(len(closes), -1)
    end = pd.Timestamp(START).value + MINUTE * np.arange(1, len(closes) + 1)
    panel = lambda values: Panel(np.array(values, float).reshape(closes.shape), end, tuple("AB")[: closes.shape[1]])
    px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), panel(closes)), start=end - MINUTE)
    coins = tuple(Instrument(name, 0.01, 0.001, taker=0, maker=0) for name in px.instruments)
    if "universe" in stages:
        members = panel(stages.pop("universe"))
        stages["universe"] = lambda d: members
    chain = Chain(streams={"px": bars("1min")}, every="1min", signal=lambda d: panel(signal), **stages)
    fills = simulate(chain, Market(coins, px, {"px": px}), START, pd.Timestamp(end[-1]), latency=None).fills
    return list(fills[["instrument", "qty", "price"]].itertuples(index=False, name=None))


def test_a_chain_trades_as_the_same_strategy_written_out():
    fast = lambda d, span: d.px.close.like(d.px.close.frame().ewm(span=span, adjust=False).mean().to_numpy())
    m = random_market(2000, 3)
    chain = Chain(
        streams=Cross().data(),
        every="1min",
        signal=lambda d: 2.0 * (fast(d, 30) > fast(d, 240)) - 1,
        size=share(0.01),
        entry=market(hold=True),
    )
    a, b = (simulate(s, m, START, "2024-01-02 09:20", capital=1e5).fills for s in (Cross(), chain))
    assert len(a) > 20
    pd.testing.assert_frame_equal(a[["time", "instrument", "price"]], b[["time", "instrument", "price"]])
    assert audit(chain, m, START, "2024-01-02 09:20").empty


def test_compiled_and_plain_python_agree():
    stages: dict[str, Any] = {
        "streams": {"px": bars("1min")},
        "every": "1min",
        "signal": lambda d: d.px.close.like(np.sin(d.px.close * 20)),
    }
    stages |= {"size": risk(0.001, "positions", most=0.5), "exits": (stop(0.001), take(0.002), after("20min"))}
    m = random_market(1000, 4)
    a, b = (
        simulate(Chain(**stages, max_positions=2), m, START, "2024-01-01 16:40", leverage=5, compile=compile).fills
        for compile in (True, False)
    )
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)


def test_nan_does_nothing_zero_closes_and_a_band_skips_small_trades():
    signal = [1, NAN, 1, 1, 0]
    assert trades([100, 100, 101, 200, 200], signal, size=share(0.5), entry=market(band=0.05)) == [
        ("A", 500, 100),
        ("A", -125, 200),
        ("A", -375, 200),
    ]
    assert trades([100, 100, 101, 200, 200], signal, size=share(0.5), entry=market(hold=True)) == [
        ("A", 500, 100),
        ("A", -500, 200),
    ]


def test_risk_is_what_the_stop_loses_and_each_side_has_its_own_distance():
    exits = (stop(0.1, short=0.5), take(lambda d: 0 * d.px.close + 30, long=None))
    assert trades([100, 90], [1, NAN], size=risk(0.01), exits=exits) == [("A", 100, 100), ("A", -100, 90)]
    assert trades([100, 105], [-1, NAN], size=risk(0.01), exits=exits) == [("A", -200, 100), ("A", 200, 105)]
    assert trades([100, 69], [-1, NAN], size=risk(0.01), exits=exits)[1] == ("A", 200, 69)
    assert trades([100, 130], [1, NAN], size=risk(0.01), exits=exits) == [("A", 100, 100)]
    assert trades([100, 90], [1, NAN], size=risk(0.01, most=0.05), exits=exits)[0] == ("A", 50, 100)


def test_a_split_size_counts_members_and_what_is_still_held():
    prices, signal = [[100, 100]] * 3, [[1, NAN], [NAN, 1], [0, 0]]
    stages = {"size": share(1.0, split="universe"), "universe": [[1, 0], [0, 1], [0, 1]]}
    assert trades(prices, signal, **stages, leavers="keep")[:2] == [("A", 1000, 100), ("B", 500, 100)]
    assert trades(prices, signal, **stages)[:2] == [("A", 1000, 100), ("A", -1000, 100)]


def test_places_go_to_the_strongest_and_a_size_can_be_split_over_the_positions():
    prices, signal = [[100, 100]] * 4, [[1, 2], [1, NAN], [1, 0], [1, NAN]]
    size = share(1.0, split="positions")
    assert trades(prices, signal, max_positions=1, size=size) == [("B", 2000, 100), ("B", -2000, 100), ("A", 1000, 100)]
    assert trades(prices[:1], signal[:1], size=size) == [("A", 500, 100), ("B", 1000, 100)]


def test_limits_rest_until_the_next_signal():
    entry = limits((0.1, 0.2), (0.25, 0.75))
    # bids at 90 and 80 fill once the price has traded through them, at the open that did
    assert trades([100, 90, 80, 79], [1, NAN, NAN, NAN], entry=entry) == [("A", 277.777, 80), ("A", 937.5, 79)]
    assert trades([100, 89, 95, 70], [1, NAN, 0, NAN], entry=entry) == [("A", 277.777, 89), ("A", -277.777, 95)]


def test_a_position_ends_by_age_or_by_a_condition():
    assert trades([100] * 5, [1, NAN, NAN, NAN, NAN], exits=(after("2min"),)) == [
        ("A", 1000, 100),
        ("A", -1000, 100),
    ]
    out = when(lambda d: d.px.close > 105)
    assert trades([100, 101, 110, 100], [1, NAN, NAN, NAN], exits=(out,))[1] == ("A", -1000, 110)
    only_shorts = when(short=out.condition)
    assert trades([100, 101, 110, 100], [1, NAN, NAN, NAN], exits=(only_shorts,)) == [("A", 1000, 100)]
    assert trades([100, 101, 110, 100], [-1, NAN, NAN, NAN], exits=(only_shorts,))[1] == ("A", 1000, 110)


def test_variants_share_everything_else_and_can_be_swept():
    m = random_market(500, 2)
    base = Chain(streams={"px": bars("1min")}, every="1min", signal=lambda d: d.px.close > 100, size=share(0.1))
    assert base.replace(size=share(0.2)) == dataclasses.replace(base, size=share(0.2))
    table = sweep(base, m, START, "2024-01-01 08:00", {"size": [share(0.1), share(0.2)]})
    assert table.fills.gt(0).all()


def test_a_subclass_may_write_its_own_orders():
    class Twice(Chain):
        def decide(self, x, book, orders):
            for i in range(len(book.qty)):
                if x.signal[i] == 1:
                    tactics.enter(orders, i, 2 * x.size[i] * book.total() / book.mark[i])

    m = random_market(10, 1)
    chain = Twice(streams={"px": bars("1min")}, every="1min", signal=lambda d: 0 * d.px.close + 1, size=share(0.1))
    fills = simulate(chain, m, START, "2024-01-01 00:01", latency=None).fills
    assert fills.qty[0] * fills.price[0] == pytest.approx(20_000, rel=1e-4)


def good(**other: Any) -> Chain:
    stages: dict[str, Any] = {"streams": {"px": bars("1min")}, "every": "1min", "signal": lambda d: d.px.close}
    return Chain(**stages | other)


@pytest.mark.parametrize(
    ("stages", "says"),
    [
        ({"sizes": share()}, "no 'sizes'; it has: streams, every, .*size"),
        ({"size": 0.1}, r"share\(0.1\)"),
        ({"size": risk(0.01)}, "add one to exits"),
        ({"exits": stop(0.1)}, "with a comma"),
        ({"exits": (stop(0.1), stop(0.2))}, "at most"),
        ({"entry": limits((0.1,)), "exits": (stop(0.1),)}, "on_fill"),
        ({"leavers": "sell"}, "'keep'"),
    ],
)
def test_what_a_chain_cannot_say_raises_when_it_is_built(stages, says):
    with pytest.raises((TypeError, ValueError), match=says):
        good(**stages)


def test_a_signal_without_times_says_what_to_write():
    chain = good(signal=lambda d: np.where(d.px.close > 1, 1, 0))
    with pytest.raises(TypeError, match=r"a.where\(condition, b\)"):
        simulate(chain, random_market(10, 1), START, "2024-01-01 00:05")


def test_a_chain_describes_itself():
    def cheap(d):
        """Whether the price is under 100."""
        return d.px.close < 100

    chain = good(signal=lambda d: 1.0 * cheap(d), universe=cheap, exits=(stop(0.03), after("3D")))
    text = str(chain)
    assert "Signal:  1.0 * cheap(d)" in text
    assert "cheap (Whether the price is under 100.); a position whose coin leaves is closed" in text
    assert "a stop 3.00% of the price against the position, or 3D after it was opened" in text


def test_a_split_says_over_what():
    with pytest.raises(ValueError, match="'universe' or 'positions'"):
        share(1.0, split=True)  # ty: ignore[invalid-argument-type]  the error is the test
    with pytest.raises(ValueError, match="one condition for both sides"):
        when()


def test_a_stage_names_what_it_has():
    with pytest.raises(TypeError, match="stop has no 'trailing'; it has: distance, long, short"):
        stop(0.05, trailing=True)  # ty: ignore[unknown-argument]  the error is the test
    with pytest.raises(TypeError, match="market has no 'places'; it has: band, hold"):
        market(places=3)  # ty: ignore[unknown-argument]  the error is the test
