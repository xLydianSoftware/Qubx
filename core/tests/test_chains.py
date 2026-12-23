"""Chains: what they decide, by hand, and that they see no future."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Market, Panel, Table, chains, simulate
from qx.audit import audit
from qx.chains import FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, funding, iff, market, when
from qx.market import Cashflows

HOUR = 3600 * 10**9
# for what a type checker would find
words: Any = chains
START = pd.Timestamp("2024-01-01").value
NAMES = ("X:AUSDT", "X:BUSDT", "X:CUSDT", "X:DUSDT")
U = exchanges.perps("X", bars="1h")
V: Any = U
PAYS = costs(U.fees(maker=0.0, taker=0.0) + funding())


def hours(rows=72, seed=0, rates=None):
    """Hourly bars of four perpetuals and funding every 8 hours; row k ends k + 1 hours after the start."""
    end = START + HOUR * np.arange(1, rows + 1)
    r = np.random.default_rng(seed).normal(0, 0.01, (rows, 4))
    close = 100 * np.exp(np.cumsum(r, axis=0))
    open_ = np.vstack([np.full(4, 100.0), close[:-1]])
    prices = dict(open=open_, high=np.maximum(open_, close), low=np.minimum(open_, close), close=close)
    prices |= dict(volume=np.full((rows, 4), 1000.0), quote_volume=1000 * close)
    px = Table("ohlc", {k: Panel(v, end, NAMES) for k, v in prices.items()}, start=end - HOUR)
    paid = np.full((rows, 4), np.nan)
    paid[7::8] = [0.001, 0.002, -0.003, 0.004] if rates is None else rates
    rate = Panel(paid, end, NAMES)
    funds = Table("funding_payment", {"funding_rate": rate}, start=end - HOUR)
    coins = [Instrument(n, 0.01, 1e-6, maker=0.0, taker=0.0, base=n[2], quote="USDT", listed=START) for n in NAMES]
    data = {"ohlc_1h": px, "funding_payment_1h_sum": funds, "funding_payment_1h_last": funds}
    return Market(tuple(coins), px, data, Cashflows.from_panel(rate))


def run(chain, m=None, start="2024-01-01", stop="2024-01-04", **how):
    return simulate(chain, m or hours(), start, stop, compile=False, **how)


def deals(result, name="A"):
    """(hours since the start, side) of each fill."""
    of = result.fills[result.fills.instrument == f"X:{name}USDT"]
    return [((t.value - START) / HOUR, float(np.sign(q))) for t, q in zip(of.time, of.qty, strict=True)]


def honest(chain, m=None, start="2024-01-01 12:00", stop="2024-01-04"):
    found = audit(chain, m or hours(), start, stop, times=20)
    assert found.empty, found


def test_the_hour_after_funding_by_hand():
    rate = U.funding_rate
    side = iff(rate.rank(across="symbols", method="first") > 3, 1, iff(rate.rank(across="symbols") <= 1, -1))
    chain = U >> at("8h +1s") >> entry_by(market(side * FixedLeverage(0.1))) >> exit_by(after("59min")) >> PAYS
    m = hours()
    r = run(chain, m)
    # paid at 8:00, bought at the open that follows, sold at the close of that bar
    assert deals(r, "D") == [(t + k, s) for t in range(8, 72, 8) for k, s in ((0, 1.0), (1, -1.0))]
    assert deals(r, "C")[:2] == [(8, -1.0), (9, 1.0)]
    assert deals(r, "A") == deals(r, "B") == []
    first = r.fills[r.fills.instrument == "X:DUSDT"].iloc[:2]
    px = m.data["ohlc_1h"]
    assert first.price.tolist() == pytest.approx([px.open.values[8, 3], px.close.values[8, 3]])
    assert first.qty.iloc[0] == pytest.approx(10_000 / px.close.values[7, 3], rel=1e-6)
    honest(chain, m)


def test_an_exit_inside_a_bar_comes_before_the_funding_at_its_end():
    chain = U >> at("8h +1s") >> entry_by(market(1.0 * FixedLeverage(0.1)))
    paid = [run(chain >> exit_by(after(age)) >> PAYS).metrics.funding for age in ("7h59min", "7h")]
    assert paid == [0, 0]
    assert run(chain >> PAYS).metrics.funding != 0


def test_weights_split_over_those_that_peak():
    bars = U.ohlc()
    r = bars.close / bars.open - 1
    peak = (r > 0) & (r >= r.max("4h"))
    chain = U >> at("1h +1s") >> entry_by(market(iff(peak, -1.0 / peak.sum(across="symbols")) * FixedLeverage(1.0)))
    chain = chain >> exit_by(after("59min")) >> PAYS
    m = hours()
    px = m.data["ohlc_1h"]
    ret = px.close.values / px.open.values - 1
    high = pd.DataFrame(ret).rolling(4, min_periods=1).max().to_numpy()
    want = (ret > 0) & (ret >= high)
    weight = np.where(want, -1.0 / np.maximum(want.sum(axis=1, keepdims=True), 1), np.nan)
    seen = chain.signals(m).weight.at(px.end).values
    np.testing.assert_allclose(seen, weight)
    assert run(chain, m).fills.qty.abs().sum() > 0
    honest(chain, m)


def test_an_entry_in_place_of_an_exit_restarts_the_age():
    always = U >> at("8h") >> entry_by(market(1.0 * FixedLeverage(0.1))) >> PAYS
    held = U >> at("8h") >> entry_by(market(1.0 * FixedLeverage(0.1, hold_qty=True)))
    r = run(held >> exit_by(after("12h")) >> PAYS)
    # in at 8, a signal at 16 is on the side held, out at 20, in at 24
    assert deals(r)[:4] == [(8, 1.0), (20, -1.0), (24, 1.0), (36, -1.0)]
    r = run(held >> exit_by(after("16h")) >> PAYS)
    # at 24 it is old enough and has a signal: it stays, and is 16 hours old again at 40
    assert (r.fills[r.fills.instrument == "X:AUSDT"].qty.cumsum() > 1).all()
    assert [t for t, _ in deals(r)] == [8, 24, 40, 56]
    assert len(deals(run(always))) == 8


def test_exits_on_a_condition_are_looked_at_each_bar():
    chain = U >> at("@08:00") >> entry_by(market(1.0 * FixedLeverage(0.1)))
    chain = chain >> exit_by(when(U.time >= U.listed_at + "10h") | after("20h")) >> PAYS
    assert deals(run(chain))[:2] == [(8, 1.0), (11, -1.0)]


def test_a_position_whose_instrument_leaves():
    early = U.age < "10h"
    signal = entry_by(market(1.0 * FixedLeverage(0.1)))
    r = run(early.if_has_position_then("wait_for_change") >> at("8h") >> signal >> PAYS)
    assert deals(r) == [(8, 1.0), (16, -1.0)]
    r = run(early.if_has_position_then("close") >> at("8h") >> signal >> exit_by(when(U.close < 0)) >> PAYS)
    assert deals(r) == [(8, 1.0), (11, -1.0)]
    r = run(early.if_has_position_then("wait_for_close") >> at("8h") >> signal >> exit_by(after("30h")) >> PAYS)
    assert deals(r) == [(8, 1.0), (38, -1.0)]


def test_it_is_said_in_english():
    chain = U >> at("8h +1s") >> entry_by(market(1.0 * FixedLeverage(0.1))) >> exit_by(after("59min")) >> PAYS
    print(chain)
    for part in ("ohlc of 1h", "X;", "'8h +1s' UTC", "0.1 times the equity", "59min after it was opened", "funding"):
        assert part in str(chain)


def test_replace_and_attributes():
    chain = U >> at("8h") >> entry_by(market(1.0 * FixedLeverage(0.1))) >> exit_by(after("59min")) >> PAYS
    assert chain.leverage == 0.1 and chain.replace(leverage=0.2).leverage == 0.2 and chain.leverage == 0.1
    assert chain.replace(at=at("4h")).at.times == ("4h",)
    assert chain.replace(times=("4h", "@01:00")).at.times == ("4h", "@01:00")
    assert chain.replace(exits=after("2h")).exits.age == 2 * HOUR
    with pytest.raises(AttributeError, match="no one 'levrage'; it has: .*leverage"):
        chain.replace(levrage=1)


@pytest.mark.parametrize(
    ("write", "what"),
    [
        (lambda: V.clsoe, "no 'clsoe'; it has: .*close"),
        (lambda: V.close.rnk(across="symbols"), "it has: .*rank"),
        (lambda: V.close.rank(across="time"), "it can be 'symbols'"),
        (lambda: U.close.sum(), r"sum\('1d'\) or sum\(across='symbols'\)"),
        (lambda: U.close.lag("soon"), "no length of time"),
        (lambda: 1 if U.close > 1 else 0, "write & | ~"),
        (lambda: U >> at("5h"), "no part of a day"),
        (lambda: U >> at("sometimes"), "no schedule"),
        (lambda: U >> exit_by(after("1h")), "comes after entry_by"),
        (lambda: words.FixedLeverage(0.1, hold=True), "no 'hold'; it has: leverage, .*hold_qty"),
        (lambda: words.FixedLeverage(0.1, price="quote"), "bars have no quote"),
        (lambda: U >> entry_by(market(1.0 * FixedLeverage(1))) >> costs(U.fees(maker=0, taker=0)), "pay funding"),
        (lambda: V.if_has_position_then("stay"), "wait_for_change"),
        (lambda: U >> at("8h +10min") >> entry_by(market(1.0 * FixedLeverage(1))), "inside a bar"),
        (lambda: words.at("8h", after="open"), "after='close'"),
    ],
)
def test_what_is_not_there_is_said(write, what):
    with pytest.raises((AttributeError, TypeError, ValueError), match=what):
        write()
