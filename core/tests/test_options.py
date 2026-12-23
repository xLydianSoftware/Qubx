import os
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Market, Strategy, simulate
from qx.events import marks, merge, quotes
from qx.options import YEAR, black, greeks, implied_vol, settlements
from qx.orders import SETTLED
from qx.schedule import Every

S = 1_000_000_000
START = pd.Timestamp("2024-01-01").value
EXPIRY = START + 60 * S
COIN: dict[str, Any] = {"account": "BTC", "taker": 0.0003, "maker": 0.0003}
OPTION: dict[str, Any] = {
    "tick": 0.0001,
    "tick_from": (0.005, 0.0005),
    "lot": 0.1,
    "fee_cap": 0.125,
    "delivery": 0.00015,
    **COIN,
}
CALL = Instrument("D:BTC-1JAN24-100-C", expiry=EXPIRY, strike=100.0, right=1, **OPTION)
PUT = Instrument("D:BTC-1JAN24-100-P", expiry=EXPIRY, strike=100.0, right=-1, **OPTION)
PERP = Instrument("D:BTC-PERPETUAL", tick=0.5, lot=10.0, inverse=True, taker=0.0005, account="BTC", maker=0.0002)
MARKET = (CALL, PUT, PERP)


def at(*seconds):
    return START + np.array(seconds) * S


def run(script, *events, final=125.0, start="2024-01-01 00:00:01", **settings):
    class Scripted(Strategy):
        def schedule(self):
            return Every("10s")

        def decide(self, x, book, orders):
            k = (book.now() - START) // (10 * 1_000_000_000) - 1
            if k in script:
                script[k](book, orders)

    base = [
        quotes(at(1, 1, 1), [0, 1, 2], [0.05, 0.004, 99.5], [9, 9, 2000], [0.06, 0.005, 100.5], [9, 9, 2000]),
        *events,
    ]
    ends = settlements(MARKET, {CALL.name: final, PUT.name: final})
    m = Market(MARKET, merge(*base), {}, settlements=ends, rates={"BTC": PERP.name})
    return simulate(
        Scripted(), m, start, "2024-01-01 00:02", capital={"BTC": 10.0}, report="10s", compile=False, **settings
    )


def test_black_against_known_values():
    g = black(100.0, 100.0, 1.0, 0.2, 1)
    np.testing.assert_allclose(g, [7.965567455, 0.539827837, 0.0198476274, 39.695254748, -3.969525475], rtol=1e-8)
    call, put = black(110.0, 100.0, 0.5, 0.6, 1), black(110.0, 100.0, 0.5, 0.6, -1)
    assert call.price - put.price == pytest.approx(10.0)
    assert call.delta - put.delta == pytest.approx(1.0)
    assert black(110.0, 100.0, 0.0, 0.6, 1)[:2] == (10.0, 1.0)


def test_greeks_are_the_slopes_of_the_price():
    f, k, t, v = 100.0, np.array([60.0, 90.0, 100.0, 140.0]), 0.3, 0.7
    for right in (1, -1):
        g, h = greeks(f, k, t, v, right), 1e-3
        up, down = greeks(f + h, k, t, v, right), greeks(f - h, k, t, v, right)
        np.testing.assert_allclose(g.delta, (up.price - down.price) / (2 * h), rtol=1e-6)
        np.testing.assert_allclose(g.gamma, (up.delta - down.delta) / (2 * h), rtol=1e-6)
        wide, tight = greeks(f, k, t, v + h, right), greeks(f, k, t, v - h, right)
        np.testing.assert_allclose(g.vega, (wide.price - tight.price) / (2 * h), rtol=1e-5)
        later, sooner = greeks(f, k, t - 1e-5, v, right), greeks(f, k, t + 1e-5, v, right)
        np.testing.assert_allclose(g.theta, (later.price - sooner.price) / 2e-5, rtol=1e-5)


def test_implied_vol_gives_the_price_back():
    strikes, years, vols = np.meshgrid([20.0, 80.0, 100.0, 125.0, 400.0], [1 / 365, 0.1, 2.0], [0.05, 0.5, 3.0])
    for right in (1, -1):
        price: Any = greeks(100.0, strikes, years, vols, right).price
        found: Any = implied_vol(price, 100.0, strikes, years, right)
        told = price - np.maximum(right * (100.0 - strikes), 0) > 1e-9  # else the price says nothing about the vol
        assert told.sum() > 20
        again: Any = greeks(100.0, strikes, years, found, right).price
        np.testing.assert_allclose(again[told], price[told], rtol=1e-9)
        np.testing.assert_allclose(found[told], vols[told], rtol=1e-4)
    assert np.isnan(implied_vol(5.0, 110.0, 100.0, 0.1, 1))  # below the exercise value


def test_an_option_pays_its_exercise_value_in_coin():
    r = run({0: lambda b, o: (o.market(0, 2.0), o.market(1, 2.0))})
    settled = r.fills[r.fills.order == SETTLED]
    assert list(settled.price) == [pytest.approx(25 / 125), 0.0]
    # 0.03% of two coins; the cheap put is capped at 12.5% of its price, and nothing is due on a worthless one
    np.testing.assert_allclose(r.fills.fee, -100 * np.array([0.0006, 0.0006, 0.0003, 0.0]))
    coins = 2 * (0.2 - 0.06) - 2 * 0.005
    assert (r.equities / r.rates).BTC.iloc[-1] == pytest.approx(10 + coins - 0.0015)
    assert (r.cells.qty.iloc[-1] == 0).all()


def test_the_fee_cap():
    cheap = quotes(at(2), [1], [0.0001], [9], [0.0002], [9])
    r = run({0: lambda b, o: o.market(1, 2.0)}, cheap)
    assert r.fills.fee[0] == pytest.approx(-0.125 * 2 * 0.0002 * 100)


def test_coin_equity_is_reported_in_dollars():
    r = run({0: lambda b, o: o.market(2, -1000.0)}, marks(at(1, 15), [2, 2], [100.0, 80.0]))
    fee = 1000 / 99.5 * 0.0005
    assert r.equity.iloc[0] == pytest.approx((10 + 1000 * (1 / 100 - 1 / 99.5) - fee) * 100)
    assert r.equity.iloc[-1] == pytest.approx((10 + 1000 * (1 / 80 - 1 / 99.5) - fee) * 80)
    assert r.gross.iloc[-1] == pytest.approx(1000.0)
    # each gain counts at the worth of the coin when it was made; what the coin did to the money is apart
    assert r.metrics.price == pytest.approx(1000 * (1 / 80 - 1 / 100) * 80)
    assert r.metrics.slippage == pytest.approx(1000 * (1 / 100 - 1 / 99.5) * 100)
    assert r.metrics.currency == pytest.approx((10 + 1000 * (1 / 100 - 1 / 99.5) - fee) * (80 - 100))


def test_prices_follow_the_coarser_tick():
    r = run({0: lambda b, o: (o.limit(0, 0.1, 0.0527), o.limit(1, -0.1, 0.00471), o.limit(0, -0.1, 0.0571))},
            quotes(at(12), [0], [0.058], [9], [0.0585], [9]), quotes(at(13), [1], [0.0049], [9], [0.005], [9]),
            quotes(at(14), [0], [0.049], [9], [0.05], [9]))  # fmt: skip
    assert list(r.fills.price[:3]) == [0.0575, 0.0048, 0.0525]


def test_nothing_trades_after_expiry():
    script = {4: lambda b, o: o.quote(0, 0.05, 1.0, 0.07, 1.0), 5: lambda b, o: o.market(0, 1.0)}
    r = run(script, latency="2s")
    assert list(r.refused.why) == ["expired"] and len(r.fills) == 0


def test_an_expiry_needs_a_settlement():
    m = Market(MARKET, quotes(at(1), [2], [99.5], [9], [100.5], [9]), {})

    with pytest.raises(ValueError, match="no settlement"):
        simulate(Strategy(), m, "2024-01-01", "2024-01-01 00:02", capital={"BTC": 10.0})


def test_years():
    assert YEAR == 365 * 86400 * S


GREEKS = """
import numpy as np
from qx.options import greeks, implied_vol
strikes = np.array([90.0, 110.0])
price = greeks(100.0, strikes, 0.5, 0.4, 1.0).price
print(price.sum(), implied_vol(price, 100.0, strikes, 0.5, 1.0).sum())
"""


def test_processes_that_start_together_leave_a_cache_that_works(tmp_path):
    env = os.environ | {"NUMBA_CACHE_DIR": str(tmp_path), "NUMBA_NUM_THREADS": "1"}
    start = lambda: subprocess.Popen([sys.executable, "-c", GREEKS], env=env, stdout=subprocess.PIPE, text=True)
    together = [start() for _ in range(4)]
    said = [process.communicate()[0] for process in (*together, start())]
    assert said[0] and len(set(said)) == 1
