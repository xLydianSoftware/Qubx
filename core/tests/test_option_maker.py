import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from option_maker import OptionMaker, fit
from option_market import made_up
from qx import Limits, Protection, simulate
from qx.options import black, greeks, years_to
from qx.orders import SETTLED


@pytest.fixture(scope="module")
def day():
    market = made_up()
    settings: dict[str, Any] = {"capital": {"BTC": 10.0}, "latency": ("5ms", "5ms"), "report": "1h"}
    return market, simulate(OptionMaker(shortest=0.0), market, "2026-01-05 00:00:10", "2026-01-06", **settings)


def test_equity_is_what_the_fills_say(day):
    market, r = day
    f, kind = r.fills, {i.name: i for i in market.instruments}
    perp = f.instrument == market.names[0]
    assert (~perp).sum() > 100
    last = r.cells.mark.iloc[-1]
    options = f[~perp].groupby("instrument", observed=True).qty.sum()
    coins = -(f.qty * f.price)[~perp].sum() + sum(qty * last[name] for name, qty in options.items() if abs(qty) > 1e-9)
    coins += (f.qty / f.price)[perp].sum() - f.qty[perp].sum() / last.iloc[0]
    assert (r.equities / r.rates).BTC.iloc[-1] == pytest.approx(
        10 + coins + (r.cells.fees.sum(axis=1) / r.rates.BTC).sum(), abs=1e-9
    )
    assert all(kind[name].right for name in options.index)


def test_options_are_only_made_and_the_perp_only_taken(day):
    market, r = day
    f = r.fills[r.fills.order != SETTLED]
    assert (f.maker == (f.instrument != market.names[0])).all()


def test_no_contract_is_held_beyond_the_limit(day):
    _, r = day
    held = r.fills.assign(held=r.fills.groupby("instrument", observed=True).qty.cumsum())
    p = OptionMaker()
    assert held[held.maker].held.abs().max() <= p.limit + p.size


def test_the_first_expiry_is_settled(day):
    market, r = day
    ended = [i.name for i in market.instruments if i.expiry == pd.Timestamp("2026-01-05 12:00").value]
    assert (r.fills.order == SETTLED).any()
    assert (r.cells.qty.loc["2026-01-05 13:00":, ended] == 0).all().all()


def test_the_hedge_covers_the_delta(day):
    market, r = day
    later = [i for i in market.instruments if i.right and i.expiry > pd.Timestamp("2026-01-06").value]
    for t in r.equity.index[13:]:
        qty, mark = r.cells.qty.loc[t], r.cells.mark.loc[t]
        price = mark.iloc[0]
        open_delta = qty.iloc[0] / price
        for i in later:
            years = years_to(i.expiry, t.value)
            vol = 0.5 + 0.3 * np.log(i.strike / price) ** 2 / np.sqrt(years)
            open_delta += qty[i.name] * (black(price, i.strike, years, vol, i.right).delta - mark[i.name])
        assert abs(open_delta) < 0.3  # the 0.1 left open, moves since the last hedge, and a rounded smile


def smile(wide=None):
    """The volatilities fitted to quotes at 60%, 1% to either side; option `wide` is quoted from 30% to 150%."""
    market = made_up()
    x = OptionMaker().signals(market)
    future, now = x.futures[1], market.events[0].time[0]
    strike, years = np.where(x.strike > 0, x.strike, 1.0), np.maximum(years_to(x.expiry, now), 0)
    low, high = np.full(len(strike), 0.59), np.full(len(strike), 0.61)
    chain = np.flatnonzero((x.expiry == x.expiry[future]) & (x.right != 0))
    if wide is not None:
        low[chain[wide]], high[chain[wide]] = 0.3, 1.5
    quoted: Any = [greeks(100_000.0, strike, years, vol, x.right).price / 100_000 for vol in (low, high)]
    bid, ask = quoted
    book: Any = SimpleNamespace(mark=np.full(len(bid), 100_000.0), bid=bid, ask=ask, now=lambda: now)
    state: Any = pd.Series({"vol": np.full(len(bid), np.nan)})
    plain: Any = fit.py_func
    plain(future, x, book, state)
    assert np.isnan(np.delete(state.vol, chain)).all()
    return state.vol[chain]


def test_a_flat_smile_is_found_from_prices():
    np.testing.assert_allclose(smile(), 0.6, atol=1e-6)


def test_a_wide_quote_hardly_moves_the_smile():
    # its own middle is at 90%
    for option in range(len(smile())):
        np.testing.assert_allclose(smile(wide=option), 0.6, atol=0.003)


@pytest.mark.parametrize("limits", [Limits(orders=(30, 1)), Limits(orders=(5, 1), quotes=(1, 0.2), batch=15)])
def test_within_a_tight_limit_it_still_hedges_and_has_nothing_refused(day, limits):
    market, free = day
    settings: dict[str, Any] = {"capital": {"BTC": 10.0}, "latency": ("5ms", "5ms"), "report": "1h"}
    r = simulate(OptionMaker(shortest=0.0), market, "2026-01-05 00:00:10", "2026-01-06", limits=limits, **settings)
    assert not (r.refused.why == "too many messages").any()
    assert not r.fills.equals(free.fills)
    # as many hedges a fill as without the limit
    hedges = lambda run: (run.fills.instrument == market.names[0]).sum() / run.fills.maker.sum()
    assert hedges(r) == pytest.approx(hedges(free), rel=0.2)


def test_a_limit_never_reached_changes_nothing(day):
    market, free = day
    settings: dict[str, Any] = {"capital": {"BTC": 10.0}, "latency": ("5ms", "5ms"), "report": "1h"}
    limits = Limits(orders=(10_000, 10_000))
    r = simulate(OptionMaker(shortest=0.0), market, "2026-01-05 00:00:10", "2026-01-06", limits=limits, **settings)
    pd.testing.assert_frame_equal(r.fills, free.fills)


def test_it_quotes_again_after_the_venue_withdrew_its_quotes(day):
    market, free = day
    settings: dict[str, Any] = {"capital": {"BTC": 10.0}, "latency": ("5ms", "5ms"), "report": "1h"}
    rule = Protection(1.0, within="1s", frozen="60s")
    r = simulate(OptionMaker(shortest=0.0), market, "2026-01-05 00:00:10", "2026-01-06", protection=rule, **settings)
    made = r.fills[r.fills.maker]
    full = made.time[made.qty.abs() == 1.0]
    assert len(full) > 20 and made.time.max() > pd.Timestamp("2026-01-05 23:00")
    for t in full:
        assert not ((made.time > t) & (made.time < t + pd.Timedelta("60s"))).any()
    assert len(made) < free.fills.maker.sum()


def test_its_machine_code_is_kept_for_the_next_process(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "option_maker.py"
    env = os.environ | {"QX_CACHE": str(tmp_path)}
    runs = [
        subprocess.run([sys.executable, example], env=env, capture_output=True, text=True, check=True) for _ in "12"
    ]
    kept = list(tmp_path.glob("**/compiled/*"))
    assert len(kept) == 1
    assert "compiled again" not in runs[0].stderr
    assert runs[0].stdout == runs[1].stdout
