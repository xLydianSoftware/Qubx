"""Every amount belongs to its row, so the parts add up, any slice is right, and a part of a run is a run."""

from dataclasses import asdict, replace
from enum import IntEnum

import numpy as np
import pandas as pd
import pytest
from qx import Every, Strategy, Transfers, simulate
from qx.compare import compare
from qx.export import frames
from test_accounts import Hedged
from test_accounts import market as accounts
from test_bars import market as minutes
from test_bars import run as on_bars
from test_engine import Cross, market
from test_events import at, marks
from test_margin import run as on_margin
from test_options import run as on_options

SPAN = "2024-01-01", "2024-01-03"


def hedged():
    """Two accounts, a transfer that costs something and is on its way over two rows."""
    terms = Transfers("90min", fee_bps=10.0, fee=1.0)
    capital = {"X": 1000.0, "Y": 1000.0}
    return simulate(Hedged(), accounts(), "2024-01-01", "2024-01-01 06:00", capital, transfers=terms, report="1h")


def crossed():
    """Half an hour of answers on their way, so that a row's fills are not those of its time."""
    return simulate(Cross(), market(3000, 3), *SPAN, report="1h", spread_bps=1.0, latency=("7min", "31min"))


def in_coin():
    """An account in BTC: options that expire, a hedge, and a coin that falls by a fifth."""
    script = {0: lambda b, o: (o.market(0, 2.0), o.market(1, 2.0), o.market(2, -500.0))}
    return on_options(script, marks(at(1, 15), [2, 2], [100.0, 80.0]))


def liquidated():
    return on_margin({1: lambda b, o: o.market(0, 10.0)}, [(3, 0, 96.0), (5, 0, 95.5)], 100.0)


@pytest.mark.parametrize("made", [crossed, hedged, in_coin, liquidated])
def test_the_parts_add_up_to_the_change_of_the_equity(made):
    r = made()
    change = np.diff(r.equity, prepend=r.capital.sum())
    bound = 1e-12 * r.capital.sum()
    assert np.abs(r.pnl().sum(axis=1) - change).max() < bound
    by_account = r.pnl("account").sum(axis=1)
    assert np.abs(by_account - (r.equities.iloc[-1] - r.capital)).max() < bound
    of_all = r.pnl("instrument").sum()
    assert np.abs(of_all - r.pnl()[of_all.index].sum()).max() < bound
    # what the fills say is what the parts say
    heard = r.fills.dropna(subset="row")
    for column, part in ("fee", "fees"), ("slippage", "slippage"):
        found = heard.groupby("row")[column].sum().reindex(r.equity.index, fill_value=0.0)
        assert np.abs(found - r.pnl()[part]).max() < bound
    assert len(r.fills) and r.pnl().abs().sum().sum() > 0


def test_each_kind_of_run_has_the_parts_it_should():
    assert (hedged().pnl().transfers != 0).sum() == 1 and hedged().metrics.transfers == pytest.approx(-1.1)
    coin = in_coin()
    # 10 BTC and what the hedge made of it, from 100 to 80
    assert coin.metrics.currency < -150
    assert set(coin.fills.why) == {"order", "settled"}
    assert set(liquidated().fills.why) == {"order", "liquidated"}
    assert crossed().fills.row.isna().sum() < len(crossed().fills)


@pytest.mark.parametrize("made", [crossed, in_coin])
def test_a_part_of_a_run_is_a_run(made):
    whole = made()
    times = whole.equity.index
    a, b, c = whole.start, times[len(times) // 3], times[-1]
    first, second = whole.between(a, b), whole.between(b, c)
    pd.testing.assert_series_equal(pd.concat([first.equity, second.equity]), whole.equity, check_freq=False)
    pd.testing.assert_frame_equal(pd.concat([first.pnl(), second.pnl()]), whole.pnl(), check_freq=False)
    assert len(first.fills) + len(second.fills) == whole.fills.row.notna().sum()
    assert second.capital.sum() == first.equity.iloc[-1]
    assert asdict(whole.between(a, c).metrics) == pytest.approx(asdict(whole.metrics), abs=len(whole.fills))
    with pytest.raises(ValueError, match="one ends at"):
        whole.between(b + pd.Timedelta("1s"), c)


class Holds(Strategy):
    """Always long, and so with the same position whenever it began."""

    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        orders.target(0, 100.0)


def test_the_metrics_of_a_part_are_those_of_a_run_that_began_there():
    m, cut = market(3000, 2), "2024-01-02"
    part = simulate(Holds(), m, *SPAN, report="1h").between(cut, SPAN[1])
    # the other one has the same position by then, bought an hour before
    began = simulate(Holds(), m, "2024-01-01 22:59", SPAN[1], capital=float(part.capital.sum()), report="1h")
    began = began.between(cut, SPAN[1])
    gap = float(part.capital.sum() - began.capital.sum())
    np.testing.assert_allclose(part.equity - began.equity, gap, atol=1e-7)
    ours, theirs = asdict(part.metrics), asdict(began.metrics)
    assert ours == pytest.approx(theirs, rel=2 * abs(gap) / part.capital.sum() + 1e-9)
    assert part.metrics.fills == 0 and part.metrics.price != 0


def test_a_coin_without_a_price_at_the_start_is_an_error():
    with pytest.raises(ValueError, match="BTC.* has no price up to 2024-01-01 00:00:00"):
        on_options({}, start="2024-01-01")


def test_positions_have_only_what_was_held_or_traded():
    r = on_bars(
        minutes(*[(100, 101, 99, 100)] * 6), {1: lambda b, o: o.market(0, 2.0), 3: lambda b, o: o.market(0, -2.0)}
    )
    p = r.positions()
    assert set(p.instrument) == {r.fills.instrument[0]} and len(p) < len(r.equity)
    assert p[["price", "slippage", "funding", "fees"]].sum().sum() == pytest.approx(r.equity.iloc[-1] - r.capital.sum())
    assert list(r.pnl("instrument").index) == [r.fills.instrument[0]]


@pytest.mark.parametrize("made", [crossed, in_coin, hedged])
def test_the_frames_for_the_backtest_service_reconcile(made):
    """As the service does it: a fill is in the first row at or after it."""
    r = made()
    positions, fills = frames(r)
    parts = positions[["pnl_price", "pnl_impact", "pnl_funding", "pnl_fees"]].sum().sum()
    assert parts == pytest.approx(r.equity.iloc[-1] - r.capital.sum())
    ends = pd.DatetimeIndex(r.equity.index.tz_localize("UTC"))
    fills["end"] = ends[ends.searchsorted(fills.ts)]
    theirs = fills.groupby(["end", "venue", "symbol"])[["notional", "fee"]].sum().rename_axis(["ts", "venue", "symbol"])
    ours = positions.dropna(subset="venue").set_index(["ts", "venue", "symbol"])[["traded", "pnl_fees"]]
    assert ours.index.is_unique and (positions.ts > r.start.tz_localize("UTC")).all()
    both = ours.join(theirs).fillna(0.0)
    np.testing.assert_allclose(both.traded, both.notional, rtol=1e-9)
    np.testing.assert_allclose(both.pnl_fees, both.fee, rtol=1e-9, atol=1e-9)


def test_it_prints_and_draws():
    r = crossed()
    text = str(r)
    assert len(text.splitlines()) <= 10 and "filled on bars" in text and "slippage -" in text
    assert "no slippage" in str(simulate(Cross(), market(3000, 3), *SPAN))
    pytest.importorskip("matplotlib")
    assert len(r.plot().axes) == 4


def test_pnl_by_groups():
    r = crossed()
    a, b, c = r.pnl(by="instrument").index
    pairs = r.pnl(by={"b/a": {b: 1.0, a: -1.0}, "none": [], "c": [c]})
    assert pairs.index.tolist() == ["b/a", "none", "c"] and (pairs.loc["none"] == 0).all()
    assert pairs.loc["b/a"].to_dict() == pytest.approx(r.pnl(by="instrument").loc[[a, b]].sum().to_dict())
    with pytest.raises(ValueError, match="nobody knows whose"):
        r.pnl(by={"b/a": [b, a], "c/a": [c, a]})
    with pytest.raises(LookupError, match="X:D of d was not in this run"):
        r.pnl(by={"d": ["X:D"]})


def test_long_parameters_are_cut_in_print():
    r = replace(crossed(), about={"run": {"strategy": "x:Big", "parameters": {"names": "A" * 5000}}})
    line = next(line for line in str(r).splitlines() if line.startswith("Big("))
    assert len(line) < 400 and line.endswith(" ...")


def test_a_comparison_has_the_metrics_of_both():
    r = crossed()
    c = compare(r, r)
    assert (c.metrics.change.dropna() == 0).all() and (c.pnl.change == 0).all() and c.fills.same.all()


class Why(IntEnum):
    ENTRY = 1
    EXIT = 2


def test_fills_say_the_names_of_tags():
    class Named(Strategy):
        def schedule(self):
            return Every("1h")

        def tags(self):
            return Why

        def decide(self, x, book, orders):
            hour = book.now() // 3_600_000_000_000 % 24
            if hour == 1:
                orders.target(0, 1.0, tag=Why.ENTRY)
            elif hour == 2:
                orders.target(0, 0.0, tag=Why.EXIT)
            elif hour == 3:
                orders.target(0, 1.0)
            elif hour == 4:
                orders.target(0, 0.0, tag=7)

    fills = simulate(Named(), market(3000, 1), "2024-01-01", "2024-01-01 12:00").fills
    assert fills.tag.tolist() == ["ENTRY", "EXIT", "", "7"]


def test_months_and_years_own_the_midnight_that_ends_them():
    result = simulate(Cross(), market(3000, 3, "1h"), "2024-01-01", "2024-03-01", report="1D")
    months, days = result.pnl(by="month"), result.pnl()
    assert [str(m) for m in months.index] == ["2024-01", "2024-02"]
    np.testing.assert_allclose(months.iloc[0], days.loc[:"2024-02-01 00:00"].sum())
    np.testing.assert_allclose(result.pnl(by="year").sum(axis=1), [days.to_numpy().sum()])
