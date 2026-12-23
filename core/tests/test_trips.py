"""A row for each time an instrument held something. The amounts were worked out by hand."""

from enum import IntEnum

import numpy as np
import pandas as pd
import pytest
from qx import Cashflows
from test_bars import MIN, START
from test_bars import market as minutes
from test_bars import run as on_bars
from test_result import crossed, hedged, in_coin, liquidated

FEE = 0.001  # of the market's fills


class Why(IntEnum):
    ENTRY = 1
    EXIT = 2


def trade(*orders):
    return {minute: lambda b, o, qty=qty, tag=tag: o.market(0, qty, tag) for minute, qty, tag in orders}


def rising(minutes_of_it: int, **about):
    """The minute that opens at 100 + n closes there, and an order of minute n fills at the next one's open."""
    return minutes(*[(100 + n, 101 + n, 99 + n, 100 + n) for n in range(minutes_of_it)], **about)


@pytest.mark.parametrize("report", ["1min", "9min"])
def test_a_trip_ends_flat_or_on_the_other_side(report):
    """Also where a row of the report has all of them, and funding that only the short held for."""
    funding = Cashflows(np.array([START + 6 * MIN + MIN // 2]), np.array([0]), np.array([0.01]))
    script = trade((1, 1.0, 1), (2, 1.0, 0), (4, -5.0, 2), (6, 3.0, 2), (7, 1.0, 1))
    r = on_bars(rising(9, cashflows=funding), script, report=report)
    t, times = r.trips(), r.fills.time
    assert r.fills.price.tolist() == [102, 103, 105, 107, 108]
    assert t.side.tolist() == ["long", "short", "long"] and t.most.tolist() == [2.0, 3.0, 1.0]
    assert t.opened.tolist() == times[[0, 2, 4]].tolist() and t.closed.tolist() == [times[2], times[3], pd.NaT]
    assert t.lasted.tolist() == [times[2] - times[0], times[3] - times[2], r.equity.index[-1] - times[4]]
    assert t.entry.tolist() == [1, 2, 1] and t.exit.tolist() == [2, 2, 1]
    made = [
        (105 - 102) + (105 - 103) - FEE * (102 + 103 + 2 * 105),
        -3 * (107 - 105) - FEE * 3 * (105 + 107) + 0.01 * 3 * 106,
        -FEE * 108,
    ]
    assert t.pnl.tolist() == pytest.approx(made)
    assert sum(made) == pytest.approx(r.equity.iloc[-1] - r.capital.sum())
    assert "trips        2 closed, 50.0% won, average win +5, average loss -3, half within 0 days 00:02:30" in str(r)


def test_a_part_of_a_run_starts_with_what_was_held():
    r = on_bars(rising(9), trade((1, 2.0, 1), (5, -2.0, 2)))
    cut = pd.Timestamp(START + 4 * MIN)
    before = r.between(r.start, cut).trips().iloc[0]
    after = r.between(cut, r.equity.index[-1]).trips().iloc[0]
    whole = r.trips().iloc[0]
    assert "trips        1 closed, 100.0% won, average win +8, half within 0 days 00:04:00" in str(r)
    assert (after.opened, after.closed, after.most, after.entry, after.exit) == (cut, whole.closed, 2.0, "", 2)
    assert before.opened == whole.opened and pd.isna(before.closed)
    assert before.pnl + after.pnl == pytest.approx(whole.pnl)
    held = r.between(cut, cut + pd.Timedelta("1min")).trips()  # nothing traded in it
    assert held.pnl.tolist() == pytest.approx([2.0]) and held.closed.isna().all()


@pytest.mark.parametrize("made", [crossed, hedged, in_coin, liquidated])
def test_trips_add_up_to_the_pnl(made):
    r = made()
    t, by = r.trips(), r.pnl("instrument").sum(axis=1)
    assert t.groupby("instrument").pnl.sum().to_dict() == pytest.approx(by.to_dict(), abs=1e-6)
    last = t.drop_duplicates("instrument", keep="last").set_index("instrument").closed.isna()
    assert (last == (r.cells.qty.iloc[-1] != 0)[last.index]).all()


def test_no_trade_is_no_trip():
    r = on_bars(rising(4), {})
    assert len(r.trips()) == 0 and "trips" not in str(r)
