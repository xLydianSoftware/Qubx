"""What a strategy shows is kept of every decision, the same from plain and compiled code, in a simulation and live."""

from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from qx import Every, Floats, Panel, StatefulStrategy, Strategy, simulate
from qx.live.session import Session
from qx.live.store import Store
from qx.result import Result
from test_engine import market
from test_live import PaperVenue, window


class Seen(NamedTuple):
    close: Panel


class Legs(NamedTuple):
    size: Floats
    worth: Floats


class Shown(NamedTuple):
    held: float
    price: Floats
    calls: Floats
    legs: Legs


class Count(NamedTuple):
    calls: Floats


class Silent(StatefulStrategy[Seen, Count]):
    def schedule(self):
        return Every("4h")

    def signals(self, d):
        return Seen(d.px.close)

    def state(self, d):
        return Count(np.zeros(len(d.names)))

    def decide(self, x, book, orders, state):
        state.calls[:] += 1
        for i in range(len(book.qty)):
            orders.target(i, 2.0 if state.calls[i] % 2 else -1.0)


class Tells(Silent):
    def shows(self, x, book, state) -> Shown:
        return Shown(np.abs(book.qty).sum(), x.close, state.calls, Legs(book.qty, book.qty * book.mark))


class Plain(Strategy[Seen]):
    def schedule(self):
        return Every("1h")

    def signals(self, d):
        return Seen(d.px.close)

    def decide(self, x, book, orders):
        pass

    def shows(self, x, book) -> Count:
        return Count(x.close * 2)


@pytest.fixture(scope="module")
def m():
    return market(400, 3, "1h")


@pytest.fixture(scope="module")
def result(m):
    return simulate(Tells(), m, "2024-01-02", "2024-01-15", latency=None, report="1h")


def tables(shown):
    return [shown.held, shown.price, shown.calls, shown.legs.size, shown.legs.worth]


def test_a_result_has_a_row_for_every_decision(m, result):
    shown = result.shown
    assert isinstance(shown, Shown) and isinstance(shown.legs, Legs)
    times = shown.held.index
    assert len(times) == 13 * 6 and (np.diff(times) == pd.Timedelta("4h")).all()
    assert (shown.calls.iloc[:, 0] == np.arange(1, len(times) + 1)).all()
    close = m.bars.close.values[np.searchsorted(m.bars.end, times.as_unit("ns").asi8, side="right") - 1]
    np.testing.assert_array_equal(shown.price, close)
    assert list(shown.price) == list(m.names)
    pd.testing.assert_series_equal(shown.held, shown.legs.size.abs().sum(axis=1), check_freq=False)
    assert set(shown.legs.size.iloc[2:].stack()) == {2.0, -1.0}


def test_plain_and_compiled_show_the_same(m, result):
    plain = simulate(Tells(), m, "2024-01-02", "2024-01-15", latency=None, report="1h", compile=False)
    for one, other in zip(tables(plain.shown), tables(result.shown), strict=True):
        np.testing.assert_array_equal(one, other)


def test_it_changes_nothing_else(m, result):
    assert result.equity.equals(simulate(Silent(), m, "2024-01-02", "2024-01-15", latency=None, report="1h").equity)
    assert simulate(Plain(), m, "2024-01-02", "2024-01-03").shown.calls.shape == (24, 3)
    assert result.metrics.fills


def test_a_slice_and_a_saved_result_have_it_too(tmp_path, result):
    part = result.between("2024-01-03", "2024-01-04").shown
    assert [len(t) for t in tables(part)] == [6] * 5 and part.held.index[-1] == pd.Timestamp("2024-01-04")
    replace(result, about={}).save(tmp_path / "r")
    again: Any = Result.load(tmp_path / "r").shown
    assert again._fields == Shown._fields
    for one, other in zip(tables(again), tables(result.shown), strict=True):
        (pd.testing.assert_series_equal if isinstance(one, pd.Series) else pd.testing.assert_frame_equal)(
            one, other, check_freq=False
        )


def test_a_live_session_writes_down_what_the_simulation_shows(m, tmp_path):
    truth = simulate(Plain(), m, "2024-01-05", "2024-01-05 06:00").shown.calls
    store = Store(tmp_path / "s.db")
    session = Session(Plain(), window(m, 50), PaperVenue(m), store)
    session.start()
    for t in truth.index:
        session.decide(t.value)
    live = pd.DataFrame([r["each"]["calls"] for r in store.journal("shown")], truth.index)
    pd.testing.assert_frame_equal(live, truth, check_freq=False)


def test_what_it_shows_is_said_by_types(m):
    class Untold(Plain):
        def shows(self, x, book):
            return Count(x.close)

    with pytest.raises(TypeError, match="a NamedTuple of your own"):
        simulate(Untold(), m, "2024-01-02", "2024-01-03")

    class Never(Strategy):
        def shows(self, x, book) -> Count:
            return Count(book.qty)

    with pytest.raises(TypeError, match="after each decide"):
        Never().check()
