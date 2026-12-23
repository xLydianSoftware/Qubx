"""A journal says what ran on it, and goes on only with the same strategy."""

from dataclasses import dataclass, make_dataclass
from typing import Any

import numpy as np
import pytest
from given import given
from qx import Every, StatefulStrategy, bars
from qx.live.begun import begin
from qx.live.running import Running
from qx.live.session import Session
from qx.live.store import Store
from test_engine import market
from test_live import PaperVenue, window
from test_running import START, a_market

M = market(200, 2)


@dataclass(frozen=True)
class Trend(StatefulStrategy):
    lookback: int = 30

    def data(self):
        return {"px": bars("1min")}

    def schedule(self):
        return Every("5min")

    def state(self, d):
        return given(old=np.zeros(len(d.names)), kept=np.zeros(len(d.names)))

    def decide(self, x, book, orders, state):
        state.kept[:] += 1.0


@dataclass(frozen=True)
class Renamed(Trend):
    """One part of its state has another name now."""

    def state(self, d):
        return given(new=np.full(len(d.names), 7.0), kept=np.zeros(len(d.names)))

    def saved_as(self):
        return "Trend"


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "s.db")


def started(store, strategy, t=0) -> list[str]:
    """What is told at this start."""
    before = len(store.journal("message"))
    store.record(t, "start", **begin(store, t, strategy, M.instruments))
    return [said["text"] for said in store.journal("message")[before:]]


def test_a_start_says_what_runs(store):
    assert started(store, Trend(40)) == []
    (start,) = store.journal("start")
    assert (start["strategy"], start["saved_as"], start["parameters"]) == (
        "test_begun:Trend",
        "Trend",
        {"lookback": 40},
    )
    assert "1min" in start["streams"]["px"] and start["code"].keys() == {"qx", "test_begun"}
    assert start["instruments"].keys() == set(M.names)


def test_what_changed_between_two_starts_is_told(store):
    started(store, Trend(30))
    assert started(store, Trend(30)) == []
    assert started(store, Trend(40)) == ["it goes on with changes: lookback: 30 -> 40"]


def test_another_strategy_does_not_take_over_a_journal(store):
    started(store, Trend())
    other: Any = make_dataclass("Trend", [], bases=(Trend,), frozen=True, module="test_live")
    with pytest.raises(ValueError, match="that of test_begun:Trend and this is test_live:Trend"):
        begin(store, 0, other(), M.instruments)
    elsewhere: Any = make_dataclass("Else", [], bases=(Trend,), frozen=True)
    with pytest.raises(ValueError, match="keeps the state of 'Trend'"):
        begin(store, 0, elsewhere(), M.instruments)
    assert started(store, Renamed()) == ["it goes on with changes: strategy: test_begun:Trend -> test_begun:Renamed"]


def test_a_name_that_the_journal_uses_itself_is_refused(store):
    taken: Any = make_dataclass("Taken", [], bases=(Trend,), namespace={"saved_as": lambda self: "paper"}, frozen=True)
    with pytest.raises(ValueError, match="uses itself"):
        begin(store, 0, taken(), M.instruments)


def test_state_that_a_strategy_has_no_more_is_told_and_the_rest_goes_on(store):
    venue, times = PaperVenue(M), M.px.end[[50, 60, 70]]
    for strategy in (Trend(), Renamed()):
        session = Session(strategy, window(M, 40), venue, store)
        session.start()
        for t in times:
            session.decide(int(t))
    (said,) = store.journal("message")
    assert said["text"] == "the strategy has no such state any more: old"
    kept: Any = store.load_state("Trend")
    assert set(kept["kept"].values()) == {6.0} and set(kept["new"].values()) == {7.0}


def test_so_it_is_on_events():
    m = a_market(0, 5)
    before, after = Running(Trend(), m, START, 1000.0), Running(Renamed(), m, START, 1000.0)
    before.decide(m, START, START + 1)
    lost = after.resume(before.kept(), lambda t: m)
    assert lost == {"old"} and after.kept()["state"] == {"new": [7.0, 7.0], "kept": [1.0, 1.0]}
