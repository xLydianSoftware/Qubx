"""What stands beside a run gets all of it, however the run ends."""

import asyncio
import os
import signal
import sqlite3
from time import time_ns
from types import SimpleNamespace
from typing import Any

import pytest
from qx import Strategy
from qx.live.beside import DEAD, Beside
from qx.live.copy import Overtaken
from qx.live.live import Live, Pulse
from qx.live.standing import standing
from qx.live.store import Store
from test_sinks import Kept, until


class Nothing(Strategy):
    pass


class Trades(Live):
    """A run that writes one record, and then ends or does what it is told to."""

    strategy, names, instruments, paused = Nothing(), (), (), False

    def __init__(self, store, then=None):
        self.store, self.then = store, then

    async def trade(self, stop):
        self.store.record(1, "decision")
        if self.then:
            self.then()
        await asyncio.sleep(0 if self.then is None else 30)

    def standing(self, t):
        return standing({"main": 1000.0}, {})

    def pulse(self, t):
        return Pulse(waiting=0, late=[], delay=None, connections={}, heard={})

    def orders(self):
        return []

    def act(self, does, note):
        raise NotImplementedError


def test_the_sinks_know_how_a_run_ended(tmp_path):
    sink = Kept()

    def run(then=None):
        beside = Beside(tmp_path / "s.db", "bot", sinks=[sink])
        with beside.store() as store:
            beside.run(Trades(store, then), 0)

    run()
    run(lambda: os.kill(os.getpid(), signal.SIGTERM))
    with pytest.raises(ZeroDivisionError):
        run(lambda: 1 / 0)
    assert [(r.kind, r.body) for r in sink.records if r.kind in ("stop", "error")] == [
        ("stop", {"why": "its time is over"}),
        ("stop", {"why": "SIGTERM"}),
        ("error", {"error": "ZeroDivisionError", "message": "division by zero"}),
    ]


def test_a_run_whose_name_is_taken_ends(tmp_path):
    beside = Beside(tmp_path / "s.db", "bot")
    copy: Any = SimpleNamespace(overtaken=None, stop=lambda: None, since=0.0, trouble=None, place=0)
    with pytest.raises(Overtaken), beside.store() as store:
        beside.copy = copy
        beside.run(Trades(store, lambda: setattr(copy, "overtaken", Overtaken("another"))), 0)


def test_two_sinks_need_two_names(tmp_path):
    with pytest.raises(ValueError, match="same name"):
        Beside(tmp_path / "s.db", "bot", sinks=[Kept(), Kept()])


def test_nobody_else_can_have_the_journal_of_a_run(tmp_path):
    with (
        Beside(tmp_path / "s.db", "bot").store(),
        pytest.raises(RuntimeError, match="another run"),
        Beside(tmp_path / "s.db", "bot").store(),
    ):
        pass
    with Beside(tmp_path / "s.db", "bot").store() as store:
        assert [r["kind"] for r in store.journal("stop", "error")] == ["stop"]


def test_the_cause_of_an_end_is_told_and_not_the_group_it_is_in(tmp_path):
    def group():
        raise ExceptionGroup("unhandled errors", [ExceptionGroup("more", [OSError("no network")]), ValueError("odd")])

    beside = Beside(tmp_path / "s.db", "bot")
    with pytest.raises(ExceptionGroup), beside.store() as store:
        beside.run(Trades(store, group), 0)
    (error,) = Store(tmp_path / "s.db").journal("error")
    assert (error["error"], error["message"]) == ("OSError", "no network; odd")


def test_a_full_disk_is_told_though_the_journal_cannot_say_so(tmp_path):
    sink = Kept()

    def fill():
        db = beside._journal._db
        db.execute(f"pragma max_page_count = {db.execute('pragma page_count').fetchone()[0]}")
        with beside._journal.step():
            beside._journal.record(1, "message", text="x" * 10**7)

    beside = Beside(tmp_path / "s.db", "bot", sinks=[sink])
    with pytest.raises(sqlite3.OperationalError, match="full"), beside.store() as store:
        beside.run(Trades(store, fill), 0)
    assert sink.records[-1].kind == "error" and "full" in sink.records[-1].body["message"]


def test_accounts_of_long_ago_are_forgotten_once_everybody_has_them(tmp_path):
    sink, path = Kept(), tmp_path / "s.db"
    store = Store(path)
    for kind in ("account", "health", "fill", "decision"):
        store.record(1, kind)
        store.record(time_ns(), kind)
    beside = Beside(path, "bot", sinks=[sink])
    store.reached(sink.name, 0)
    with beside.store() as store:
        until(lambda: store.place(sink.name) == 8)
        after_a_look = lambda: asyncio.get_running_loop().call_later(0.4, os.kill, os.getpid(), signal.SIGTERM)
        beside.run(Trades(store, after_a_look), 0)
        assert [r.id for r in store.after(0) if r.id <= 8] == [2, 4, 5, 6, 7, 8]
        store.reached("other", 0)
        store.forget(("fill",), time_ns(), 6)
        assert [r.id for r in store.after(0) if r.id <= 8] == [2, 4, 7, 8], "no further than that"


def test_a_run_that_stands_still_is_not_alive(tmp_path):
    beside = Beside(tmp_path / "s.db", "bot")
    assert beside.alive() and not beside.ready(), "it starts"
    beside._ready = (time_ns() - 60 * 10**9, True)
    assert beside.alive() and not beside.ready()
    beside._ready = (time_ns() - DEAD - 1, True)
    assert not beside.alive()
