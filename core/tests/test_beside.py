"""What stands beside a run gets all of it, however the run ends."""

import asyncio
import os
import signal
from types import SimpleNamespace
from typing import Any

import pytest
from qx import Strategy
from qx.live.beside import Beside
from qx.live.copy import Overtaken
from qx.live.live import Live, Pulse
from qx.live.standing import standing
from test_sinks import Kept


class Nothing(Strategy):
    pass


class Trades(Live):
    """A run that writes one record, and then ends or does what it is told to."""

    strategy, names, paused = Nothing(), (), False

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
        return Pulse(waiting=0, late=[], delay=None, heard={})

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
    copy: Any = SimpleNamespace(overtaken=None, stop=lambda: None, since=0.0, trouble=None)
    with pytest.raises(Overtaken), beside.store() as store:
        beside.copy = copy
        beside.run(Trades(store, lambda: setattr(copy, "overtaken", Overtaken("another"))), 0)


def test_two_sinks_need_two_names(tmp_path):
    with pytest.raises(ValueError, match="same name"):
        Beside(tmp_path / "s.db", "bot", sinks=[Kept(), Kept()])
