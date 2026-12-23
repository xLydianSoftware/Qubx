"""What stands beside a live run: its copy, its sinks, and how it ends. Trading waits for none of them."""

import asyncio
import logging
import signal
import sqlite3
from collections.abc import Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from threading import current_thread, main_thread
from time import monotonic, time_ns
from typing import Any

from qx.live import seen
from qx.live.control import Actions, Control
from qx.live.live import Live
from qx.live.sinks import Delivery, Exports, Sink
from qx.live.store import Store

logger = logging.getLogger(__name__)

LOOK = 0.25  # seconds
EVERY = 60 * 10**9  # between two records of the account
OFTEN = 5 * 10**9  # between two looks at how it is
STUCK = 30 * 10**9  # without a look for so long, it is not ready


class Beside:
    """
    `copy`: the url of a Redis that keeps all of the run called `name`, so that it can go on anywhere.
    `control`: where its control server listens, as "8080" or "0.0.0.0:8080".
    """

    def __init__(
        self,
        path: str | Path,
        name: str,
        copy: str | None = None,
        sinks: Sequence[Sink] = (),
        control: str | None = None,
    ):
        if len({sink.name for sink in sinks}) < len(sinks):
            raise ValueError("two sinks have the same name, under which the place of each is kept")
        self.path, self.name, self.copy = path, name, None
        if copy is not None:
            from qx.live.copy import Copy  # needs the redis package

            self.copy = Copy(copy, name)
        self.deliveries = [Delivery(path, sink) for sink in sinks]
        self.control = Control(control, name) if control else None
        if self.control:
            self.control.ready = self.ready
        self._why = "its time is over"
        self._ready = (0, False)  # when it looked, and what it found
        self._broken: Exception | None = None

    @contextmanager
    def store(self) -> Generator[Store]:
        """The journal of the run, with everything beside it at work, until the run has ended and all has arrived."""
        if self.control:
            self.control.start()
        if self.copy:
            self.copy.recall(self.path)
        store = self._journal = Store(self.path)
        for one in self.deliveries:
            one.start()
        if self.copy:
            self.copy.start(self.path)
        try:
            yield store
        except KeyboardInterrupt:
            store.record(time_ns(), "stop", why="a person ended it")
            raise
        except Exception as why:
            store.record(time_ns(), "error", error=type(why).__name__, message=str(why))
            raise
        else:
            store.record(time_ns(), "stop", why=self._why)
        finally:
            if self.control:
                self.control.stop()
            store.close()
            for one in self.deliveries:
                one.stop()
            if self.copy:
                self.copy.stop()  # the last, so that it knows how far the sinks are

    def run(self, live: Live, stop: int) -> None:
        """Until then, or it is told to end (SIGTERM), or another run has taken our name."""
        asyncio.run(self._run(live, stop))

    async def _run(self, live: Live, stop: int) -> None:
        loop, store, started = asyncio.get_running_loop(), self._journal, time_ns()
        actions = Actions(live, store)
        info = seen.info(live.strategy, started, self._exports())
        task = asyncio.create_task(live.trade(stop))

        def told() -> None:
            self._why = "SIGTERM"
            task.cancel()

        if current_thread() is main_thread():
            loop.add_signal_handler(signal.SIGTERM, told)
        if self.control:
            self.control.listed = [action.described() for action in actions.known.values()]
            self.control.ask = lambda name, params: self._ask(loop, actions, name, params)
        looked = written = 0
        while not task.done():
            await asyncio.wait([task], timeout=LOOK)
            now = time_ns()
            if now - looked > OFTEN and not task.done():
                looked, health = now, self._health(live, now)
                if self.copy:
                    self.copy.seen = {"state": seen.state(live, now), "info": info}
                if now // EVERY > written:
                    written = now // EVERY
                    store.record(now, "account", **live.standing(now))
                    store.record(now, "health", **health)
            if why := self._broken or (self.copy.overtaken if self.copy else None):
                task.cancel()
                await asyncio.wait([task])
                raise why
        if not task.cancelled():
            task.result()

    def _health(self, live: Live, now: int) -> dict[str, Any]:
        """What else than the run itself is behind, for how many seconds, and why."""
        others = {one.sink.name: one for one in self.deliveries} | ({"copy": self.copy} if self.copy else {})
        behind = {name: round(monotonic() - one.since, 1) for name, one in others.items()}
        trouble = {name: one.trouble for name, one in others.items() if one.trouble}
        pulse = live.pulse(now)
        self._ready = (now, not pulse["late"] and "copy" not in trouble)
        about = {k: v for k, v in pulse.items() if k != "heard"}
        return {**about, "paused": live.paused, "behind": behind, "trouble": trouble}

    def ready(self) -> bool:
        """It trades, on data that are not late, and what it does is kept."""
        looked, fine = self._ready
        return fine and time_ns() - looked < STUCK

    def _exports(self) -> dict[str, list[str]]:
        return next((sink.exports for sink in (d.sink for d in self.deliveries) if isinstance(sink, Exports)), {})

    def _ask(self, loop: asyncio.AbstractEventLoop, actions: Actions, name: str, params: dict[str, Any]) -> Future[Any]:
        """Has the action done by the thread that trades, which is between two steps whenever it gets to this."""
        future: Future[Any] = Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(actions.run(name, params, time_ns()))
            except Exception as why:
                if isinstance(why, sqlite3.Error):
                    self._broken = why  # what the run has done is perhaps not what the journal says
                logger.warning("%s(%s): %s", name, params, why)
                future.set_exception(why)

        loop.call_soon_threadsafe(run)
        return future
