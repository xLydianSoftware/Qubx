"""What stands beside a live run: its copy, its sinks, and how it ends. Trading waits for none of them."""

import asyncio
import fcntl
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
from qx.live.store import Record, Store

logger = logging.getLogger(__name__)

LOOK = 0.25  # seconds
EVERY = 60 * 10**9  # between two records of the account
OFTEN = 5 * 10**9  # between two looks at how it is
STUCK = 30 * 10**9  # without a look for so long, it is not ready
DEAD = 300 * 10**9  # nor for so long, alive: the first decision may have to compile
GROWS = ("account", "health")  # records that nobody needs for long
KEPT = 7 * 86_400 * 10**9  # how long they stay


NEVER = 2**62  # the id of a record that is in no journal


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
            self.control.ready, self.control.alive = self.ready, self.alive
        self._why = "its time is over"
        self._ready = (0, False)  # when it looked, and what it found
        self._broken: Exception | None = None

    @contextmanager
    def store(self) -> Generator[Store]:
        """
        The journal of the run, with everything beside it at work, until the run has ended and all has arrived. No other
        run can have it meanwhile.
        """
        with _alone(self.path):
            yield from self._at_work()

    def _at_work(self) -> Generator[Store]:
        if self.control:
            self.control.start()
        if self.copy:
            self.copy.recall(self.path)
        store = self._journal = Store(self.path)
        for one in self.deliveries:
            one.start()
        if self.copy:
            self.copy.start(self.path)
        unwritten = None
        try:
            yield store
        except KeyboardInterrupt:
            store.record(time_ns(), "stop", why="a person ended it")
            raise
        except Exception as why:
            about = {"error": type(causes(why)[0]).__name__, "message": "; ".join(map(str, causes(why)))}
            try:
                store.record(time_ns(), "error", **about)
            except sqlite3.Error:
                logger.exception("the journal cannot say how the run ended")
                unwritten = Record(NEVER, time_ns(), "error", about)
            raise
        else:
            store.record(time_ns(), "stop", why=self._why)
        finally:
            if self.control:
                self.control.stop()
            store.close()
            for one in self.deliveries:
                one.last = unwritten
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
                    places = [store.place(one.sink.name) or 0 for one in self.deliveries]
                    places += [self.copy.place] if self.copy else []
                    store.forget(GROWS, now - KEPT, min(places, default=store.newest()))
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

    def alive(self) -> bool:
        """The thread that trades goes on. While a run starts it has not begun to."""
        looked, _ = self._ready
        return not looked or time_ns() - looked < DEAD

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


@contextmanager
def _alone(path: str | Path) -> Generator[None]:
    """The lock is on a file of its own: SQLite loses its own when one who has the journal open opens it once more."""
    with Path(f"{path}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as why:
            raise RuntimeError(f"another run is using {path}") from why
        yield


def causes(why: BaseException) -> list[BaseException]:
    """The errors that a group is made of, or the one itself."""
    return [one for each in why.exceptions for one in causes(each)] if isinstance(why, BaseExceptionGroup) else [why]
