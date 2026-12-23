"""Brings the journal of a live run to where people and other programs look: databases, streams, chats."""

import logging
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Protocol, runtime_checkable

from qx.live.store import Record, Store

logger = logging.getLogger(__name__)

POLL = 0.25
WAITS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
SAID = 30.0  # seconds between two messages about the same trouble


class Sink(Protocol):
    name: str  # its place in the journal is kept under this name

    def write(self, records: list[Record]) -> None:
        """
        Delivers all of them or raises; then the same ones come again, perhaps with more. It runs on a thread of its
        own and may take its time, but must not wait forever: give every connection a time-out.
        """

    def close(self) -> None: ...


@runtime_checkable
class Exports(Protocol):
    """A sink that others follow."""

    @property
    def exports(self) -> dict[str, list[str]]:
        """Its streams by kind: signals, targets, position_changes."""
        ...


class Delivery:
    """
    One sink and its thread, which nothing in the run ever waits for. After a failure it goes on where it was, also in
    the next run. A sink that is new to the journal begins with what is written from its start on.
    """

    def __init__(self, path: str | Path, sink: Sink, waits: tuple[float, ...] = WAITS):
        self.path, self.sink, self.waits = path, sink, waits
        self.trouble: str | None = None  # why the last delivery failed
        self.since = monotonic()  # when it last had delivered everything, by the clock of `monotonic`
        self._stop = Event()
        self._thread = Thread(target=self._run, name=f"sink {sink.name}", daemon=True)

    def start(self) -> None:
        store = Store(self.path)
        if store.place(self.sink.name) is None:
            store.reached(self.sink.name, store.newest())
        store.close()
        self._thread.start()

    def stop(self, within: float = 5.0) -> None:
        """Delivers what is there. What takes longer, or fails now, the next run delivers."""
        self._stop.set()
        self._thread.join(within)
        if self._thread.is_alive() or self.trouble:
            logger.warning("%s has not delivered everything: %s", self.sink.name, self.trouble or "it takes too long")

    def _run(self) -> None:
        store = Store(self.path, safe=False)
        place = store.place(self.sink.name)
        assert place is not None
        failed, said = 0, 0.0
        while True:
            last = self._stop.is_set()
            try:
                while records := store.after(place):
                    self.sink.write(records)
                    place = records[-1].id
                    store.reached(self.sink.name, place)
                    failed, self.trouble = 0, None
                self.since = monotonic()
            except Exception as why:
                failed, self.trouble = failed + 1, f"{type(why).__name__}: {why}"
                if monotonic() - said > SAID:
                    said = monotonic()
                    logger.warning("%s: %s; it goes on from record %d", self.sink.name, self.trouble, place + 1)
            if last:
                break
            self._stop.wait(self.waits[min(failed, len(self.waits)) - 1] if failed else POLL)
        self.sink.close()
        store.close()
