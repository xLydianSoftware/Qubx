"""Orders are safe on disk before they go out, so the venue has none that the journal lacks."""

import logging
from collections.abc import Iterable
from dataclasses import asdict, fields

from qx.live.store import Store
from qx.live.venue import Command, Venue

logger = logging.getLogger(__name__)

PLACE = "venue"  # its place in the journal: up to where it has all orders
LAPSE = 5 * 60 * 10**9  # an order that has not gone out for so long, as nothing ran, never does


class Outbox:
    """`write` in the step of a decision, `send` once that is over, `settle` when a run starts."""

    def __init__(self, store: Store, venue: Venue, read_only: bool):
        self.store, self.venue, self.read_only = store, venue, read_only

    def write(self, t: int, commands: Iterable[Command], marks: dict[str, float], equity: float) -> None:
        for c in commands:
            about = {"mark": marks[c.instrument], "equity": equity, "sent": not self.read_only}
            self.store.record(t, "order", **asdict(c), **about)

    def send(self) -> None:
        """What was written since the last time."""
        waiting, last = self._waiting()
        if waiting:
            self.venue.send([command for _, command in waiting])
        self.store.reached(PLACE, last)

    def settle(self, now: int) -> None:
        """
        The last run may have died before its orders went out, or before it knew that they had. The venue is asked for
        each. Of a cancel it cannot say whether it came; that goes again, however old: it ends only older orders.
        """
        if self.store.place(PLACE) is None:
            self.store.reached(PLACE, self.store.newest())
        waiting, last = self._waiting()
        if not waiting:
            return
        there = self.venue.arrived([c.id for _, c in waiting if not c.cancels])
        lost = [(c, c.cancels or now - time <= LAPSE) for time, c in waiting if c.id not in there]
        self.venue.send([c for c, goes in lost if goes])
        if old := [c for c, goes in lost if not goes]:
            names = ", ".join(sorted({c.instrument for c in old}))
            text = f"{len(old)} orders never went out and are too old now, so what is held may not be meant: {names}"
            logger.warning(text)
            self.store.record(now, "message", text=text, lapsed=[c.id for c in old])
        self.store.reached(PLACE, last)

    def _waiting(self) -> tuple[list[tuple[int, Command]], int]:
        """Orders of which the venue may not know, with their times; and the last record there is."""
        records, last = self.store.after(self.store.place(PLACE) or 0, most=-1), self.store.newest()
        orders = [r for r in records if r.kind == "order" and r.body["sent"]]
        return [(r.time, Command(**{f.name: r.body[f.name] for f in fields(Command)})) for r in orders], last
