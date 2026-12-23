"""For whom a run on events gets quotes, trades and books: those it may trade or has something of, and no others."""

import logging
from collections.abc import Callable

import numpy as np

from qx.live.feed import EventFeed
from qx.live.running import Running
from qx.market import Market

logger = logging.getLogger(__name__)

GRACE = 900 * 10**9  # who is not needed any more is followed for so long, or it would come and go at the edge
PATIENCE = 5 * 10**9  # so long a decision waits for the first prices of a new member


class Following:
    """
    Needed are the members of the last decision, or at the start of now, what is held and what has orders. Before a
    decision its new members are followed, and it waits for their first prices. `window` gives the market of a time.
    """

    def __init__(self, running: Running, feed: EventFeed, window: Callable[[int], Market], now: int):
        self.running, self.feed, self.window = running, feed, window
        self._names = np.array(running.names)
        self._members = running.members(window(now), now)
        self._last = np.full(len(running.names), -1)  # when each was needed last; -1: it is not followed
        self._due: int | None = None  # the decision whose members these are
        self._asked = 0
        self._new = np.zeros(len(running.names), bool)

    def look(self, now: int) -> None:
        """Called all the time: orders and positions come between decisions too."""
        book, before = self.running.book, self._last >= 0
        self._last[self._members | (book["qty"] != 0) | (book["resting"] != 0)] = now
        self._last[now - self._last > GRACE] = -1
        if (before != (followed := self._last >= 0)).any() or not self._asked:
            self._asked = now
            self._new = followed & ~before
            self.feed.follow(self._names[followed].tolist())
            logger.info("%d of %d instruments are followed", followed.sum(), len(followed))

    def ready(self, due: int, now: int) -> bool:
        """Whether the decision of `due` can be made."""
        if due != self._due:
            self._due, self._members = due, self.running.members(self.window(due), due)
            self.look(now)
        return now - self._asked > PATIENCE or not (self._new & self._blind()).any()

    def blind(self) -> list[str]:
        """The members without any price: these are late."""
        return self._names[self._members & self._blind()].tolist()

    def _blind(self) -> np.ndarray:
        return np.isnan(self.running.book["bid"]) & np.isnan(self.running.book["ask"])
