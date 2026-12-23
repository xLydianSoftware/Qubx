"""Instruments that an exchange lists while a run goes on: their data are fetched beside it, and it goes on with all."""

import asyncio
import logging
from collections.abc import Callable, Iterable

import pandas as pd

from qx.data import Instruments, Tail
from qx.live.feed import Feed

logger = logging.getLogger(__name__)

FRESH = "10min"  # listings are asked for again when they are older
PATIENCE = 600.0  # seconds that the data of a new market may take
PAUSE = 0.5

type Listen = Callable[[int], tuple[Tail, Feed]]


def listed_now(universe: Iterable[str], now: int) -> set[str]:
    """What the exchanges in a universe list. Instruments in it that are named one by one are no news."""
    known = Instruments(FRESH)
    return {x.name for name in universe if ":" not in name for x in known.listed(name, now, now + 1)}


class Joining:
    """A market with more instruments, whose feed runs from the start so that it can catch up with the one in use."""

    def __init__(self, tail: Tail, feed: Feed, news: Callable[[], None]):
        self.tail, self.feed = tail, feed
        self.listening = asyncio.create_task(feed.run(news))
        self.listening.add_done_callback(lambda task: news())

    async def caught_up(self, used: Callable[[], Tail], now: Callable[[], int]) -> None:
        """Returns when nothing is late here that is not late there too. Raises when that takes too long."""
        wait = pd.Timedelta(self.tail.gate.wait).value
        async with asyncio.timeout(PATIENCE):
            while self.tail.gate.open(t := now() - wait) - used().gate.open(t):
                if self.listening.done():
                    self.listening.result()
                await asyncio.sleep(PAUSE)

    async def stop(self) -> None:
        self.listening.cancel()
        await asyncio.wait([self.listening])


async def prepared(listen: Listen, met: int, news: Callable[[], None]) -> Joining:
    """`met`: up to when the orders of the run have met the bars."""
    return Joining(*await asyncio.to_thread(listen, met), news)
