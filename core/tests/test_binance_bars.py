"""What the venue's answers become."""

import asyncio

import msgspec
import numpy as np
from qx.live import binance
from qx.live.rest import Rest

MINUTE = 60_000  # ms


class Slow(Rest):
    """An answer of one bar that is over and one that is not, and which ends before the answer is there."""

    def __init__(self, clock: list[int]):
        super().__init__("", lambda headers: 0.0)
        self.clock = clock

    async def insist[T](self, path: str, kind: type[T], **params: str | int) -> T:
        bars = [[start, 1, 1, 1, 1, 1, start + MINUTE - 1, 1, 1, 1, 1, 0] for start in (0, MINUTE)]
        self.clock[0] = 2 * MINUTE + 300
        return msgspec.convert(bars, kind)


def test_a_bar_that_ends_while_the_answer_is_on_its_way_is_not_over(monkeypatch):
    clock = [2 * MINUTE - 200]
    monkeypatch.setattr(binance, "_now", lambda: clock[0] * 1_000_000)
    bars = asyncio.run(binance._bars(Slow(clock), "AUSDT", "1m", 0))
    np.testing.assert_array_equal(bars[:, 0], [0])
