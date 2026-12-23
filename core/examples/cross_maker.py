"""
A market maker across two venues: quotes on one around the price of the other, and hedges there what trades.

`python examples/cross_maker.py` runs it on made-up quotes and trades, and says how long the hedge was missing.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from qx import (
    Book,
    Event,
    Every,
    Fill,
    Floats,
    Instrument,
    Ints,
    Market,
    Orders,
    Schedule,
    StatefulStrategy,
    simulate,
)
from qx.events import LEVEL, QUOTE, merge, quotes, trades
from qx.legs import unhedged

SECOND = 1_000_000_000


class Legs(NamedTuple):
    other: Ints  # the other leg of each instrument
    quoted: Ints


class State(NamedTuple):
    priced_at: Floats


@dataclass(frozen=True)
class CrossMaker(StatefulStrategy[Legs, State]):
    """`pairs`: the instrument to quote and the one to hedge it with, in the same units."""

    pairs: tuple[tuple[str, str], ...] = ()
    edge_bps: float = 6.0  # what we ask over the hedge's mid, and bid under it
    lean_bps: float = 2.0  # how far a full position moves both quotes
    move_bps: float = 0.5  # of the hedge's mid before we quote again
    size: float = 5_000.0  # money a quote
    limit: float = 20_000.0  # money held
    dust: float = 40.0  # money we leave open: more than a lot of the hedge

    def schedule(self) -> Schedule:
        return Every("1s")

    def state(self, d: Market) -> State:
        return State(priced_at=np.full(len(d.names), np.nan))

    def signals(self, d: Market) -> Legs:
        quoted, hedges = ([d.names.index(pair[side]) for pair in self.pairs] for side in (0, 1))
        other = np.full(len(d.names), -1)
        other[quoted], other[hedges] = hedges, quoted
        return Legs(other=other, quoted=np.array(quoted))

    def wakes(self, d: Market) -> dict[int | str, Sequence[int] | None]:
        hedges = [d.names.index(hedge) for _, hedge in self.pairs]
        return {QUOTE: hedges, LEVEL: hedges}

    def on_data(self, event: Event, x: Legs, book: Book, orders: Orders, state: State) -> None:
        hedge, i = event.instrument, x.other[event.instrument]
        fair = book.mark[hedge]
        if abs(fair / state.priced_at[i] - 1) * 1e4 < self.move_bps:
            return
        state.priced_at[i] = fair
        held = book.qty[i] * fair
        middle = fair * (1 - self.lean_bps * 1e-4 * held / self.limit)
        buy = self.size / fair if held < self.limit else 0.0
        sell = self.size / fair if held > -self.limit else 0.0
        orders.quote(i, middle * (1 - self.edge_bps * 1e-4), buy, middle * (1 + self.edge_bps * 1e-4), sell)

    def on_fill(self, fill: Fill, x: Legs, book: Book, orders: Orders, state: State) -> None:
        if (x.quoted == fill.instrument).any():
            orders.target(x.other[fill.instrument], -book.qty[fill.instrument])

    def decide(self, x: Legs, book: Book, orders: Orders, state: State) -> None:
        """Hedges what was too small for the other venue by itself."""
        for i in x.quoted:
            hedge = x.other[i]
            if abs(book.qty[i] + book.qty[hedge]) * book.mark[hedge] > self.dust:
                orders.target(hedge, -book.qty[i])


def made_up(seconds: int = 3600, seed: int = 0) -> Market:
    """One coin on both exchanges: SLOW follows FAST by 300 ms with a wider spread, and people take from it."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05").value
    n = 5 * seconds
    time = start + np.sort(rng.integers(0, seconds * SECOND, n))
    price = np.round(3000 * np.exp(np.cumsum(rng.normal(0, 2e-5, n))), 1)
    fast = quotes(time, 0, price - 0.1, 50.0, price + 0.1, 50.0, seen=time + 5_000_000)
    behind = time + 300_000_000
    slow = quotes(behind, 1, price - 1.5, 10.0, price + 1.5, 10.0, seen=behind + 60_000_000)
    k, side = np.sort(rng.integers(0, n, n // 20)), rng.choice([-1, 1], n // 20)
    taken = trades(behind[k] + 1_000_000, 1, side, price[k] + 2 * side, rng.integers(1, 60, len(k)) / 10)
    coins = (
        Instrument("FAST:ETH", tick=0.1, lot=0.01, taker=0.0004, maker=0.0, account="fast"),
        Instrument("SLOW:ETH", tick=0.1, lot=0.001, taker=0.0004, maker=0.0, account="slow"),
    )
    return Market(coins, merge(fast, slow, taken), {})


if __name__ == "__main__":
    result = simulate(
        CrossMaker(pairs=(("SLOW:ETH", "FAST:ETH"),)),
        made_up(),
        "2026-01-05",
        "2026-01-05 01:00",
        capital={"fast": 20_000.0, "slow": 20_000.0},
        latency={"FAST": ("5ms", "5ms"), "SLOW": ("60ms", "60ms")},
        leverage=3.0,
        report="1min",
    )
    print(result)
    print(unhedged(result, {"FAST:ETH": 1.0, "SLOW:ETH": 1.0}, tolerance=0.0101).describe().round(4))
