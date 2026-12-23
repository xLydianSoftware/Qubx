"""Events per second of the engine: `python bench/events.py [million events]`."""

import sys
import time
from collections.abc import Sequence

import numpy as np
from qx import Book, Event, Instrument, Market, Orders, Strategy, simulate
from qx.events import QUOTE, merge, quotes, trades

START, STOP = "2024-01-01", "2024-01-02"
T0, DAY = 1_704_067_200_000_000_000, 86_400_000_000_000


class Idle(Strategy):
    """Never called."""


class Watch(Idle):
    """Called for every quote, does nothing."""

    def wakes(self, d: Market) -> dict[int | str, Sequence[int] | None]:
        return {QUOTE: range(len(d.instruments))}

    def on_data(self, event: Event, x: None, book: Book, orders: Orders) -> None:
        pass


class Maker(Watch):
    """Quotes a tick around every instrument's mid at each of its quotes, and leans against its position."""

    def on_data(self, event: Event, x: None, book: Book, orders: Orders) -> None:
        i = event.instrument
        lean = 0.01 * book.qty[i]
        orders.quote(i, book.bid[i] - lean, 1.0, book.ask[i] - lean, 1.0)


def market(rows: int, n: int, seed: int = 0) -> Market:
    """Two rows per quote and one trade in ten, in random order over `n` instruments, seen 1 to 3 ms late."""
    rng = np.random.default_rng(seed)
    count = int(rows * 0.45)
    time_ = np.sort(rng.integers(T0, T0 + DAY, count))
    i = rng.integers(0, n, count)
    mid = np.round(100 + np.cumsum(rng.choice([-0.01, 0.0, 0.01], count)), 2)
    size = lambda k: rng.integers(1, 50, k).astype(float)
    late = lambda t: t + rng.integers(1_000_000, 3_000_000, len(t))
    book = quotes(time_, i, mid - 0.01, size(count), mid + 0.01, size(count), late(time_))
    k = np.sort(rng.integers(0, count, rows - 2 * count))
    side = rng.choice([-1, 1], len(k))
    prints = trades(time_[k] + 1000, i[k], side, mid[k] + 0.01 * side, size(len(k)), late(time_[k] + 1000))
    names = [Instrument(f"X:C{j}", tick=0.01, lot=1.0, taker=0.0005, maker=0.0002) for j in range(n)]
    return Market(tuple(names), merge(book, prints), {})


if __name__ == "__main__":
    rows = int(float(sys.argv[1]) * 1e6) if len(sys.argv) > 1 else 5_000_000
    print(f"{rows / 1e6:g} M rows a run; best of 3, in M rows/s")
    print(f"{'instruments':>12}{'idle':>8}{'watch':>8}{'maker':>8}{'fills':>10}")
    small = market(10_000, 1)
    for strategy in (Idle(), Watch(), Maker()):
        simulate(strategy, small, START, STOP)
    for n in (1, 10, 100, 1000):
        m = market(rows, n)
        speeds = []
        for strategy in (Idle(), Watch(), Maker()):
            took = []
            for _ in range(3):
                t = time.perf_counter()
                r = simulate(strategy, m, START, STOP, latency=("2ms", "1ms"))
                took.append(time.perf_counter() - t)
            speeds.append(rows / min(took) / 1e6)
        print(f"{n:>12}{speeds[0]:>8.1f}{speeds[1]:>8.1f}{speeds[2]:>8.1f}{len(r.fills):>10}")
