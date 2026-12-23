"""What it costs to replace the quotes on 200 instruments: `python bench/quoting.py`."""

import time
from dataclasses import dataclass

from events import START, Idle, market
from qx import Book, Every, Orders, Schedule, simulate


@dataclass(frozen=True)
class Requote(Idle):
    """Quotes everything each second; `move` shifts all prices every time, `quote=0` only loops."""

    quote: bool = True
    move: float = 0.0

    def schedule(self) -> Schedule:
        return Every("1s")

    def decide(self, x: None, book: Book, orders: Orders) -> None:
        if not self.quote:
            return
        away = 10.0 + self.move * (book.now() // 1_000_000_000 % 2)
        for i in range(len(book.qty)):
            orders.quote(i, book.mark[i] - away, 1.0, book.mark[i] + away, 1.0)


STOP, DECISIONS = "2024-01-01 05:00", 18_000

if __name__ == "__main__":
    m = market(2_000, 200)
    cost = {}
    for name, strategy in {"none": Requote(False), "same": Requote(), "moved": Requote(move=1.0)}.items():
        simulate(strategy, m, START, STOP)
        t = time.perf_counter()
        simulate(strategy, m, START, STOP, latency="2ms")
        cost[name] = (time.perf_counter() - t) / DECISIONS * 1e6
    print(f"200 instruments, both sides: unchanged {cost['same'] - cost['none']:.1f} us, "
          f"moved {cost['moved'] - cost['none']:.1f} us")  # fmt: skip
