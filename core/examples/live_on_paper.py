"""
A run on paper that people watch and talk to, and that goes on wherever it is started. It wants two servers:

    docker run -d -p 6379:6379 redis:7-alpine
    docker run -d -p 9000:9000 questdb/questdb:9.1.0
    python live_on_paper.py 30min

Meanwhile, `curl localhost:8080/actions` lists what it can be asked, and http://localhost:9000 has the tables
qubx.metrics, qubx.deals, qubx.health and reversal_bands. Kill it, delete its file, and start it again: it still knows
what it holds, and why.
"""

import logging
import sys
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import qx
from qx import Book, Floats, Orders, bars, ta
from qx.live.questdb import QuestDB
from qx.live.streams import Streams

REDIS, QUESTDB = "redis://localhost:6379", "http://localhost:9000"
COINS = ["BINANCE.UM:BTCUSDT", "BINANCE.UM:ETHUSDT", "BINANCE.UM:SOLUSDT"]


class Seen(NamedTuple):
    away: Floats  # from the average, in deviations


class Held(NamedTuple):
    since: Floats  # decisions
    longest: Floats  # that it holds a position


class Bands(NamedTuple):
    """A table of its own."""

    away: Floats
    since: Floats


class Shown(NamedTuple):
    gross: float
    bands: Bands


@dataclass(frozen=True)
class Reversal(qx.StatefulStrategy[Seen, Held]):
    """Bets that a price far from its average comes back, for a while."""

    span: int = 30
    entry: float = 1.0
    size: float = 0.2

    def data(self):
        return {"px": bars("1min", history=f"{4 * self.span}min")}

    def schedule(self):
        return qx.Every("1min")

    def signals(self, d):
        close = d.px.close
        return Seen((close - ta.sma(close, self.span)) / ta.std(close, self.span))

    def state(self, d):
        return Held(np.zeros(len(d.names)), np.full(len(d.names), 15.0))

    def decide(self, x: Seen, book: Book, orders: Orders, state: Held) -> None:
        for i in range(len(book.qty)):
            state.since[i] = state.since[i] + 1 if book.qty[i] else 0
            if book.qty[i] and (state.since[i] >= state.longest[i] or x.away[i] * book.qty[i] > 0):
                orders.target(i, 0.0)
            elif not book.qty[i] and abs(x.away[i]) > self.entry:
                orders.target(i, -np.sign(x.away[i]) * self.size * book.total() / book.mark[i])

    def shows(self, x: Seen, book: Book, state: Held) -> Shown:
        return Shown(np.abs(book.qty * book.mark).sum() / book.total(), Bands(x.away, state.since))

    def says(self, shown: Shown, names: tuple[str, ...]) -> str | None:
        far = [name for name, away in zip(names, shown.bands.away, strict=True) if abs(away) > 4]
        return f"far from their average: {', '.join(far)}" if far else None

    @qx.action("Hold positions for at most so many minutes")
    def hold(self, state: Held, minutes: int) -> str:
        state.longest[:] = minutes
        return f"{minutes} minutes from now on"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    qx.Run(Reversal(), COINS, impact=None).paper(
        "live_on_paper.db",
        duration=sys.argv[1] if len(sys.argv) > 1 else "30min",
        name="reversal",
        copy=REDIS,
        sinks=[QuestDB(QUESTDB, {"bot_id": "reversal", "strategy": "reversal"}), Streams(REDIS, "reversal")],
        control="8080",
    )
