"""
Three strategies that name their data: a column of the lake, whole rows as they come, and a file of one's own.

    python examples/any_data.py 2026-12-14 2026-12-16 folder      `folder` gets the file that the third one reads
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import qx

COINS = [f"BINANCE.UM:{coin}USDT" for coin in ("BTC", "ETH", "SOL")]


class Wanted(NamedTuple):
    notional: qx.Floats


class Streams(NamedTuple):
    forced: qx.Rows


class Crowded(qx.Strategy[Wanted]):
    """Against open interest that grew within the hour."""

    def data(self) -> dict[str, qx.Stream]:
        growth = qx.Stream("binance_perp.open_interest_1h.open_interest_pct_change")
        return {"px": qx.bars("1h"), "growth": growth}

    def schedule(self) -> qx.Schedule:
        return qx.Every("1h")

    def signals(self, d: qx.Market) -> Wanted:
        return Wanted(notional=-10_000 * np.sign(d.growth))

    def decide(self, x: Wanted, book: qx.Book, orders: qx.Orders) -> None:
        for i in range(len(book.qty)):
            if np.isfinite(x.notional[i] * book.mark[i]):
                orders.target(i, x.notional[i] / book.mark[i])


@dataclass(frozen=True)
class Forced(qx.Strategy[Streams]):
    """With a large liquidation, until the next one the other way."""

    least: float = 50_000.0

    def data(self) -> dict[str, qx.Stream]:
        return {"px": qx.bars("1min"), "forced": qx.Stream("binance_perp.liquidations")}

    def signals(self, d: qx.Market) -> Streams:
        return Streams(forced=d.forced.rows())

    def wakes(self, d: qx.Market) -> dict[int | str, Sequence[int] | None]:
        return {"forced": None}

    def on_data(self, event: qx.Event, x: Streams, book: qx.Book, orders: qx.Orders) -> None:
        side, value = x.forced.side[event.row], x.forced.price[event.row] * x.forced.size[event.row]
        if value > self.least:
            i = event.instrument
            orders.target(i, (10_000 if side == 0 else -10_000) / book.mark[i])


class Scored(qx.Strategy[Wanted]):
    """Follows a score per asset and day."""

    def data(self) -> dict[str, qx.Stream]:
        return {"px": qx.bars("1h"), "score": qx.Stream("mine:scores.score")}

    def schedule(self) -> qx.Schedule:
        return qx.Every("1D")

    def signals(self, d: qx.Market) -> Wanted:
        return Wanted(notional=10_000 * d.score)

    def decide(self, x: Wanted, book: qx.Book, orders: qx.Orders) -> None:
        for i in range(len(book.qty)):
            if np.isfinite(x.notional[i] * book.mark[i]):
                orders.target(i, x.notional[i] / book.mark[i])


if __name__ == "__main__":
    start, stop, folder = sys.argv[1:]
    days = pd.date_range(pd.Timestamp(start) - pd.Timedelta("1D"), stop, freq="1D")
    scores = pd.DataFrame({"date": days.repeat(3), "asset": ["BTC", "ETH", "SOL"] * len(days)})
    scores["score"] = np.random.default_rng(0).uniform(-1, 1, len(scores))
    Path(folder).mkdir(exist_ok=True)
    scores.to_parquet(Path(folder) / "scores.parquet")
    # a score is stamped with the day it was made from, and is known when that is over
    mine = {"mine": qx.Parquet(folder, stamps="1D")}
    for run in (qx.Run(Crowded(), COINS), qx.Run(Forced(), COINS), qx.Run(Scored(), COINS, sources=mine)):
        print(run.check(start, stop), "\n")
