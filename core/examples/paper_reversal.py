"""
A small strategy live on paper money: ten perpetuals against their own hour, more so against the trend of ten days.

    python examples/paper_reversal.py 6h run.db        trades from now on, for six hours
    python examples/paper_reversal.py compare run.db   the same hours simulated from the lake, decision by decision
"""

import logging
import sys
from typing import NamedTuple

import numpy as np
import pandas as pd
import qx
from qx import Stream
from qx.compare import same_fills
from qx.live.store import Store
from qx.ops import cs, ts

COINS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "LINK", "AVAX", "LTC")
UNIVERSE = [f"BINANCE.UM:{coin}USDT" for coin in COINS]
CAPITAL = 100_000.0


class Seen(NamedTuple):
    weight: qx.Floats


class Reversal(qx.Strategy[Seen]):
    def data(self) -> dict[str, Stream]:
        return {
            "px": Stream("ohlc", "1min", ("open", "high", "low", "close"), history="1D"),
            "slow": Stream("ohlc", "1h", ("close",), history="10D"),
        }

    def schedule(self) -> qx.Schedule:
        return qx.Every("5min")

    def signals(self, d: qx.Market) -> Seen:
        hour = ts.zscore(d.px.close, 60)
        trend = ts.zscore(d.slow.close, 240).at(d.px.end)
        return Seen(weight=cs.demean(-hour - 0.5 * trend).clip(-2, 2) / 20)

    def decide(self, x: Seen, book: qx.Book, orders: qx.Orders) -> None:
        for i in range(len(book.qty)):
            weight, price = x.weight[i], book.mark[i]
            # of the starting capital, so that no difference in equity moves an order
            if np.isfinite(weight * price) and abs(weight * CAPITAL - book.qty[i] * price) > 1000:
                orders.target(i, weight * CAPITAL / price)


# paper money pays no impact
RUN = qx.Run(Reversal(), UNIVERSE, CAPITAL, impact=None)


def compare(path: str) -> None:
    store = Store(path)
    decisions = pd.DataFrame(store.journal("decision"))
    fills = pd.DataFrame(store.journal("fill"))
    start, stop = pd.Timestamp(decisions.time.iloc[0] - 1), pd.Timestamp(decisions.time.iloc[-1])
    result = RUN.simulate(str(start), str(stop))
    both = same_fills(fills.assign(time=pd.to_datetime(fills.time)), result.fills)
    print(f"{len(decisions)} decisions, {(decisions.late.str.len() > 0).sum()} with late data")
    print(f"{len(fills)} fills live (a), {len(result.fills)} simulated (b), {both.same.sum()} the same")
    if len(rest := both[~both.same]):
        print(rest.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    compare(sys.argv[2]) if sys.argv[1] == "compare" else RUN.paper(path=sys.argv[2], duration=sys.argv[1])
