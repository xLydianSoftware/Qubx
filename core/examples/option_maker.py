"""
A market maker in options: quotes around a fitted smile, leans against what it holds, hedges with a perpetual.

`python examples/option_maker.py` runs it on made-up quotes and trades of three expiries.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from qx import Book, Event, Every, Fill, Floats, Ints, Market, Orders, Schedule, StatefulStrategy, simulate
from qx.events import MARK
from qx.options import black, implied_vol, years_to


class Contracts(NamedTuple):
    right: Ints
    expiry: Ints
    strike: Floats
    futures: Ints
    options: Ints
    perp: int


class State(NamedTuple):
    vol: Floats
    delta: Floats
    priced_at: Floats
    middle: Floats


@dataclass(frozen=True)
class OptionMaker(StatefulStrategy[Contracts, State]):
    """
    Every expiry needs a future of the same expiry in the market: its mark is the forward of the options. All of it is
    in one account. When that may not send every quote, the ones furthest from what we want go first.
    """

    edge: float = 0.01  # volatility we ask over the smile, and bid under it
    lean: float = 0.002  # volatility a coin of position moves both quotes
    size: float = 1.0  # coins a quote
    limit: float = 5.0  # coins held of one contract
    shortest: float = 1 / 365  # years to expiry we still quote
    move: float = 2e-4  # of a forward before its options get new prices
    hedge: float = 0.1  # coins of delta we leave open
    spare: float = 5.0  # quotes we could send but do not, so that a hedge can

    def schedule(self) -> Schedule:
        return Every("1min")

    def state(self, d: Market) -> State:
        unknown = np.full(len(d.names), np.nan)
        return State(vol=unknown, delta=np.zeros(len(d.names)), priced_at=unknown.copy(), middle=unknown.copy())

    def signals(self, d: Market) -> Contracts:
        kinds = [(i.right, i.expiry or 0, i.strike or 0.0) for i in d.instruments]
        right, expiry, strike = (np.array(column) for column in zip(*kinds, strict=True))
        return Contracts(
            right=right,
            expiry=expiry,
            strike=strike,
            futures=np.flatnonzero((right == 0) & (expiry > 0)),
            options=np.flatnonzero(right),
            perp=int(np.flatnonzero(expiry == 0)[0]),
        )

    def wakes(self, d: Market) -> dict[int | str, Sequence[int] | None]:
        return {MARK: [k for k, i in enumerate(d.instruments) if i.expiry and not i.right]}

    def decide(self, x: Contracts, book: Book, orders: Orders, state: State) -> None:
        for future in x.futures:
            if x.expiry[future] > book.now() and book.mark[future] > 0:
                fit(future, x, book, state)
                self._quote(future, x, book, orders, state)
        self._hedge(x, book, orders, state)

    def on_data(self, event: Event, x: Contracts, book: Book, orders: Orders, state: State) -> None:
        if not abs(event.price / state.priced_at[event.instrument] - 1) <= self.move:
            self._quote(event.instrument, x, book, orders, state)

    def on_fill(self, fill: Fill, x: Contracts, book: Book, orders: Orders, state: State) -> None:
        if x.right[fill.instrument]:
            self._hedge(x, book, orders, state)

    def _quote(self, future: int, x: Contracts, book: Book, orders: Orders, state: State) -> None:
        """New quotes for one expiry, at best next to the best ones: a side the market leaves empty stays empty."""
        room = book.quotes_left[0] - orders.count[0] // 2 - self.spare
        state.priced_at[future] = np.nan
        if room < 1:
            return
        forward, years = book.mark[future], years_to(x.expiry[future], book.now())
        options = np.flatnonzero((x.expiry == x.expiry[future]) & (x.right != 0))
        wanted = np.full((len(options), 2), np.nan)
        for n, i in enumerate(options):
            strike, right, vol = x.strike[i], x.right[i], state.vol[i] - self.lean * book.qty[i]
            if vol > self.edge:
                state.delta[i] = black(forward, strike, years, vol, right).delta
                wanted[n, 0] = black(forward, strike, years, vol - self.edge, right).price / forward
                wanted[n, 1] = black(forward, strike, years, vol + self.edge, right).price / forward
        middle = 0.5 * (wanted[:, 0] + wanted[:, 1])
        off = np.abs(middle - state.middle[options])
        size = np.zeros(len(options))
        if years > self.shortest:
            size[np.abs(np.abs(state.delta[options]) - 0.5) < 0.45] = self.size
        off[np.isnan(off) | (book.resting[options] == 0) & (size > 0)] = np.inf  # new, or withdrawn by the venue
        off[np.isnan(middle)] = -1.0
        if room >= (off > self.move).sum():  # a move of the forward changes no price in coins by more
            state.priced_at[future] = forward
        for n in np.argsort(-off)[: int(min(room, len(options)))]:
            i, (bid, ask) = options[n], wanted[n]
            if off[n] <= 0:
                break
            state.middle[i] = middle[n]
            buy = size[n] if book.qty[i] < self.limit else 0.0
            sell = size[n] if book.qty[i] > -self.limit else 0.0
            orders.quote(i, np.minimum(bid, book.bid[i]), buy, np.maximum(ask, book.ask[i]), sell)

    def _hedge(self, x: Contracts, book: Book, orders: Orders, state: State) -> None:
        """An option is worth `price / forward` coins: with the forward that moves by delta less itself."""
        coins = 0.0
        for i in x.options:
            if book.qty[i] != 0:
                coins += book.qty[i] * (state.delta[i] - book.mark[i])
        price = book.mark[x.perp]
        if abs(coins + book.qty[x.perp] / price) > self.hedge:
            orders.target(x.perp, -coins * price)


@njit
def fit(future: int, x: Contracts, book: Book, state: State) -> None:
    """Each option's volatility: that of the quotes around its strike. The near ones and those with a small spread count
    most: a wide quote says little, and its middle jumps."""
    options = np.flatnonzero((x.expiry == x.expiry[future]) & (x.right != 0))
    forward, years = book.mark[future], years_to(x.expiry[future], book.now())
    vols, spreads = np.empty(len(options)), np.empty(len(options))
    for n, i in enumerate(options):
        strike, right = x.strike[i], float(x.right[i])
        low = implied_vol(book.bid[i] * forward, forward, strike, years, right)
        high = implied_vol(book.ask[i] * forward, forward, strike, years, right)
        vols[n], spreads[n] = 0.5 * (low + high), high - low
    known = ~np.isnan(vols)
    if known.any():
        place = np.log(x.strike[options] / forward) / np.sqrt(years)
        trust = 1 / (0.01 + spreads[known]) ** 2
        for n, i in enumerate(options):
            weight = trust / (0.01 + (place[known] - place[n]) ** 2) ** 2
            state.vol[i] = (weight * vols[known]).sum() / weight.sum()


if __name__ == "__main__":
    from option_market import made_up

    result = simulate(
        OptionMaker(),
        made_up(),
        "2026-01-05 00:00:10",
        "2026-01-06",
        capital={"BTC": 10.0},
        latency=("5ms", "5ms"),
        report="1h",
    )
    print(result.fills.groupby(["instrument", "maker"], observed=True).qty.agg(["count", "sum"]))
    print(result)
