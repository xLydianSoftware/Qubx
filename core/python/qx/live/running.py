"""A strategy on the engine of a simulation that goes on as the market does: its events come in pieces."""

from collections.abc import Callable
from typing import Any

import numpy as np

from qx._kernel import Kernel
from qx.events import Events
from qx.live.contract import NOTHING
from qx.live.live import Does, Open, resting
from qx.live.store import packed, unpacked
from qx.market import Market
from qx.membership import rule
from qx.run import at_one_time, go_on, in_hand, in_rows
from qx.shown import Shown
from qx.simulate import Latency, columns_of, delays, signals_at, wakes
from qx.strategy import AnyStrategy, arrays, callbacks, has, remembered


class Running:
    """
    `market` gives the instruments and what the signals look back on. In pieces of any size the strategy does what
    `simulate` does with all events at once. With signals it hears of nothing until its first decision.
    """

    def __init__(
        self,
        strategy: AnyStrategy,
        market: Market,
        now: int,
        capital: float,
        latency: Latency = "0s",
        leverage: float = np.inf,
        queue: float | None = None,
    ):
        strategy.check()
        kinds, rows = wakes(strategy, market)
        if rows:
            raise ValueError(f"live, only events call on_data, not the rows of {', '.join(rows)}")
        if odd := [i.name for i in market.instruments if i.account != "main"]:
            raise ValueError(f"paper trading has one account, not one for {', '.join(odd)}")
        self.strategy, self.names, self.instruments = strategy, market.names, market.instruments
        self._x, signals = in_rows(signals_at(strategy, market, np.array([now])), [])
        self.kernel = Kernel(
            instruments=market.instruments,
            accounts=[0] * len(market.instruments),
            capital=[capital],
            converter=[None],
            prices=([], queue, kinds),
            rows=[],
            signals=[],
            cashflows=NOTHING,
            settlements=NOTHING,
            decisions=NOTHING[0],
            report_at=NOTHING[0],
            start=np.iinfo(np.int64).max if signals else now,
            stop=now,
            latency=delays(latency, market.names),
            leverage=[leverage],
            limits=[None],
            protection=[None],
            transfers=(0, 0.0, 0.0),
            notify_fills=has(strategy, "on_fill"),
            notify_orders=has(strategy, "on_order"),
        )
        self.book = self.kernel.book
        self._state: Any = remembered(strategy, market)[0]
        self._rule = rule(strategy, market)
        self._decided: int | None = None
        shows = callbacks(strategy).shows
        self._seen = Shown(shows, len(self.names), 1) if shows else None
        # compiles now, not when the first events wait
        self._run(now)

    def meet(self, events: Events, until: int) -> None:
        """Time passes to `until`, with all that happened and was seen since the last time."""
        self.kernel.feed(columns_of(events))
        self._run(until)

    def act(self, now: int, does: Does, look: bool = False) -> Any:
        """Somebody else's orders, and what they do to the state. `look`: nothing is changed."""
        book, orders = in_hand(self.kernel)
        before, first = {name: array.copy() for name, array in arrays(self._state).items()}, int(orders.next_id[0])
        kept = False
        try:
            answer = does(book, orders, *self._state)
            kept = not look
        finally:
            if not kept:
                orders.count[0], orders.next_id[0] = 0, first
                for name, array in before.items():
                    arrays(self._state)[name][...] = array
        if kept:
            self._run(now)
        return answer

    def orders(self) -> list[Open]:
        """Those that rest at the venue."""
        return [resting(self.names[order[0]], order) for order in self.kernel.resting]

    def decide(self, market: Market, due: int, now: int) -> Any:
        """The decision of `due`, on what `market` knew then. Its orders leave `now`. Returns what it shows, or None."""
        self._decided = int(due)
        self._x = at_one_time(signals_at(self.strategy, market, np.array([due])))
        self.kernel.decide_at(now)
        if self._seen is None:
            self._run(now)
            return None
        self._seen.count[0] = 0
        self._run(now)
        return self._seen.last()

    def pay(self, time: int, rates: dict[str, float]) -> None:
        """Funding, for what is held at `time`."""
        which = np.array([self.names.index(name) for name in rates], np.int64)
        self.kernel.pay((np.full(len(rates), time), which, np.array(list(rates.values()), float)))

    def kept(self) -> dict[str, Any]:
        """What `resume` of another process needs."""
        return {
            "names": self.names,
            "decided": self._decided,
            "state": {name: _written(array) for name, array in arrays(self._state).items()},
            "engine": packed(self.kernel.kept()),
        }

    def resume(self, kept: dict[str, Any], window: Callable[[int], Market]) -> None:
        """
        Goes on where another one stopped; `window` gives the market of its last decision. The books begin unknown: an
        order that rests keeps its place, and fills by what they show first.
        """
        if tuple(kept["names"]) != self.names:
            raise ValueError(f"the run began with {', '.join(kept['names'])}, not with {', '.join(self.names)}")
        self.kernel.resume(unpacked(kept["engine"]))
        for name, saved in kept["state"].items():
            _read(arrays(self._state)[name], saved)
        if (due := kept["decided"]) is not None:
            self._decided = int(due)
            self._x = at_one_time(signals_at(self.strategy, window(due), np.array([due])))

    def _run(self, until: int) -> None:
        self.kernel.run_until(until)
        go_on(self.strategy, self.kernel, self._x, self._state, self._rule, shown=self._seen)


def _written(array: np.ndarray) -> Any:
    """For JSON. Records column by column: as rows JSON makes lists of them, which cannot be read back."""
    names = array.dtype.names
    return {name: array[name].tolist() for name in names} if names else array.tolist()


def _read(array: np.ndarray, written: Any) -> None:
    if array.dtype.names:
        for name in array.dtype.names:
            array[name] = written[name]
    else:
        array[...] = written
