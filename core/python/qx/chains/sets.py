"""Sets of instruments: `U = exchanges.perps("BINANCE.UM", bars="1h")`."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Self

import numpy as np
import pandas as pd

from qx.chains import lengths
from qx.chains.costs import Costs
from qx.chains.expression import Constant, Expr, Leaving, Reads, inside
from qx.chains.fields import Home, Static
from qx.chains.values import Value, over_time, through
from qx.data import Fees
from qx.market import Instrument, Market
from qx.panel import Panel, Table


@dataclass(frozen=True, eq=False, repr=False)
class Instruments(Home):
    """
    What an exchange lists, also what is gone by now. `U["BTCUSDT"]` is one of them, whose values are the same for all
    others; `U[["BTCUSDT", "ETHUSDT"]]` are some; `U[condition]` those for which it holds, at each time.

    `bars`: how long its bars are. `history`: read at least so much before the start, for what remembers longer than
    its lengths say, such as `ffill()`.
    """

    def __post_init__(self):
        lengths.ns(self.bars), lengths.ns(self.history)

    def __getitem__(self, some: str | Iterable[str] | Expr) -> Self:
        if isinstance(some, Expr):
            return replace(self, condition=some if self.condition is None else self.condition & some)
        if self.condition is not None:
            raise ValueError("pick by name first, then by a condition: U[['A', 'B']][condition]")
        names = (some,) if isinstance(some, str) else tuple(some)
        names = tuple(name if ":" in name else f"{self.market}:{name}" for name in names)
        if self.picked and (unknown := [name for name in names if name not in self.picked]):
            raise LookupError(f"{', '.join(unknown)} is not in this set of {len(self.picked)}")
        return replace(self, picked=names, single=isinstance(some, str))

    def parts(self) -> tuple[Expr, ...]:
        return () if self.condition is None else (self.condition,)

    def sets(self) -> tuple[Expr, ...]:
        # as a condition of another value it is not what that is read off
        return ()

    def worth(self, r: Reads) -> Value:
        """Who is in it, at each time."""
        over = r.table(self.stream).close
        there = np.array([self._lists(x) for x in r.market.instruments])
        who = over.like(np.broadcast_to(there, over.shape))
        return who if self.condition is None else through(np.logical_and, who, r.holds(self.condition))

    def _lists(self, x: Instrument) -> bool:
        if self.picked:
            return x.name in self.picked
        return x.exchange == self.market and self.quoted in (None, x.quote) and x.expiry is None

    def names(self, start: str, stop: str) -> tuple[str, ...]:
        """All that it may hold at a time between: conditions on what never changes are looked at, others are not."""
        if self.picked:
            return self.picked
        from qx.chains.reading import Reading
        from qx.data.instruments import Instruments as Service

        first, last = pd.Timestamp(start).value, pd.Timestamp(stop).value
        found = [x for x in Service().listed(self.market, first, last) if x.kind == self.kind]
        found = [x for x in found if self.quoted in (None, x.quote)]
        if self.condition is not None and _never_changes(self.condition):
            one = Panel(np.ones((1, len(found))), np.array([last]), tuple(x.name for x in found))
            known = tuple(x.instrument(last, Fees(0.0, 0.0)) for x in found)
            r = Reading(Market(known, None, {}), Table("listed", {"close": one}, one.end))
            keep = over_time(r(self), "a set").values[0]
            found = [x for x, kept in zip(found, keep, strict=True) if kept]
        return tuple(x.name for x in found)

    def fees(self, maker: float, taker: float) -> Costs:
        """What its exchange charges, as shares of the notional."""
        return Costs({self.market: Fees(maker, taker)})

    def told(self, say: Callable[[Expr], str]) -> str:
        if self.picked:
            names = [name.partition(":")[2] for name in self.picked]
            many = names if len(names) < 4 else [*names[:2], f"... {len(names)} in all"]
            some = f"[{names[0] if self.single else ', '.join(many)}]"
        else:
            some = ""
        whole = f"{self.market}{some}"
        return whole if self.condition is None else f"{whole}[{say(self.condition)}]"


@dataclass(frozen=True, eq=False, repr=False)
class Stocks(Instruments):
    """Those of an exchange that no service of ours lists: `rules` are the tick, the lot and the least notional."""

    rules: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def names(self, start: str, stop: str) -> tuple[str, ...]:
        if not self.picked:
            raise ValueError(f"nobody lists the stocks of {self.market}: pick them, U[['AAPL', 'MSFT']]")
        return self.picked

    def traded(self, fees: Mapping[str, Fees]) -> tuple[str | Instrument, ...]:
        if self.market not in fees:
            raise ValueError(f"nobody knows the fees of {self.market}: costs(U.fees(maker=, taker=))")
        (tick, lot, least), fee = self.rules, fees[self.market]
        one = Instrument("", tick, lot, least, maker=fee.maker, taker=fee.taker, auctions=True)
        return tuple(replace(one, name=name) for name in self.names("", ""))


# as `leaves()` says it
POLICIES: dict[Leaving, Literal["close", "wait", "change"]] = {
    "wait_for_change": "change",
    "wait_for_close": "wait",
    "close": "close",
}


@dataclass(frozen=True, eq=False, repr=False)
class Members(Expr):
    """A universe, and what becomes of a position whose instrument leaves it."""

    of: Expr
    policy: Leaving

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"if_has_position_then({self.policy!r}): it can be {', '.join(POLICIES)}")

    def parts(self) -> tuple[Expr, ...]:
        return (self.of,)

    def worth(self, r: Reads) -> Value:
        return r(self.of)

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.if_has_position_then({self.policy!r})"


def _never_changes(x: Expr) -> bool:
    if isinstance(x, Static):
        return x.is_text()
    return isinstance(x, Constant) or (bool(x.parts()) and all(map(_never_changes, x.parts())))


class exchanges:
    """The sets there are to begin with."""

    @staticmethod
    def perps(exchange: str, quoted: str | None = "USDT", *, bars: str, history: str = "0s") -> Instruments:
        """The perpetuals of an exchange. `quoted`: in what; None: in anything."""
        return Instruments(exchange, quoted, "SWAP", bars, history)

    @staticmethod
    def stocks(
        exchange: str,
        calendar: str,
        *,
        prices: str,
        tick_size: float,
        lot_size: float,
        min_notional: float = 0.0,
        history: str = "0s",
    ) -> Stocks:
        """
        Stocks, picked by name: `exchanges.stocks("NASDAQ", "XNAS", prices="mine:daily", ...)[["AAPL", "MSFT"]]`.

        `calendar`: a MIC code. There is a bar for each of its sessions, and a length of "2d" is two sessions.
        `prices`: the table with their daily bars, dated by the day, of a source that the run is given:
        `chain.run(sources={"mine": Frames({"daily": frame}, "1D")})`.
        """
        rules = tick_size, lot_size, min_notional
        return Stocks(exchange, None, "STOCK", "1d", history, prices=prices, calendar=calendar, rules=rules)
