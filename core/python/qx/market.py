"""What can be asked for (streams) and what a run gets (a Market)."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd

from qx.events import LEVEL, Events
from qx.panel import Panel, Table
from qx.schedule import Schedule


@dataclass(frozen=True)
class Stream:
    """
    A table by name, e.g. `Stream("trade_flow", "15min")`. In a strategy's `data` a name alone does too:
    `{"funding": "some_venue.funding_1h.funding_rate"}`.

    `name`: `[source:]table[.column]`. With a column `d.x` is its Panel, without one a Table of all. A table of the lake
    is `namespace.table`; without the namespace it is each instrument's own venue's, or the one for all venues.
    `every`: the length of the bars, or a schedule: a bar goes from each of its times to the next. `Session("XNYS")`
    makes bars from close to close, `At("16:00", "America/New_York")` days that end in New York. None: the table's own
    rows, which `on_data` can get one by one.
    `columns`: read together at the start; others are read when first used.
    `history`: how much to read before the start of the run, e.g. "400D" for a slow average.
    `delay`: how long after its end a row can be known, when it is not what the catalog says.
    `how`: the rule for all columns in place of the table's own, over its finest rows: first, last, sum, min, max, avg,
    or count of the known values. A table that names no rule, such as funding payments, needs one.
    `where`: for a table with several rows per instrument and time, e.g. `{"metric": "market_cap"}`. With the column
    that says whose a row is, e.g. `{"symbol": "VIX"}`, it is one value for all instruments.
    `by`: whose a row is, if the table does not say it: `{"underlying": "asset"}` for a column that holds an
    instrument's asset, or its instrument (`EXCHANGE:SYMBOL`), symbol, base or coin. `{}`: nobody's, one value for all.
    """

    name: str
    every: str | Schedule | None = None
    columns: tuple[str, ...] | None = None
    history: str = "0s"
    delay: str | None = None
    how: str | None = None
    where: dict[str, str] | None = None
    by: dict[str, str] | None = None


def stream(asked: Stream | str) -> Stream:
    return Stream(asked) if isinstance(asked, str) else asked


def bars(every: str | Schedule, history: str = "0s") -> Stream:
    """Prices: open, high, low, close, volume and what else the venue has. `every`, `history`: as in `Stream`."""
    return Stream("ohlc", every, history=history)


@dataclass(frozen=True)
class Instrument:
    """
    `EXCHANGE:SYMBOL` and its trading rules. Fees are shares of the notional; a run does not begin without them.

    `listed`, `delisted`: since when and until when the exchange lists it, in ns; None: not known, or not ended. That it
    will be delisted is the future until it is announced, so a signal may compare it with its own time only:
    `delisted <= now` is honest, `delisted <= now + a week` is not, and `check` finds it.
    `base`, `quote`: what is traded and what its price is in, by the exchange's names, such as BTC and USDT.
    `lot`: the smallest step of a quantity. Quantities are coins; with a `multiplier`, contracts of so many.
    `account`: the account that holds it, in the currency it settles in.
    `auctions`: it trades in sessions, so after a break a resting order fills at the opening price instead of its own.
    `tick_from`: a price and the coarser tick that applies from it on.
    `tiers`: the margin a position must keep, as pairs of a notional and the share of what is above it. An account that
    has less is liquidated: its orders are cancelled, its positions closed at the last price for the fee `liquidation`.
    `fee_cap`: fees are a share of the contract's size in coin, but at most this share of its price (options on coins).
    """

    name: str
    tick: float
    lot: float
    min_notional: float = 0.0
    multiplier: float = 1.0
    inverse: bool = False
    taker: float = math.nan
    maker: float = math.nan
    account: str = "main"
    auctions: bool = False
    tick_from: tuple[float, float] | None = None
    fee_cap: float | None = None
    tiers: tuple[tuple[float, float], ...] = ()
    liquidation: float = 0.0
    delivery: float = 0.0  # fee for settling at expiry
    expiry: int | None = None  # ns
    strike: float | None = None
    right: int = 0  # 1 a call, -1 a put
    base: str = ""
    quote: str = ""
    listed: int | None = None
    delisted: int | None = None

    @property
    def exchange(self) -> str:
        return self.name.partition(":")[0]


@dataclass(frozen=True)
class Cashflows:
    """Funding and dividends: at `time`, holders of `instrument` pay `rate` of their notional."""

    time: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    instrument: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    rate: np.ndarray = field(default_factory=lambda: np.empty(0))

    @classmethod
    def from_panel(cls, rate: Panel) -> Self:
        k, i = np.nonzero(np.nan_to_num(rate.values))
        return cls(rate.end[k], i.astype(np.int64), rate.values[k, i])


@dataclass(frozen=True)
class Transfers:
    """What moving money between accounts takes. The fee comes out of the amount."""

    delay: str = "0s"
    fee_bps: float = 0.0
    fee: float = 0.0


@dataclass(frozen=True)
class Limits:
    """How many messages a venue takes from an account, as `(at once, per second)`. An order or quote beyond that is
    refused where it is sent; a cancel or a withdrawn quote never is, but uses up the same allowance.
    `quotes`: for venues that take the quotes of up to `batch` instruments as one message. A message has quotes of one
    callback. None: each side of a quote is an order."""

    orders: tuple[int, float]
    quotes: tuple[int, float] | None = None
    batch: int = 1

    def __post_init__(self):
        if min(*self.orders, *(self.quotes or ()), self.batch) <= 0:
            raise ValueError("limits must be positive")


@dataclass(frozen=True)
class Protection:
    """What a venue does for market makers: when the quotes of an account have traded `quantity`, bought and sold added
    up, `within` a time from the first of these trades on, it withdraws them all and refuses new ones while `frozen`.
    Orders that are no quotes are left alone. The trade that sets it off is not undone, so more may trade."""

    quantity: float
    within: str = "1s"
    frozen: str = "1s"

    def __post_init__(self):
        if not self.quantity > 0 or min(pd.Timedelta(self.within), pd.Timedelta(self.frozen)) <= pd.Timedelta(0):
            raise ValueError("a protection needs a positive quantity and positive times")


@dataclass(frozen=True)
class Settlements:
    """At `time` a contract ends, and its position is paid out at `price`."""

    time: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    instrument: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    price: np.ndarray = field(default_factory=lambda: np.empty(0))

    @classmethod
    def of(cls, rows: list[tuple[int, int, float]]) -> Self:
        """From (time, place of the instrument, price) in any order."""
        time, instrument, price = zip(*sorted(rows), strict=True) if rows else ((), (), ())
        return cls(np.array(time, np.int64), np.array(instrument, np.int64), np.array(price, float))


if TYPE_CHECKING:

    class Asked(Panel, Table):
        """A stream: a Table, or a Panel if it names one column. Only a type checker sees this class."""

        end: Any
        instruments: Any
        like: Any
        so_far: Any

else:
    Asked = Table | Panel


@dataclass(frozen=True)
class Market:
    """Everything a run reads: instruments, the bars or events that fill orders, cash flows and the streams."""

    instruments: tuple[Instrument, ...]
    # what orders are matched on: bars, or events, at once or in chunks that follow one another, such as days
    # None: only for research
    prices: Table | Events | Sequence[Events] | None
    data: dict[str, Table]
    cashflows: Cashflows = Cashflows()
    # the version of each table that was read
    snapshots: dict[str, int | str] = field(default_factory=dict)
    settlements: Settlements = Settlements()
    # accounts kept in a coin -> the instrument whose mark is the coin's price in the reporting currency
    rates: dict[str, str] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Asked:
        data = self.__dict__.get("data", {})
        if name in data:
            return data[name].itself
        raise AttributeError(f"no stream {name!r} in this market; it has: {', '.join(data)}")

    def __repr__(self) -> str:
        data = "".join(f"\n  {name}: {table!r}" for name, table in self.data.items())
        return f"Market of {len(self.instruments)} instruments{data}"

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(i.name for i in self.instruments)

    def apart(self) -> Self:
        """The same with an account for each exchange, called like it; an instrument that names one keeps it."""
        own = (replace(i, account=i.exchange) if i.account == Instrument.account else i for i in self.instruments)
        return replace(self, instruments=tuple(own))

    def places(self, names: Iterable[str]) -> np.ndarray:
        """Where these instruments stand in the book, for a `decide` that goes through pairs or groups."""
        place = {name: i for i, name in enumerate(self.names)}
        return np.array([place[name] for name in names], np.int64)

    @property
    def bars(self) -> Table:
        """What fills orders in a market on bars."""
        if not isinstance(self.prices, Table):
            raise ValueError("this market has no bars that fill orders")
        return self.prices

    @property
    def events(self) -> Sequence[Events]:
        """The chunks of a market on events."""
        if self.prices is None or isinstance(self.prices, Table):
            raise ValueError("this market has no events that fill orders")
        return [self.prices] if isinstance(self.prices, Events) else self.prices

    @property
    def fidelity(self) -> str:
        """What orders are matched on: `bars`, `quotes` (the best bid and ask) or `book` (all levels)."""
        if isinstance(self.prices, Table):
            return "bars"
        return "book" if any((chunk.kind == LEVEL).any() for chunk in self.events) else "quotes"
