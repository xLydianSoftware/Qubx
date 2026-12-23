"""What is read off a set: the leaves of an expression, each with the stream it needs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from qx.chains import lengths
from qx.chains.expression import Expr, Reads, inside
from qx.chains.values import Value
from qx.market import Instrument, Stream
from qx.ops import ts
from qx.panel import Panel
from qx.schedule import DAY


@dataclass(frozen=True, eq=False, repr=False)
class Home(Expr):
    """The set of an exchange that a field comes from, which says how long the bars are."""

    market: str
    quoted: str | None
    kind: str
    bars: str
    history: str = "0s"
    picked: tuple[str, ...] = ()
    single: bool = False
    condition: Expr | None = None

    @property
    def stream(self) -> Stream:
        return Stream("ohlc", self.bars)

    def names(self, start: str, stop: str) -> tuple[str, ...]:
        """All that it may hold at a time between."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False, repr=False)
class Field(Expr):
    """`of`: the set, or what is true or false for each instrument."""

    of: Expr

    def sets(self) -> tuple[Expr, ...]:
        return (self.of,)

    def parts(self) -> tuple[Expr, ...]:
        return (self.of,)

    @property
    def home(self) -> Home:
        return home(self.of)

    @property
    def stream(self) -> Stream | None:
        return None


def home(of: Expr) -> Home:
    if isinstance(of, Home):
        return of
    if not (sets := of.sets()):
        raise TypeError(f"{of!r} is read off no set, so it has no fields: write U.close, with U = exchanges.perps(...)")
    return home(sets[0])


def called(stream: Stream) -> str:
    """The name of a stream in `data()`."""
    return "_".join(filter(None, (stream.name.replace(".", "_").replace(":", "_"), str(stream.every), stream.how)))


@dataclass(frozen=True, eq=False, repr=False)
class Column(Field):
    timeframe: str | None
    name: str

    @property
    def stream(self) -> Stream:
        return Stream("ohlc", self.timeframe or self.home.bars)

    def worth(self, r: Reads) -> Value:
        return r.own(getattr(r.table(self.stream), self.name), self.of)

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.{f'ohlc({self.timeframe!r}).' if self.timeframe else ''}{self.name}"


@dataclass(frozen=True, eq=False, repr=False)
class Time(Column):
    def worth(self, r: Reads) -> Value:
        table = r.table(self.stream)
        began = np.asarray(table.starts, float)[:, None]
        n = len(table.instruments)
        return r.own(Panel(np.broadcast_to(began, (len(began), n)), table.end, table.instruments), self.of)


class Bars:
    """Whole bars: `bars.close`, `bars.ret("30d")`, `ta.atr(bars, 20)`."""

    def __init__(self, of: Expr, timeframe: str | None = None):
        if timeframe is not None:
            lengths.ns(timeframe)
        self.of, self.timeframe = of, timeframe
        self.open, self.high, self.low, self.close, self.volume, self.quote_volume = (
            Column(of, timeframe, name) for name in ("open", "high", "low", "close", "volume", "quote_volume")
        )
        self.time = Time(of, timeframe, "time")

    def ret(self, length: str) -> Expr:
        return self.close.ret(length)

    def __repr__(self) -> str:
        return f"{self.of!r}.ohlc({repr(self.timeframe) if self.timeframe else ''})"


class FundingPayment(Field):
    how = "sum"

    @property
    def stream(self) -> Stream:
        return Stream("funding_payment", self.home.bars, how=self.how)

    def worth(self, r: Reads) -> Value:
        return r.own(r.table(self.stream).funding_rate, self.of)

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.funding_payment"


class FundingRate(FundingPayment):
    how = "last"

    def back(self) -> int:
        # no exchange lets more pass between two payments
        return DAY

    def worth(self, r: Reads) -> Value:
        paid = super().worth(r)
        assert isinstance(paid, Panel)
        return ts.ffill(paid)

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.funding_rate"


@dataclass(frozen=True, eq=False, repr=False)
class Static(Field):
    """What does not change, of an `Instrument`."""

    name: str

    def is_text(self) -> bool:
        return self.name in ("base", "quote", "symbol", "exchange")

    @property
    def stream(self) -> Stream:
        return Stream("ohlc", self.home.bars)

    def worth(self, r: Reads) -> Value:
        x = np.array([self.value(i) for i in r.market.instruments])
        over = r.table(self.stream).close
        return r.own(over.like(np.broadcast_to(x, over.shape)), self.of)

    def value(self, x: Instrument) -> str | float:
        if self.name == "symbol":
            return x.name.partition(":")[2]
        if self.name == "delisted_at":
            return np.inf if x.delisted is None else float(x.delisted)
        if self.name == "listed_at":
            if x.listed is None:
                raise ValueError(f"nobody says since when {x.name} is listed: give Instrument(..., listed=)")
            return float(x.listed)
        if not (text := getattr(x, self.name)):
            raise ValueError(f"no {self.name} is known of {x.name}: give Instrument(..., {self.name}=)")
        return text

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.{self.name}"
