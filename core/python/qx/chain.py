"""A strategy as a list of stages, for ideas that fit them.

    cross = Chain(
        streams={"px": bars("1h", history="30D")},
        every="1h",
        universe=lambda d: universe.top(ts.mean(d.px.quote_volume, "7D"), 20, every="7D"),
        signal=lambda d: 2.0 * (ta.ema(d.px.close, 6) > ta.ema(d.px.close, 48)) - 1,
        size=risk(0.01),
        entry=market(hold=True),
        exits=(stop(lambda d: 3 * ta.atr(d.px)), after("5D")),
    )
    simulate(cross, load(cross.data(), "BINANCE.UM", start, stop), start, stop)
    print(cross)                                   # what it does, in English
    cross.replace(size=share(0.1))                 # a variant

It is an ordinary `Strategy`: it is simulated, audited, swept (`{"size": [risk(0.01), risk(0.02)]}`) and run live like
any other. Whatever a stage computes is a function of the market `d` that returns a Panel. An idea that needs other
orders subclasses `Chain` and writes its own `decide`; one that needs memory or `on_fill` is a `Strategy` from the
start.
"""

import ast
import inspect
import linecache
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from types import FunctionType
from typing import Any, NamedTuple, Self

import numpy as np
import pandas as pd
from numba import njit

from qx.market import Market, Stream
from qx.orders import Book, Orders
from qx.panel import Panel
from qx.schedule import Schedule, schedule
from qx.strategy import Floats, Strategy
from qx.tactics import age, close, enter, ladder

Rule = Callable[[Market], Panel]


@dataclass(frozen=True)
class Stage:
    """Says what there is when an argument has a name that does not exist."""

    def __new__(cls, *args, **named):
        known = [f.name for f in fields(cls) if f.init]
        for name in named:
            if name not in known:
                raise TypeError(f"{cls.__name__} has no {name!r}; it has: {', '.join(known)}")
        return super().__new__(cls)


@dataclass(frozen=True)
class Size(Stage):
    of: float | Rule
    split: str | None = None
    most: float = np.inf

    def __post_init__(self):
        if self.split not in (None, "universe", "positions"):
            raise ValueError(f"split is 'universe' or 'positions', what the size is divided over, not {self.split!r}")

    def _shared(self) -> str:
        most = f", at most {self.most:.4g} of it each" if np.isfinite(self.most) else ""
        return f"{_amount(self.of)} of the equity" + (f" split over the {self.split}" if self.split else " each") + most


@dataclass(frozen=True)
class share(Size):
    """
    A position of signal 1 is worth this share of the equity: 0.1 is 10%, 2.0 is twice the equity. For a target
    volatility: `share(lambda d: 0.2 / yearly_volatility)`.

    `split`: the share is for all together. "universe" divides it by the number of coins in the universe or still held,
    "positions" by the number that have a position after this decision.
    `most`: no position is worth more than this share.
    """

    of: float | Rule = 1.0

    def __str__(self) -> str:
        return f"{self._shared()}, times the signal"


@dataclass(frozen=True)
class risk(Size):
    """A position of signal 1 loses this share of the equity if its stop is hit. The rest as in `share`."""

    def __str__(self) -> str:
        return f"so that the stop loses {self._shared()}, times the signal"


@dataclass(frozen=True)
class market(Stage):
    """
    Trades to the size at the market, at every decision that has a signal.

    `band`: a trade worth less than this share of the equity is not made, unless it closes.
    `hold`: a position on the signal's side is left alone, with its stop and take.
    """

    band: float = 0.0
    hold: bool = False

    def __str__(self) -> str:
        kept = "; a position already on that side is left alone" if self.hold else ""
        near = f"; trades under {self.band:.2%} of the equity are not made" if self.band else ""
        return f"at the market{kept}{near}"


@dataclass(frozen=True)
class limits(Stage):
    """
    Resting orders in place of the last ones, `away` from the price: `limits((0.02, 0.04))` buys 2% and 4% below it or
    sells as far above. `parts` of the size go to each, equal ones by default. They rest until the next signal.
    """

    away: tuple[float, ...]
    parts: tuple[float, ...] = ()

    def __post_init__(self):
        if not isinstance(self.away, tuple) or min(self.away, default=0) <= 0:
            raise ValueError(f"limits(away=) is a tuple of distances above 0, such as (0.02, 0.04), not {self.away!r}")
        if self.parts and len(self.parts) != len(self.away):
            raise ValueError(f"limits has {len(self.away)} prices and {len(self.parts)} parts")

    def __str__(self) -> str:
        return "with limit orders " + " and ".join(f"{x:.2%}" for x in self.away) + " better than the price"


@dataclass(frozen=True)
class Exit(Stage):
    distance: float | Rule
    long: float | None = 1.0
    short: float | None = 1.0

    def _away(self) -> str:
        far = f"{self.distance:.2%} of the price" if isinstance(self.distance, int | float) else _text(self.distance)
        each = (("long", self.long), ("short", self.short))
        sides = ", ".join(f"{name} {'none' if x is None else f'x{x:g}'}" for name, x in each)
        return far if self.long == self.short == 1 else f"{far} ({sides})"


@dataclass(frozen=True)
class stop(Exit):
    """
    Closes at the market once the price is this far against the position. A number is a share of the price, 0.03 for 3%;
    a function gives a distance in price, `stop(lambda d: 2 * ta.atr(d.px))`.

    `long`, `short`: the distance times this on that side; None: no stop there. It is measured from the price of the
    decision and does not trail; a later trade in the coin sets it again.
    """

    def __str__(self) -> str:
        return f"a stop {self._away()} against the position"


@dataclass(frozen=True)
class take(Exit):
    """
    Closes with a limit order this far in favour of the position. The arguments are those of `stop`: 0.03 is 3%.
    """

    def __str__(self) -> str:
        return f"a take {self._away()} in favour of the position"


@dataclass(frozen=True)
class after(Stage):
    """Closes a position this long after it was opened, at the next decision."""

    age: str

    def __str__(self) -> str:
        return f"{self.age} after it was opened"


@dataclass(frozen=True)
class when(Stage):
    """
    Closes positions while this holds: `when(lambda d: ta.rsi(d.px.close) > 70)`. Or each side on its own condition,
    `when(long=lambda d: ..., short=lambda d: ...)`; a side without one is not closed.
    """

    condition: Rule | None = None
    long: Rule | None = None
    short: Rule | None = None

    def __post_init__(self):
        if (self.condition is None) == (self.long is None and self.short is None):
            raise ValueError("when(...) takes one condition for both sides, or long= and short=")

    def __str__(self) -> str:
        if self.condition:
            return f"when {_text(self.condition)}"
        sides = [f"a {name} when {_text(rule)}" for name, rule in (("long", self.long), ("short", self.short)) if rule]
        return ", ".join(sides)


class Plan(NamedTuple):
    """The stages as numbers, for `decide`."""

    risky: bool
    over_universe: bool
    over_positions: bool
    most: float
    keep: bool
    max_positions: int
    hold: bool
    band: float
    away: np.ndarray
    parts: np.ndarray
    stops: np.ndarray
    takes: np.ndarray
    age: int


class Cells(NamedTuple):
    """What `decide` reads, a value per coin."""

    signal: Floats
    universe: Floats
    size: Floats
    stop: Floats
    take: Floats
    leave_long: Floats
    leave_short: Floats


@dataclass(frozen=True, kw_only=True)
class Chain(Stage, Strategy[Cells]):
    """
    `signal`: the side and strength per coin. 1 is a long of the full size, -0.5 a short of half of it, 0 closes, NaN
    does nothing: a position stays as it is. True and False count as 1 and 0. For coins that are picked again and again,
    such as a top 10, give 0 to the others, or they are never sold. To act only when a side changes:
    `side.where(side != side.shift())`.
    `universe`: True where a coin may be traded; by default, all that were loaded. For a fixed list, load just that.
    `leavers`: what happens to a position whose coin leaves the universe: "close", or "keep" until its exits or its next
    signal, which closes it.
    `max_positions`: no new position, or resting order for one, while so many coins have one. The strongest signals go
    first; none makes room for another.
    `exits`: the first to come closes. A coin that `after` or `when` closes is not traded again in the same decision.
    """

    streams: dict[str, Stream]
    every: str | Schedule
    signal: Rule
    universe: Rule | None = None
    leavers: str = "close"
    size: Size = share()
    entry: market | limits = market()
    max_positions: int | None = None
    exits: tuple[stop | take | after | when, ...] = ()
    plan: Plan = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _expect("signal", self.signal, Callable, "a function of the market, such as lambda d: d.px.close > ...")
        _expect("universe", self.universe, Callable | None, "a function of the market that is True for its members")
        _expect("size", self.size, share | risk, "share(0.1) for 10% of the equity, or risk(0.01) with a stop")
        _expect("entry", self.entry, market | limits, "market() or limits((0.02,))")
        _expect("exits", self.exits, tuple, "a tuple, with a comma also for one: exits=(stop(0.03),)")
        if self.leavers not in ("close", "keep"):
            raise ValueError(f"leavers is 'close' or 'keep', not {self.leavers!r}")
        for one in self.exits:
            _expect("exits", one, stop | take | after | when, "stop(...), take(...), after('3D') or when(...)")
        for kind in (stop, take, after, when):
            if sum(isinstance(one, kind) for one in self.exits) > 1:
                raise ValueError(f"a chain has one {kind.__name__}(...) at most; combine them into one")
        if isinstance(self.size, risk) and not self._exit(stop):
            raise ValueError("risk(...) is measured to a stop: add one to exits, or size with share(...)")
        if isinstance(self.entry, limits) and (self._exit(stop) or self._exit(take)):
            raise ValueError(
                "limits(...) cannot place a stop or a take, which need the price of the fill: use after(...) and "
                "when(...), or write a Strategy with on_fill"
            )
        object.__setattr__(self, "plan", self._planned())

    def replace(self, **stages) -> Self:
        """The same chain with other stages."""
        return replace(self, **stages)

    def data(self) -> dict[str, Stream]:
        return self.streams

    def schedule(self) -> Schedule:
        return schedule(self.every)

    def signals(self, d: Market) -> Cells:
        cells = lambda name, rule: _panel(name, rule, d) if callable(rule) else np.full(len(d.names), float(rule))
        return Cells(**{name: cells(name, rule) for name, rule in self._cells().items()})

    def _planned(self) -> Plan:
        stops, takes, old = self._exit(stop), self._exit(take), self._exit(after)
        resting = self.entry if isinstance(self.entry, limits) else None
        now = self.entry if isinstance(self.entry, market) else market()
        away = resting.away if resting else ()
        return Plan(
            risky=isinstance(self.size, risk),
            over_universe=self.size.split == "universe",
            over_positions=self.size.split == "positions",
            most=float(self.size.most),
            keep=self.leavers == "keep",
            max_positions=np.iinfo(np.int64).max if self.max_positions is None else self.max_positions,
            hold=now.hold,
            band=float(now.band),
            away=np.array(away, float),
            parts=np.array((resting and resting.parts) or [1 / len(away) for _ in away], float),
            stops=_sides(stops),
            takes=_sides(takes),
            age=pd.Timedelta(old.age).value if old else np.iinfo(np.int64).max,
        )

    def decide(self, x: Cells, book: Book, orders: Orders) -> None:
        p, coins = self.plan, len(book.qty)
        signal, members = x.signal.copy(), 0
        taken = (book.qty != 0) | (book.resting > 0)
        for i in range(coins):
            inside, qty = x.universe[i] == 1, book.qty[i]
            members += inside or qty != 0
            if not inside and not np.isnan(signal[i]):
                signal[i] = 0
            leave = (qty > 0 and x.leave_long[i] == 1) or (qty < 0 and x.leave_short[i] == 1)
            if signal[i] == 0 or leave or age(book, i) >= p.age or not (inside or p.keep):
                if taken[i]:
                    close(orders, i)
                signal[i], taken[i] = np.nan, False
        places = np.sum(taken)
        # the strongest first, when there is not room for all
        for i in np.argsort(-np.abs(signal)) if p.max_positions < coins else np.arange(coins):
            if np.isnan(signal[i]) or taken[i]:
                continue
            if places < p.max_positions:
                places += 1
            else:
                signal[i] = np.nan
        parts = max(members, 1) if p.over_universe else max(places, 1) if p.over_positions else 1
        for i in range(coins):
            price, side = book.mark[i], np.sign(signal[i])
            if np.isnan(side) or (p.hold and side * book.qty[i] > 0):
                continue
            lose = price - side * _reach(p.stops, x.stop[i], side, price)
            gain = price + side * _reach(p.takes, x.take[i], side, price)
            worth = signal[i] * x.size[i] / parts * book.total()
            limit = p.most * book.total() / price
            qty = min(max(worth / abs(price - lose) if p.risky else worth / price, -limit), limit)
            # an unknown size, or a stop below zero
            if not np.isfinite(qty) or lose <= 0:
                continue
            change = qty - book.qty[i]
            if len(p.away) > 0:
                orders.cancel_all(i)
                ladder(orders, i, price, change * price, -np.sign(change) * p.away, p.parts, 1)
            elif change != 0 and not abs(change) <= p.band * book.total() / price:
                enter(orders, i, qty, lose, gain)

    def __str__(self) -> str:
        streams = ", ".join(f"{name} ({s.name}{f' {s.every}' if s.every else ''})" for name, s in self.streams.items())
        members = _text(self.universe) if self.universe else "all that were loaded"
        left = {"close": "closed", "keep": "kept until its exits or its next signal"}[self.leavers]
        lines = {
            "Reads": streams,
            "Decides": f"every {self.every}" if isinstance(self.every, str) else f"on {self.every}",
            "Trades": members + (f"; a position whose coin leaves is {left}" if self.universe else ""),
            "Signal": _text(self.signal) + "; where it is NaN, a position stays as it is",
            "Size": str(self.size),
            "Enters": str(self.entry) + (f"; at most {self.max_positions} coins at once" if self.max_positions else ""),
            "Exits": ", or ".join(["a signal of 0 or of the other side", *map(str, self.exits)]),
        }
        return "\n".join(f"{name + ':':9}{text}" for name, text in lines.items())

    def _exit(self, kind: type) -> Any:
        return next((one for one in self.exits if isinstance(one, kind)), None)

    def _cells(self) -> dict[str, float | Rule]:
        """What `decide` reads, as functions of the market or as one number for all."""
        stops, takes, leave = self._exit(stop), self._exit(take), self._exit(when)
        return {
            "signal": self.signal,
            "universe": self.universe or 1.0,
            "size": self.size.of,
            "stop": stops.distance if stops else np.nan,
            "take": takes.distance if takes else np.nan,
            "leave_long": (leave.condition or leave.long or 0.0) if leave else 0.0,
            "leave_short": (leave.condition or leave.short or 0.0) if leave else 0.0,
        }


@njit
def _reach(sides, distance, side, price):
    """How far away the exit is, in price; NaN: there is none on this side."""
    times, of_price = sides[0] if side > 0 else sides[1], sides[2]
    return times * distance * (price if of_price else 1.0)


def _sides(exit: Exit | None) -> np.ndarray:
    """The factors of a long and a short, and whether the distance is a share of the price."""
    if exit is None:
        return np.array([np.nan, np.nan, 0.0])
    long, short = (np.nan if x is None else x for x in (exit.long, exit.short))
    return np.array([long, short, not callable(exit.distance)], float)


def _panel(name: str, rule: Rule, d: Market) -> Panel:
    value = rule(d)
    if not isinstance(value, Panel):
        raise TypeError(
            f"{name} gave {type(value).__name__}, not a Panel. np.where loses the times: write a.where(condition, b), "
            "or d.px.close.like(array)"
        )
    # numbers also for true and false, so that all chains run the same machine code
    return value.like(value.floats())


def _expect(name: str, value: object, kind: Any, instead: str) -> None:
    if not isinstance(value, kind):
        raise TypeError(f"{name} is {value!r}; write {instead}")


def _amount(of: float | Rule) -> str:
    return f"{100 * of:.4g}%" if isinstance(of, int | float) else _text(of)


def _text(rule: Rule) -> str:
    """A function's name and first line of documentation, or a lambda's own code."""
    if not isinstance(rule, FunctionType):
        return repr(rule)
    if rule.__name__ != "<lambda>":
        about = (inspect.getdoc(rule) or "").split("\n")[0]
        return f"{rule.__name__} ({about or 'it has no docstring to show here'})"
    code = rule.__code__
    source = "".join(linecache.getlines(code.co_filename))
    places = [(line, column) for line, _, column, _ in code.co_positions() if line and column]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Lambda) and node.lineno == code.co_firstlineno:
            body, own = node.body, ast.get_source_segment(source, node.body)
            end = body.end_lineno or 0, body.end_col_offset or 0
            if own and all((body.lineno, body.col_offset) <= at <= end for at in places):
                return " ".join(own.split())
    return "a lambda"
