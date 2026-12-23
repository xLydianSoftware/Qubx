"""The steps of a chain and what stands in them. Each says in English what it does."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from typing import ClassVar, Literal, Self

from qx.chains import lengths
from qx.chains.costs import Costs
from qx.chains.expression import Expr, Operand, wrap
from qx.chains.fields import Home
from qx.chains.times import Spec
from qx.panel import Panel

# these are named before there is such a class
type Target = Sized
type AnyExit = Exit | Exits
type AllExits = Exits
type Say = Callable[[Expr], str]


@dataclass(frozen=True, eq=False)
class Part:
    """Says what there is when an argument has a name that does not exist."""

    called: ClassVar[str]

    def told(self, say: Say) -> str:
        """In English; `say` tells its expressions."""
        raise NotImplementedError

    def __str__(self) -> str:
        return self.told(repr)

    def __new__(cls, *args: object, **named: object) -> Self:
        known = [f.name for f in fields(cls) if f.init]
        if unknown := [name for name in named if name not in known]:
            raise TypeError(f"{cls.called} has no {unknown[0]!r}; it has: {', '.join(known)}")
        return super().__new__(cls)


@dataclass(frozen=True, eq=False)
class FixedLeverage(Part):
    """
    A position of side 1 is worth `leverage` times the equity: 0.1 is 10%.

    `per_symbol`: divided by how many instruments are in the universe then. `hold_qty`: a signal on the side already
    held leaves the position alone, unless it is to be closed then.
    """

    leverage: float
    per_symbol: bool = False
    hold_qty: bool = False
    price: Literal["close"] = "close"
    capital: Literal["before_exits"] = "before_exits"

    called = "FixedLeverage"

    def __post_init__(self):
        if self.price != "close":
            raise ValueError(f"price={self.price!r}: bars have no quote, so sizes are of the last close, price='close'")
        if self.capital != "before_exits":
            raise ValueError(f"capital={self.capital!r}: the orders of a decision go out together, so 'before_exits'")

    def weights(self, side: Panel, members: Panel) -> Panel:
        """What positions are to be worth, as shares of the equity."""
        size = side.floats() * self.leverage
        return side.like(size / members.values.sum(axis=1, keepdims=True).clip(1) if self.per_symbol else size)

    def __rmul__(self, side: Operand) -> Target:
        return Sized(wrap(side), self)

    def told(self, say: Say) -> str:
        split = ", divided by how many are in the universe" if self.per_symbol else ""
        held = "; a position on the signal's side is left alone" if self.hold_qty else ""
        return f"{self.leverage:g} times the equity for a side of 1{split}{held}"


@dataclass(frozen=True, eq=False)
class Sized:
    """`side * FixedLeverage(0.1)`: 1 is long, -1 short, 0 closes, unknown does nothing."""

    side: Expr
    size: FixedLeverage


@dataclass(frozen=True, eq=False)
class market(Part):
    """Trades to its target at the market, at every entry time that has a signal."""

    target: Sized

    called = "market"

    def __post_init__(self):
        if not isinstance(self.target, Sized):
            raise TypeError(f"market takes a side times its size, side * FixedLeverage(0.1), not {self.target!r}")

    def expressions(self) -> tuple[Expr, ...]:
        return (self.target.side,)

    def told(self, say: Say) -> str:
        return f"at the market, {self.target.size.told(say)}. The side: {say(self.target.side)}"


@dataclass(frozen=True, eq=False)
class ladder(Part):
    """
    Buys with a limit order that rests below the close where `entry` holds, until the next decision, and more below
    the price that it got: `ladder(dip, size=0.01, first_below=0.02, adds=[(-0.03, 1.0), (-0.06, 2.0)])`.

    `size`: what the first order is worth, as a share of the capital, or with `compound` of the equity.
    `first_below`: how far below the close, as a share of it. `adds`: pairs of how far from the first price, and how
    many times the first order. `raise_to_min`: what is too small for the exchange becomes just large enough.
    """

    entry: Expr
    size: Expr
    first_below: Expr
    adds: tuple[tuple[float, float], ...] = ()
    compound: bool = False
    raise_to_min: bool = False

    called = "ladder"

    def __init__(
        self,
        entry: Expr,
        size: Expr | float,
        first_below: Expr | float,
        adds: Iterable[tuple[float, float]] = (),
        compound: bool = False,
        raise_to_min: bool = False,
    ):
        given = (entry, wrap(size), wrap(first_below), tuple((float(a), float(b)) for a, b in adds))
        for name, value in zip((f.name for f in fields(self)), (*given, compound, raise_to_min), strict=True):
            object.__setattr__(self, name, value)
        if any(far >= 0 or size <= 0 for far, size in self.adds):
            raise ValueError(f"adds={list(self.adds)}: each is below the first price and buys, such as (-0.03, 1.0)")

    def expressions(self) -> tuple[Expr, ...]:
        return self.entry, self.size, self.first_below

    def told(self, say: Say) -> str:
        whose = "equity" if self.compound else "capital"
        adds = ", ".join(f"{size:g} times that {-far:.2%} below its price" for far, size in self.adds)
        first = f"a limit order {say(self.first_below)} of the close below it, of {say(self.size)} times the {whose}"
        least = ", at least what the exchange takes" if self.raise_to_min else ""
        return f"{first}{least}, where {say(self.entry)}{f'; then {adds}' if adds else ''}"


@dataclass(frozen=True, eq=False)
class Exit(Part):
    """What closes a position; `|` joins several, of which the first to come closes."""

    def __or__(self, other: AnyExit) -> AllExits:
        return joined(self) | other

    def __bool__(self) -> bool:
        raise TypeError("exits are joined with |, not with `or`: when(...) | after('1d')")


@dataclass(frozen=True, eq=False)
class after(Exit):
    """Closes a position this long after the decision that opened it, or a `part` of it, once."""

    age: str
    part: float = 1.0

    called = "after"

    def __post_init__(self):
        if not lengths.ns(self.age):
            raise ValueError("after('0s') would close before it opens")
        if not 0 < self.part <= 1:
            raise ValueError(f"part={self.part!r}: a share of the position, above 0 and up to 1")

    def told(self, say: Say) -> str:
        return f"{f'{self.part:.4g} of it ' if self.part < 1 else ''}{self.age} after it was opened"


@dataclass(frozen=True, eq=False)
class when(Exit):
    """Closes a position at the end of a bar in which this holds."""

    condition: Expr

    called = "when"

    def told(self, say: Say) -> str:
        return f"when {say(self.condition)}"


@dataclass(frozen=True, eq=False)
class take(Exit):
    """
    Sells with a limit order at a price, which is worked out again at each decision: `take(U.close + 0.5 * atr)`,
    `take(1.01 * position.avg_price)`. Several prices are for no add filled, one, two, and so on.
    """

    prices: tuple[Expr, ...]

    called = "take"

    def __init__(self, price: Expr | Iterable[Expr]):
        object.__setattr__(self, "prices", (price,) if isinstance(price, Expr) else tuple(price))
        if not self.prices:
            raise ValueError("take([]) has no price")

    def told(self, say: Say) -> str:
        return f"at {', then '.join(map(say, self.prices))}"


@dataclass(frozen=True, eq=False)
class Exits:
    """Each with the sides it is for: 1 long, -1 short, 0 both."""

    each: tuple[tuple[Exit, int], ...] = ()

    def __or__(self, other: AnyExit) -> Self:
        return type(self)(self.each + joined(other).each)

    __bool__ = Exit.__bool__

    @property
    def age(self) -> int | None:
        """The shortest, which closes first."""
        return min(
            (lengths.ns(one.age) for one, _ in self.each if isinstance(one, after) and one.part == 1), default=None
        )

    def parts(self) -> list[after]:
        """Those that close a part, the earliest first."""
        some = [one for one, _ in self.each if isinstance(one, after) and one.part < 1]
        return sorted(some, key=lambda one: lengths.ns(one.age))

    def conditions(self, side: int) -> list[Expr]:
        """Those that need no price of the position."""
        return [
            one.condition
            for one, of in self.each
            if isinstance(one, when) and of in (0, side) and not one.condition.of_position
        ]

    def levels(self) -> list[tuple[Expr, int]]:
        """Those that compare with one, and the side each is for."""
        return [(one.condition, of) for one, of in self.each if isinstance(one, when) and one.condition.of_position]

    def takes(self) -> list[take]:
        return [one for one, _ in self.each if isinstance(one, take)]

    def expressions(self) -> tuple[Expr, ...]:
        some = [one.condition for one, _ in self.each if isinstance(one, when)]
        return (*some, *(price for one in self.takes() for price in one.prices))

    def told(self, say: Say) -> str:
        whose = {0: "", 1: "a long ", -1: "a short "}
        return ", or ".join(f"{whose[side]}{one.told(say)}" for one, side in self.each)


def joined(some: Exit | Exits | None) -> Exits:
    if isinstance(some, Exits):
        return some
    if some is None:
        return Exits()
    if not isinstance(some, Exit):
        raise TypeError(
            f"{some!r} is no exit; there are after('59min'), when(condition), take(price) and by_side(long=, short=)"
        )
    return Exits(((some, 0),))


def by_side(*, long: Exit | Exits | None = None, short: Exit | Exits | None = None) -> Exits:
    """Exits for longs and others for shorts; a side without any has none."""
    sides = ((1, long), (-1, short))
    if any(isinstance(one, after) for _, some in sides for one, _ in joined(some).each):
        raise ValueError("after(...) is for both sides: join it, by_side(...) | after('1d')")
    return Exits(tuple((one, side) for side, some in sides for one, _ in joined(some).each))


@dataclass(frozen=True, eq=False)
class Step(Part):
    """`stage`: they come in this order, each once."""

    stage: ClassVar[int]

    def expressions(self) -> tuple[Expr, ...]:
        """What it computes with, for the data that a chain asks for."""
        return ()


@dataclass(frozen=True, eq=False)
class universe(Step):
    """Who may be opened: a set, or what is true or false for each instrument."""

    of: Expr

    called = "universe"
    stage = 0

    def expressions(self) -> tuple[Expr, ...]:
        return (self.of,)

    def told(self, say: Say) -> str:
        return say(self.of)


@dataclass(frozen=True, eq=False)
class at(Step):
    """
    When entries are decided: `at("8h +1s")`, `at("@00:00:01", "@08:00:01")`, `at("@09:30", tz="America/New_York")`.
    Without it, at the end of each bar.

    A time next to the edge of a bar is that edge. For others say `after="close"`: decided once their bar has ended.
    """

    times: tuple[str, ...]
    after: Literal["close"] | None = None
    tz: str | None = None

    called = "at"
    stage = 1

    def __init__(self, *times: str, after: Literal["close"] | None = None, tz: str | None = None):
        if not times:
            raise ValueError("at() needs a time: at('8h +1s')")
        if after == "open":
            raise ValueError(
                "after='open': an open is known when its bar has ended, after='close'; or give shorter bars"
            )
        if after not in (None, "close"):
            raise ValueError(f"after={after!r}: it can be 'close'")
        for name, value in (("times", times), ("after", after), ("tz", tz)):
            object.__setattr__(self, name, value)
        for one in times:
            Spec(one, tz)

    def told(self, say: Say) -> str:
        whole = ", once the bar has ended" if self.after else ""
        return ", ".join(repr(t) for t in self.times) + (f" on the clock of {self.tz}" if self.tz else " UTC") + whole


@dataclass(frozen=True, eq=False)
class entry_by(Step):
    """
    How positions are opened: `entry_by(market(side * FixedLeverage(0.1)))`, `entry_by(ladder(...), max_entries=10)`.

    `max_entries`: how many instruments have a position at once. `rank_by`: those with the highest get the free places.
    """

    tactic: market | ladder
    max_entries: int | None = None
    rank_by: Expr | None = None

    called = "entry_by"
    stage = 2

    def __post_init__(self):
        if not isinstance(self.tactic, market | ladder):
            raise TypeError(f"entry_by takes market(...) or ladder(...), not {self.tactic!r}")
        if self.max_entries is not None and self.max_entries < 1:
            raise ValueError(f"max_entries={self.max_entries}: one at least, or None")
        if self.rank_by is not None and self.max_entries is None:
            raise ValueError("rank_by says who gets the free places: give max_entries too")

    def expressions(self) -> tuple[Expr, ...]:
        return (*self.tactic.expressions(), *(() if self.rank_by is None else (self.rank_by,)))

    def told(self, say: Say) -> str:
        most = f"; at most {self.max_entries} at once" if self.max_entries else ""
        first = f", the highest {say(self.rank_by)} first" if self.rank_by is not None else ""
        return f"{self.tactic.told(say)}{most}{first}"


@dataclass(frozen=True, eq=False)
class hedge(Step):
    """
    Holds one instrument against all others: `hedge(U["BTCUSDT"], ratio=1.0)`.

    `ratio`: a number is how many times the worth of a position is held against it, from its entry until it is closed.
    An expression is read whenever the hedge is traded, and is for what the positions are worth then, or with
    `per="equity"` for the equity. `at`: the times when it is traded; without it, at each decision.
    """

    rows: Home
    ratio: float | Expr = 1.0
    at: str | None = None
    per: Literal["legs", "equity"] = "legs"

    called = "hedge"
    stage = 3

    def __post_init__(self):
        if not isinstance(self.rows, Home) or not self.rows.single:
            raise ValueError(f"hedge takes one instrument, such as U['BTCUSDT'], not {self.rows!r}")
        if self.per not in ("legs", "equity"):
            raise ValueError(f"per={self.per!r}: it can be 'legs' or 'equity'")

    @property
    def fixed(self) -> float | None:
        """The ratio that is kept from an entry on."""
        return None if isinstance(self.ratio, Expr) or self.per == "equity" else float(self.ratio)

    def expressions(self) -> tuple[Expr, ...]:
        return (self.rows, wrap(self.ratio))

    def told(self, say: Say) -> str:
        whose = "the equity" if self.per == "equity" else "what the positions are worth"
        whose = f"{whose}, as of their entries" if self.fixed is not None else whose
        when = f", at {self.at!r}" if self.at else ""
        return f"with {say(self.rows)}, {say(wrap(self.ratio))} times {whose}, the other way{when}"


@dataclass(frozen=True, eq=False)
class exit_by(Step):
    """What closes positions: `exit_by(after("59min") | when(U.close < U.close.mean("1d")))`."""

    exits: Exits

    called = "exit_by"
    stage = 4

    def __init__(self, exits: Exit | Exits):
        object.__setattr__(self, "exits", joined(exits))

    def expressions(self) -> tuple[Expr, ...]:
        return self.exits.expressions()

    def told(self, say: Say) -> str:
        return self.exits.told(say)


@dataclass(frozen=True, eq=False)
class costs(Step):
    of: Costs

    called = "costs"
    stage = 5

    def __post_init__(self):
        if not isinstance(self.of, Costs):
            raise TypeError(f"costs takes U.fees(maker=, taker=) + funding(), not {self.of!r}")

    def told(self, say: Say) -> str:
        return str(self.of)


ORDER: tuple[type[Step], ...] = (universe, at, entry_by, hedge, exit_by, costs)


def follow(steps: tuple[Step, ...], step: Step) -> tuple[Step, ...]:
    """The steps with one more, which has to come after them."""
    order = ", ".join(kind.called for kind in ORDER)
    if not isinstance(step, Step):
        raise TypeError(f"{step!r} is no step of a chain: {order}")
    if step.stage <= steps[-1].stage:
        raise TypeError(f"{step.called} cannot follow {steps[-1].called}: a chain goes {order}, each once")
    if step.stage > entry_by.stage and not any(isinstance(one, entry_by) for one in steps):
        raise TypeError(f"{step.called} comes after entry_by(...)")
    return (*steps, step)
