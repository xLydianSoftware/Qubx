"""The steps of a chain and what stands in them. Each says in English what it does."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import ClassVar, Literal, Self

from qx.chains import lengths
from qx.chains.costs import Costs
from qx.chains.expression import Expr, Operand, wrap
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
class Exit(Part):
    """What closes a position; `|` joins several, of which the first to come closes."""

    def __or__(self, other: AnyExit) -> AllExits:
        return joined(self) | other

    def __bool__(self) -> bool:
        raise TypeError("exits are joined with |, not with `or`: when(...) | after('1d')")


@dataclass(frozen=True, eq=False)
class after(Exit):
    """Closes a position this long after the decision that opened it."""

    age: str

    called = "after"

    def __post_init__(self):
        if not lengths.ns(self.age):
            raise ValueError("after('0s') would close before it opens")

    def told(self, say: Say) -> str:
        return f"{self.age} after it was opened"


@dataclass(frozen=True, eq=False)
class when(Exit):
    """Closes a position at the end of a bar in which this holds."""

    condition: Expr

    called = "when"

    def told(self, say: Say) -> str:
        return f"when {say(self.condition)}"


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
        return min((lengths.ns(one.age) for one, _ in self.each if isinstance(one, after)), default=None)

    def conditions(self, side: int) -> list[Expr]:
        return [one.condition for one, of in self.each if isinstance(one, when) and of in (0, side)]

    def expressions(self) -> tuple[Expr, ...]:
        return tuple(one.condition for one, _ in self.each if isinstance(one, when))

    def told(self, say: Say) -> str:
        whose = {0: "", 1: "a long ", -1: "a short "}
        return ", or ".join(f"{whose[side]}{one.told(say)}" for one, side in self.each)


def joined(some: Exit | Exits | None) -> Exits:
    if isinstance(some, Exits):
        return some
    if some is None:
        return Exits()
    if not isinstance(some, Exit):
        raise TypeError(f"{some!r} is no exit; there are after('59min'), when(condition) and by_side(long=, short=)")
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
    """How positions are opened: `entry_by(market(side * FixedLeverage(0.1)))`."""

    tactic: market

    called = "entry_by"
    stage = 2

    def __post_init__(self):
        if not isinstance(self.tactic, market):
            raise TypeError(f"entry_by takes market(...), not {self.tactic!r}")

    def expressions(self) -> tuple[Expr, ...]:
        return self.tactic.expressions()

    def told(self, say: Say) -> str:
        return self.tactic.told(say)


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
        if not self.of.funding:
            raise ValueError("positions in perpetuals pay funding: costs(U.fees(maker=, taker=) + funding())")

    def told(self, say: Say) -> str:
        return str(self.of)


ORDER: tuple[type[Step], ...] = (universe, at, entry_by, exit_by, costs)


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
