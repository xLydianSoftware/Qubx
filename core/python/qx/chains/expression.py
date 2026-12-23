"""
What a chain computes with: `U.close.ret("1d").rank(across="symbols")` is a description, worth something once there is
a market. Each word is a panel's or one of `qx.ops`; here is only how they are written and how much history they need.
"""

import operator
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, overload

import numpy as np
import pandas as pd

from qx.chains import lengths, words
from qx.chains.values import Value, through
from qx.market import Market, Stream
from qx.ops.sections import TIES
from qx.panel import Panel, Table

if TYPE_CHECKING:
    from qx.chains.build import Begun
    from qx.chains.chain import Chain
    from qx.chains.fields import Bars
    from qx.chains.steps import Step, entry_by

Across = Literal["symbols"]
Leaving = Literal["wait_for_change", "wait_for_close", "close"]
type Operand = Expr | float | str
# these are named before there is such a class
type Term = Expr
type OfBars = Bars
type Next = Step
type EntryBy = entry_by
type Unfinished = Begun
type AChain = Chain


class Reads(Protocol):
    """What an expression is worked out with: `qx.chains.reading.Reading`."""

    market: Market

    def __call__(self, x: Term) -> Value: ...

    def table(self, stream: Stream) -> Table: ...

    def own(self, x: Panel, of: Term) -> Panel: ...

    def holds(self, of: Term) -> Panel: ...

    def within(self, x: Value, sets: tuple[Term, ...]) -> Value: ...


class Expr:
    """A value for each instrument at each time. Nothing is computed before a run, so `if` and `and` cannot ask it."""

    def back(self) -> int:
        """How much of the past it reads, in ns, beyond what its parts read."""
        return 0

    def is_text(self) -> bool:
        """Names, such as `U.base`."""
        return False

    def worth(self, r: Reads) -> Value:
        raise NotImplementedError

    def parts(self) -> tuple[Term, ...]:
        return ()

    def told(self, say: Callable[[Term], str]) -> str:
        """As it is written; `say` tells its parts."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.told(repr)

    def sets(self) -> tuple[Term, ...]:
        """What its values are read off: across the rows of these it is ranked and summed."""
        return tuple(dict.fromkeys(s for part in self.parts() for s in part.sets()))

    # the price of a position is known in exits only
    @property
    def of_position(self) -> bool:
        return any(part.of_position for part in self.parts())

    # fields: of a set, or of anything true or false, which is the set of those for which it holds

    @property
    def open(self) -> Term:
        return self.ohlc().open

    @property
    def high(self) -> Term:
        return self.ohlc().high

    @property
    def low(self) -> Term:
        return self.ohlc().low

    @property
    def close(self) -> Term:
        return self.ohlc().close

    @property
    def volume(self) -> Term:
        return self.ohlc().volume

    @property
    def quote_volume(self) -> Term:
        """What was traded, in the quote currency."""
        return self.ohlc().quote_volume

    @property
    def time(self) -> Term:
        """When the bar began."""
        return self.ohlc().time

    def ohlc(self, timeframe: str | None = None) -> OfBars:
        """Whole bars, for indicators, also longer ones than the set's own."""
        from qx.chains.fields import Bars

        return Bars(self, timeframe)

    @property
    def funding_rate(self) -> Term:
        """The last rate that was paid."""
        from qx.chains.fields import FundingRate

        return FundingRate(self)

    @property
    def funding_payment(self) -> Term:
        """The rates paid in each bar, unknown in one without a payment."""
        from qx.chains.fields import FundingPayment

        return FundingPayment(self)

    @property
    def base(self) -> Term:
        return self._static("base")

    @property
    def quote(self) -> Term:
        return self._static("quote")

    @property
    def symbol(self) -> Term:
        return self._static("symbol")

    @property
    def exchange(self) -> Term:
        return self._static("exchange")

    @property
    def listed_at(self) -> Term:
        return self._static("listed_at")

    @property
    def delisted_at(self) -> Term:
        """Later than all times for one that is still listed. Read ahead of its time it is the future."""
        return self._static("delisted_at")

    @property
    def age(self) -> Term:
        """How long it has been listed."""
        return self.time - self.listed_at

    def days_until(self, frame: pd.DataFrame, on: str, by: str = "symbol") -> Term:
        """
        Days to the instrument's next date in `frame[on]`, 0 on it. They have to be known ahead, such as unlocks by a
        contract: nothing checks since when a date was known.
        """
        from qx.chains.dates import DaysUntil

        return DaysUntil(self, frame, on, by)

    def _static(self, name: str) -> Term:
        from qx.chains.fields import Static

        return Static(self, name)

    # operators

    def __add__(self, other: Operand) -> Term:
        return binary("+", self, other)

    def __radd__(self, other: Operand) -> Term:
        return binary("+", other, self)

    def __sub__(self, other: Operand) -> Term:
        return binary("-", self, other)

    def __rsub__(self, other: Operand) -> Term:
        return binary("-", other, self)

    def __mul__(self, other: Operand) -> Term:
        return binary("*", self, other)

    def __rmul__(self, other: Operand) -> Term:
        return binary("*", other, self)

    def __truediv__(self, other: Operand) -> Term:
        return binary("/", self, other)

    def __rtruediv__(self, other: Operand) -> Term:
        return binary("/", other, self)

    def __pow__(self, other: Operand) -> Term:
        return binary("**", self, other)

    def __rpow__(self, other: Operand) -> Term:
        return binary("**", other, self)

    def __lt__(self, other: Operand) -> Term:
        return binary("<", self, other)

    def __le__(self, other: Operand) -> Term:
        return binary("<=", self, other)

    def __gt__(self, other: Operand) -> Term:
        return binary(">", self, other)

    def __ge__(self, other: Operand) -> Term:
        return binary(">=", self, other)

    def __eq__(self, other: object) -> Term:  # ty: ignore[incompatible-method-override]  a comparison, as in numpy
        return binary("==", self, other)

    def __ne__(self, other: object) -> Term:  # ty: ignore[incompatible-method-override]
        return binary("!=", self, other)

    def __and__(self, other: Operand) -> Term:
        return binary("&", self, other)

    def __rand__(self, other: Operand) -> Term:
        return binary("&", other, self)

    def __or__(self, other: Operand) -> Term:
        return binary("|", self, other)

    def __ror__(self, other: Operand) -> Term:
        return binary("|", other, self)

    def __invert__(self) -> Term:
        return Call("~", lambda x: through(lambda a: ~words.truths(a), x), (self,))

    def __neg__(self) -> Term:
        return Call("-", lambda x: through(operator.neg, x), (self,))

    def __abs__(self) -> Term:
        return self.abs()

    __hash__ = object.__hash__

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "nobody knows yet whether an expression is true: write & | ~ for and, or, not, and iff() for if"
        )

    # each value on its own

    def abs(self) -> Term:
        return self._say("abs", lambda x: through(np.abs, x))

    def log(self) -> Term:
        return self._say("log", lambda x: through(np.log, x))

    def ceil(self) -> Term:
        return self._say("ceil", lambda x: through(np.ceil, x))

    def notna(self) -> Term:
        return self._say("notna", lambda x: through(lambda a: ~np.isnan(a), x))

    def isna(self) -> Term:
        return self._say("isna", lambda x: through(np.isnan, x))

    def isin(self, values: Iterable[str | float]) -> Term:
        some = list(values)
        return self._say("isin", lambda x: through(lambda a: np.isin(a, some), x), some)

    def clip(self, lower: Operand | None = None, upper: Operand | None = None) -> Term:
        low, high = (wrap(end if other is None else other) for end, other in ((-np.inf, lower), (np.inf, upper)))
        how = lambda x, a, b: through(lambda x, a, b: np.minimum(np.maximum(x, a), b), x, a, b)
        return Call("clip", how, (self, low, high))

    def fillna(self, value: Operand) -> Term:
        return Call("fillna", lambda x, y: through(lambda a, b: np.where(np.isnan(a), b, a), x, y), (self, wrap(value)))

    # along time

    def lag(self, length: str) -> Term:
        return self._along("lag", words.lag, length)

    def ret(self, length: str) -> Term:
        """The return over a time, 0.1 for +10%."""
        return self._along("ret", words.ret, length)

    def diff(self, length: str) -> Term:
        return self._along("diff", words.diff, length)

    def ffill(self) -> Term:
        """The last known value. It knows as much of the past as is read: give the set a `history`."""
        return self._say("ffill", words.ffill)

    def at(self, schedule: str, tz: str | None = None) -> Term:
        """Its values at the times of a schedule, held until the next. One that is unknown then keeps the last."""
        from qx.chains.times import Held

        return Held(self, schedule, tz)

    def sum(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        return self._some("sum", over, across, min_count)

    def mean(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        return self._some("mean", over, across, min_count)

    def max(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        return self._some("max", over, across, min_count)

    def min(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        return self._some("min", over, across, min_count)

    def median(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        return self._some("median", over, across, min_count)

    def std(self, over: str | None = None, across: Across | None = None, min_count: int | None = None) -> Term:
        """Divided by one less than the count."""
        return self._some("std", over, across, min_count)

    def count(self, over: str | None = None, across: Across | None = None) -> Term:
        """How many are known."""
        return self._some("count", over, across, None)

    def zscore(self, over: str, min_count: int | None = None) -> Term:
        return (self - self.mean(over, min_count=min_count)) / self.std(over, min_count=min_count)

    def quantile(
        self, q: float, over: str | None = None, across: Across | None = None, min_count: int | None = None
    ) -> Term:
        return self._some("quantile", over, across, min_count, q)

    def corr(
        self, other: Operand, over: str | None = None, across: Across | None = None, min_count: int | None = None
    ) -> Term:
        """Along time, `min_count` is the whole window, if you do not say otherwise."""
        if (over is None) == (across is None):
            raise ValueError("corr goes over a time or across the symbols: corr(y, over='30d') or across='symbols'")
        if over is None:
            return Sectional("corr", words.corr_across, (self, wrap(other)), (_symbols(across),))
        how = lambda x, y: words.corr(x, y, over, min_count)
        return Call("corr", how, (self, wrap(other)), (over,), lengths.ns(over))

    # across the instruments of its set

    def rank(
        self,
        *,
        across: Across,
        desc: bool = False,
        method: Literal["average", "min", "max", "first", "dense"] = "average",
        pct: bool = False,
    ) -> Term:
        """1 for the smallest, or with `desc` for the largest. `method`: what equal ones get, as in pandas."""
        if method not in TIES:
            raise ValueError(f"rank has no method {method!r}; it has: {', '.join(TIES)}")
        said = {"desc": desc, "method": method, "pct": pct}
        how = lambda x: words.rank(x, desc, method, pct)
        return Sectional(
            "rank", how, (self,), (_symbols(across), *_named(said, desc=False, method="average", pct=False))
        )

    @overload
    def __rshift__(self, step: EntryBy) -> AChain: ...

    @overload
    def __rshift__(self, step: Next) -> Unfinished: ...

    def __rshift__(self, step: Next) -> AChain | Unfinished:
        from qx.chains.build import begin

        return begin(self, step)

    def if_has_position_then(self, policy: Leaving) -> Term:
        """
        What becomes of a position whose instrument leaves this universe. "wait_for_change", if you say nothing: it
        stays until the next signal, which closes it. "wait_for_close": only the exits close it. "close": at once.
        """
        from qx.chains.sets import Members

        return Members(self, policy)

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> NoReturn:
            if name.startswith("_"):
                raise AttributeError(name)
            there = ", ".join(sorted(n for n in dir(Expr) if not n.startswith("_")))
            raise AttributeError(f"an expression has no {name!r}; it has: {there}")

    def _say(self, name: str, how: Callable[[Value], Value], *said: object, over: int = 0) -> Term:
        return Call(name, how, (self,), said, over)

    def _along(self, name: str, how: Callable[[Value, str], Value], length: str) -> Term:
        return self._say(name, lambda x: how(x, length), length, over=lengths.ns(length))

    def _some(self, name: str, over: str | None, across: str | None, least: int | None, *more: float) -> Term:
        """A statistic over a time or across the symbols."""
        if (over is None) == (across is None):
            raise ValueError(f"{name} goes over a time or across the symbols: {name}('1d') or {name}(across='symbols')")
        if over is not None:
            said = (*more, over, *_named({"min_count": least}, min_count=None))
            how = lambda x: words.ALONG[name](x, over, least or 1, *more)
            return self._say(name, how, *said, over=lengths.ns(over))
        if least is not None:
            raise ValueError(f"{name}(across='symbols') has no min_count: ask count(across='symbols') in an iff()")
        return Sectional(name, lambda x: words.ACROSS[name](x, *more), (self,), (*more, _symbols(across)))


@dataclass(frozen=True, eq=False, repr=False)
class Constant(Expr):
    value: float | bool | str
    text: str

    def worth(self, r: Reads) -> Value:
        return self.value

    def told(self, say: Callable[[Expr], str]) -> str:
        return self.text


@dataclass(frozen=True, eq=False, repr=False)
class Call(Expr):
    """A word, what it does with the values of its parts, and what else was said to it."""

    name: str
    how: Callable[..., Value]
    of: tuple[Expr, ...]
    said: tuple[object, ...] = ()
    over: int = 0

    def back(self) -> int:
        return self.over

    def worth(self, r: Reads) -> Value:
        return self.how(*map(r, self.of))

    def parts(self) -> tuple[Expr, ...]:
        return self.of

    def told(self, say: Callable[[Expr], str]) -> str:
        first, *others = self.of
        if self.name in OPERATORS:
            return " ".join((inside(first, say), self.name, inside(others[0], say)))
        if self.name in ("~", "-"):
            return self.name + inside(first, say)
        if self.name.startswith("ta."):
            first, others = wrap(0.0), list(self.of)
        said = ", ".join([*map(say, others), *(str(s) if isinstance(s, Said) else repr(s) for s in self.said)])
        if self.name.startswith("ta."):
            return f"{self.name}({said})"
        return f"iff({say(first)}, {said})" if self.name == "iff" else f"{inside(first, say)}.{self.name}({said})"


class Sectional(Call):
    """One that sees only the rows of the sets that its values are read off."""

    def worth(self, r: Reads) -> Value:
        return self.how(*(r.within(x, self.sets()) for x in map(r, self.of)))


class Said(str):
    """An argument with its name, `desc=True`."""


def _named(said: dict[str, object], **usual: object) -> tuple[Said, ...]:
    return tuple(Said(f"{name}={value!r}") for name, value in said.items() if value != usual[name])


def _symbols(across: str | None) -> Said:
    if across != "symbols":
        raise ValueError(f"across={across!r}: it can be 'symbols'")
    return Said("across='symbols'")


def inside(x: Expr, say: Callable[[Expr], str] = repr) -> str:
    text = say(x)
    return f"({text})" if isinstance(x, Call) and x.name in OPERATORS and " " in text else text


OPERATORS: dict[str, Callable[..., Any]] = {
    "+": operator.add, "-": operator.sub, "*": operator.mul, "/": np.divide, "**": operator.pow,
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
    "&": lambda a, b: words.truths(a) & words.truths(b), "|": lambda a, b: words.truths(a) | words.truths(b),
}  # fmt: skip


def binary(name: str, a: object, b: object) -> Expr:
    try:
        parts = _beside(a, b), _beside(b, a)
    except TypeError:
        return NotImplemented
    return Call(name, lambda x, y: through(OPERATORS[name], x, y), parts)


def _beside(x: object, other: object) -> Expr:
    """A text next to a name is one; anywhere else it is a length of time."""
    if isinstance(x, str) and isinstance(other, Expr) and other.is_text():
        return Constant(x, repr(x))
    return wrap(x)


def wrap(x: object) -> Expr:
    """A number stays one for all; a text is a length of time."""
    if isinstance(x, Expr):
        return x
    if isinstance(x, str):
        return Constant(float(lengths.ns(x)), repr(x))
    if isinstance(x, bool | int | float | np.number):
        return Constant(x if isinstance(x, bool) else float(x), repr(x))
    raise TypeError(f"{x!r} is no expression and no number")


def iff(condition: Expr, a: Operand, b: Operand = np.nan) -> Expr:
    """`a` where the condition holds, `b` elsewhere; without it unknown, which is no signal."""
    what = lambda c, x, y: through(lambda c, x, y: np.where(words.truths(c), x, y), c, x, y)
    parts = wrap(condition), wrap(a), *(() if isinstance(b, float) and np.isnan(b) else (wrap(b),))
    return Call("iff", what if len(parts) == 3 else lambda c, x: what(c, x, np.nan), parts)
