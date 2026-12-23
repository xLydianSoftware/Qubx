"""
The prices of an open position, for exits: `when(U.close >= 1.3 * position.open_price)`. They are known in a run only,
so such an expression is taken apart into `times * price + plus`, which the compiled strategy works out.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, NoReturn

from qx.chains.expression import Call, Expr, Reads, wrap
from qx.chains.values import Value

COMPARE = (">=", ">", "<=", "<")


@dataclass(frozen=True, eq=False, repr=False)
class Price(Expr):
    name: str

    @property
    def of_position(self) -> bool:
        return True

    def worth(self, r: Reads) -> Value:
        raise ValueError(f"{self!r} is known in exits only: when(U.close >= 1.3 * {self!r}), take(1.01 * {self!r})")

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"position.{self.name}"


class Position:
    """`open_price`: of the fill that opened it. `avg_price`: of all it holds."""

    open_price = Price("open_price")
    avg_price = Price("avg_price")

    def __getattr__(self, name: str) -> NoReturn:
        raise AttributeError(f"a position has no {name!r}; it has: open_price, avg_price")


position = Position()


class Line(NamedTuple):
    """`times * price + plus`."""

    price: Price
    times: Expr
    plus: Expr


class Level(NamedTuple):
    """Holds when the line compares so with 0."""

    line: Line
    compare: str


class _Parts(NamedTuple):
    """Of a line; None: there is no such part."""

    price: Price | None
    times: Expr | None
    plus: Expr | None


def level(x: Expr) -> Level:
    if not isinstance(x, Call) or x.name not in COMPARE:
        raise ValueError(
            f"{x!r} reads the position, so it has to be one comparison: U.close >= 1.3 * position.open_price"
        )
    a, b = x.of
    return Level(line(a - b), x.name)


def line(x: Expr) -> Line:
    """One without a price has 0 times one."""
    found = _taken_apart(x)
    return Line(
        Position.open_price if found.price is None else found.price,
        wrap(0.0) if found.times is None else found.times,
        wrap(0.0) if found.plus is None else found.plus,
    )


def _taken_apart(x: Expr) -> _Parts:
    if isinstance(x, Price):
        return _Parts(x, wrap(1.0), None)
    if not x.of_position:
        return _Parts(None, None, x)
    if isinstance(x, Call) and x.name in ("+", "-", "*", "/"):
        a, b = map(_taken_apart, x.of)
        if x.name in ("+", "-"):
            if a.price is not None and b.price is not None and a.price is not b.price:
                raise ValueError(f"{x!r} reads two prices of the position, and it can be one")
            minus = x.name == "-"
            return _Parts(
                b.price if a.price is None else a.price, _sum(a.times, b.times, minus), _sum(a.plus, b.plus, minus)
            )
        if x.name == "*" and a.price is None:
            a, b = b, a
        if b.price is None and b.plus is not None:
            return _Parts(a.price, _scaled(a.times, b.plus, x.name), _scaled(a.plus, b.plus, x.name))
    raise ValueError(f"{x!r}: a price of the position can be multiplied, and something added to it")


def _scaled(a: Expr | None, by: Expr, how: str) -> Expr | None:
    if a is None:
        return None
    return a * by if how == "*" else a / by


def _sum(a: Expr | None, b: Expr | None, minus: bool) -> Expr | None:
    if b is None:
        return a
    if a is None:
        return -b if minus else b
    return a - b if minus else a + b
