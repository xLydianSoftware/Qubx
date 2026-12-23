"""Expressions on a market: each is worked out once."""

import numpy as np

from qx.chains.expression import Expr
from qx.chains.fields import Home, called
from qx.chains.values import Value, over_time, through
from qx.market import Market, Stream
from qx.panel import Panel, Table


class Reading:
    """`only`: a table that stands for every stream, to look at what does not change with time."""

    def __init__(self, market: Market, only: Table | None = None):
        self.market, self._only = market, only
        self._known: dict[_Same, Value] = {}

    def __call__(self, x: Expr) -> Value:
        # by identity: == on expressions makes another one
        if (found := self._known.get(_Same(x))) is None:
            found = self._known[_Same(x)] = x.worth(self)
        return found

    def table(self, stream: Stream) -> Table:
        return self._only or self.market.data[called(stream)]

    def own(self, x: Panel, of: Expr) -> Panel:
        """The column of a set that is one instrument, which then goes with all others."""
        if not (isinstance(of, Home) and of.single):
            return x
        name = of.picked[0]
        if name not in x.instruments:
            raise LookupError(f"{name} is not among the instruments of this run")
        i = x.instruments.index(name)
        return Panel(x.values[:, i : i + 1], x.end, (name,))

    def holds(self, of: Expr) -> Panel:
        """For whom something is true: never for those outside the sets that it is read off."""
        x = over_time(self(of), "a condition")
        if x.values.dtype != bool:
            raise TypeError(f"{of!r} is a number, and a universe or a set is what is true or false, such as x > 0")
        return self._among(x, of.sets(), False)

    def within(self, x: Value, sets: tuple[Expr, ...]) -> Value:
        """The values of the instruments that are in all of the sets; the others are unknown."""
        return self._among(x, sets, np.nan) if isinstance(x, Panel) else x

    def _among(self, x: Panel, sets: tuple[Expr, ...], other: float | bool) -> Panel:
        for one in sets:
            if not (isinstance(one, Home) and one.single):
                x = over_time(through(lambda a, b: np.where(b, a, other), x, self.holds(one)), "a set")
        return x


class _Same:
    __slots__ = ("x",)

    def __init__(self, x: Expr):
        self.x = x

    def __hash__(self) -> int:
        return id(self.x)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Same) and self.x is other.x
