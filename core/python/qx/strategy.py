"""The contract between a strategy and the engine.

    class Seen(NamedTuple):
        side: Floats

    @dataclass(frozen=True)
    class Trend(Strategy[Seen]):
        fast: int = 20
        slow: int = 100

        def data(self) -> dict[str, Stream]:
            return {"px": bars("1h", history=f"{6 * self.slow}h")}

        def schedule(self) -> Schedule:
            return Every("1h")

        def signals(self, d: Market) -> Seen:
            up = ta.ema(d.px.close, self.fast) > ta.ema(d.px.close, self.slow)
            return Seen(side=d.px.close.like(np.where(up, 1.0, -1.0)))

        def decide(self, x: Seen, book: Book, orders: Orders) -> None:
            for i in range(len(book.qty)):
                orders.target(i, x.side[i] * 1000.0 / book.mark[i])

`signals` turns streams into arrays, once per run in research and over the recent window live. `decide` runs at every
decision time and reads the row of now. It is plain Python that numba compiles, so one function serves both.

The fields are the parameters. The engine asks for everything else by calling a method, and never calls one that a
strategy does not have. One that remembers something between its calls is a `StatefulStrategy[Seen, State]`.
"""

from collections import namedtuple
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields, replace
from enum import IntEnum
from functools import cached_property
from inspect import get_annotations, signature
from types import FunctionType
from typing import Annotated, Any, Generic, Literal, NamedTuple, Self, get_origin, get_type_hints

import numpy as np
from typing_extensions import TypeVar

from qx.market import Market, Stream
from qx.methods import with_methods
from qx.orders import Book, Event, Fill, News, Orders
from qx.panel import Panel
from qx.schedule import Schedule

# in what `signals` returns and `decide` reads: given as a Panel, read as an array of these
# to a type checker they are Any: numba reads one value or an array by the same name, which no type says
Floats = Annotated[np.ndarray | Any, float]
Ints = Annotated[np.ndarray | Any, int]
Bools = Annotated[np.ndarray | Any, bool]
Seen = TypeVar("Seen", default=None)
State = TypeVar("State", default=None)


class Callbacks(NamedTuple):
    """What the engine calls; None for what a strategy does not have."""

    decide: Callable | None
    on_fill: Callable | None
    on_data: Callable | None
    on_order: Callable | None
    shows: Callable | None


@dataclass(frozen=True)
class Base(Generic[Seen]):
    """What both kinds of strategies answer."""

    def data(self) -> dict[str, Stream]:
        """What it reads, by the name it has in `signals`: `{"px": bars("1h", history="60D")}`."""
        return {}

    def schedule(self) -> Schedule | None:
        """When `decide` is called; None: never, only events and fills call the strategy."""
        return None

    def signals(self, d: Market) -> Seen:
        """
        What the callbacks read as `x`. Of a Panel they get the row of the last decision, a value per instrument, so
        look back here, with `shift`. Panels on another grid are aligned to the decisions. True and False stay so, and
        before the first row it is False; other panels are numbers, NaN before it. Anything else reaches them as it
        is, such as strikes, or the rows of a stream for `on_data`: `d.trades.rows()`.

        A NamedTuple in it is a group with columns of its own, such as pairs of instruments: its panels are aligned in
        time only.
        """
        raise NotImplementedError

    def members(self, d: Market) -> Panel:
        """
        Who may be opened when, True or False, on any grid; without it, everybody always. The others trade only to
        reduce what is held, and what becomes of that `leaves` says.
        """
        raise NotImplementedError

    def leaves(self) -> Literal["close", "wait", "change"]:
        """
        What becomes of a position whose instrument is no member any more. "close": it is closed at that decision, by
        fills with the tag `qx.orders.LEFT`. "wait": it stays until the strategy closes it, and may shrink. "change":
        it stays until the strategy wants another one, whichever, and is closed then.
        """
        return "close"

    def wakes(self, d: Market) -> dict[int | str, Sequence[int] | None]:
        """
        What `on_data` is called for: a kind of `qx.events` or the name of a stream -> indices of instruments, None for
        all. A stream's rows come in the order they were known, before a decision at the same time.
        """
        raise NotImplementedError(f"{type(self).__name__} has on_data: say in wakes() what it listens to")

    def tags(self) -> type[IntEnum] | None:
        """The names of the tags it gives its orders, for the fills of a result: `Why.EXIT` in decide, "EXIT" there."""
        return None

    def late(self) -> Literal["skip", "hold"]:
        """Live, when bars are late: "skip" leaves out the late instruments, "hold" the whole decision, for pairs."""
        return "skip"

    def saved_as(self) -> str:
        """
        Live, the name that a journal has for this strategy and its state: that of its class. A class that is renamed
        or moved and should go on with its journal gives the old name here.
        """
        return type(self).__name__

    def says(self, shown: Any, names: tuple[str, ...]) -> str | None:
        """
        Live, after each decision: a message to people about what `shows` returned, or nothing. It is not compiled, and
        `self` is the strategy itself.
        """
        return None

    def replace(self, **parameters: Any) -> Self:
        """The same strategy with other parameters."""
        only_known(type(self), parameters)
        return replace(self, **parameters)

    def __init_subclass__(cls, **options: object) -> None:
        super().__init_subclass__(**options)
        declared = get_annotations(cls)
        for name in [*vars(cls), *declared]:
            value = vars(cls).get(name)
            # as the kind of strategy that it is says it
            asked = next((vars(k)[name] for k in cls.__mro__ if k.__module__ == __name__ and name in vars(k)), None)
            if name in ("state", "axes") and asked is None:
                raise TypeError(f"{cls.__name__} has {name}, so it is a StatefulStrategy[Seen, State]")
            if not isinstance(asked, FunctionType) or name.startswith("__"):
                continue
            if name in declared or not callable(value):
                raise TypeError(f"{cls.__name__}.{name} is a method: write def {name}{signature(asked)}")
            if name in Callbacks._fields and isinstance(value, FunctionType):
                if value.__code__.co_argcount != asked.__code__.co_argcount:
                    other = "" if issubclass(cls, StatefulStrategy) else "; one with a state is a StatefulStrategy"
                    raise TypeError(f"{cls.__name__}.{name}: write def {name}{signature(asked)}{other}")

    def check(self) -> None:
        """Raises when a class has parameters that `fields` would not see, or decisions without a schedule."""
        for kind in type(self).__mro__:
            declared = [a for a in get_annotations(kind).values() if "ClassVar" not in str(a)]
            if declared and "__dataclass_params__" not in vars(kind):
                raise TypeError(f"{kind.__name__} has parameters: decorate it with @dataclass(frozen=True)")
            typed = get_annotations(kind)
            for name, value in vars(kind).items():
                if isinstance(value, PLAIN) and name not in typed and not name.startswith("_"):
                    of = type(value).__name__
                    raise TypeError(f"{kind.__name__}.{name} has no type, so it is ignored: {name}: {of} = {value!r}")
        callbacks(self)

    @cached_property
    def params(self) -> tuple:
        """The parameters that the callbacks can read, as their `self`."""
        values = {}
        for f in fields(self):
            value = plain(getattr(self, f.name))
            if isinstance(value, (bool, int, float)) or hasattr(value, "_fields"):
                values[f.name] = value
            elif isinstance(value, tuple) and value and all(isinstance(plain(v), (int, float)) for v in value):
                values[f.name] = np.asarray(value, dtype=float)
        params = bundle("Params", values)
        return with_methods(type(params), type(self), tuple(filter(None, callbacks(self))))(*params)


@dataclass(frozen=True)
class Strategy(Base[Seen]):
    """`Seen`: what `signals` returns and the callbacks read, as `x`."""

    def decide(self, x: Seen, book: Book, orders: Orders) -> None:
        """
        Called at every time of the schedule. In this and the other callbacks, which are compiled, `self` has the
        parameters that are numbers, tuples of numbers or NamedTuples, and the methods that you write, compiled too.
        """
        raise NotImplementedError

    def on_fill(self, fill: Fill, x: Seen, book: Book, orders: Orders) -> None:
        """Called when an order fills, a contract settles or an account is liquidated."""
        raise NotImplementedError

    def on_data(self, event: Event, x: Seen, book: Book, orders: Orders) -> None:
        """Called for what `wakes` names. Where `signals` has panels, not before the first decision."""
        raise NotImplementedError

    def on_order(self, news: News, x: Seen, book: Book, orders: Orders) -> None:
        """Called when an order rests, ends or is refused."""
        raise NotImplementedError

    def shows(self, x: Seen, book: Book) -> Any:
        """
        What people want to see of it, after each `decide`: `-> Shown`, a NamedTuple of your own. Its types count:
        `float` is one value, `Floats` one per instrument, a NamedTuple of such fields a table of its own. A simulation
        has it as `result.shown`; live it goes to the journal, and from there to dashboards.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class StatefulStrategy(Base[Seen], Generic[Seen, State]):
    """One that remembers: every callback of `Strategy` gets its state too, and writes into it."""

    def state(self, d: Market) -> State:
        """What the callbacks remember, at the start: arrays that they write into, of any shape. See `zeros`."""
        raise NotImplementedError

    def axes(self, d: Market) -> dict[str, tuple[Sequence[str], ...]]:
        """
        Live, the state is saved by name, so a value finds its place again when the instruments have changed. Of an
        array that is not one value per instrument this gives the names along each axis: `{"seen": (hours, pairs)}`.
        """
        return {}

    def decide(self, x: Seen, book: Book, orders: Orders, state: State) -> None:
        raise NotImplementedError

    def on_fill(self, fill: Fill, x: Seen, book: Book, orders: Orders, state: State) -> None:
        raise NotImplementedError

    def on_data(self, event: Event, x: Seen, book: Book, orders: Orders, state: State) -> None:
        raise NotImplementedError

    def on_order(self, news: News, x: Seen, book: Book, orders: Orders, state: State) -> None:
        raise NotImplementedError

    def shows(self, x: Seen, book: Book, state: State) -> Any:
        raise NotImplementedError


def plain(value: Any) -> Any:
    """A number of numpy, such as one of `np.arange`, as Python's own."""
    number = isinstance(value, (np.bool_, np.integer, np.floating)) and not isinstance(value, np.timedelta64)
    return value.item() if number else value


def zeros[S](kind: type[S], d: Market) -> S:
    """`zeros(State, d)`: a zero, or False, for each instrument, in every field: they are Floats, Ints or Bools."""
    arrays = {}
    for name, what in get_type_hints(kind, include_extras=True).items():
        if get_origin(what) is not Annotated:
            raise TypeError(f"{kind.__name__}.{name} is {what}: say Floats, Ints or Bools, or make it in state()")
        arrays[name] = np.zeros(len(d.names), what.__metadata__[0])
    return kind(**arrays)


# of whatever signals and state
AnyStrategy = Base[Any]


def has(strategy: AnyStrategy, method: str) -> bool:
    return any(method in vars(kind) for kind in type(strategy).__mro__ if kind.__module__ != __name__)


def callbacks(strategy: AnyStrategy) -> Callbacks:
    kind = type(strategy)
    found = Callbacks(*(getattr(kind, name) if has(strategy, name) else None for name in Callbacks._fields))
    if (found.decide is None) != (strategy.schedule() is None):
        raise TypeError(f"{kind.__name__} needs both or neither: schedule(), when it decides, and decide()")
    if found.shows and not found.decide:
        raise TypeError(f"{kind.__name__}.shows() is called after each decide(), which it does not have")
    if has(strategy, "members") and not found.decide:
        raise TypeError(f"{kind.__name__}.members() is read at each decide(), which it does not have")
    return found


def remembered(strategy: AnyStrategy, market: Market) -> tuple[tuple, dict[str, tuple[Sequence[str], ...]]]:
    """
    What the callbacks get beyond the rest: the state they start with, if there is one. And the names along each of its
    arrays' axes, as far as they are known.
    """
    if not isinstance(strategy, StatefulStrategy):
        return (), {}
    values = named(strategy.state(market))
    for name, value in values.items():
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"state {name!r} is {value!r}, which nothing can write into: np.full(len(d.names), {value!r})"
            )
    axes = {name: (market.names,) for name, value in values.items() if value.shape == (len(market.names),)}
    return (bundle("State", values),), dict.fromkeys(values, ()) | axes | strategy.axes(market)


def arrays(state: tuple) -> dict[str, np.ndarray]:
    """Of what `remembered` gave, by name."""
    return state[0]._asdict() if state else {}


def only_known(kind: type[AnyStrategy], names: Iterable[str]) -> None:
    """Raises when a strategy has no parameter of such a name."""
    have = [f.name for f in fields(kind) if f.init]
    if unknown := [name for name in names if name not in have]:
        it_has = f"it has: {', '.join(have)}" if have else "it has none"
        raise TypeError(f"{kind.__name__} has no parameter {', '.join(unknown)}; {it_has}")


def named(values: Any) -> dict[str, Any]:
    """The fields of a NamedTuple."""
    if not hasattr(values, "_asdict"):
        raise TypeError(f"signals() and state() return a NamedTuple of your own, not {type(values).__name__}")
    return values._asdict()


_bundles: dict[tuple, type] = {}
PLAIN = (bool, int, float, str, tuple)


def bundle(name: str, values: dict[str, Any]) -> tuple:
    """A namedtuple, which numba reads by field name. One class per set of fields, so compiled code is reused."""
    if not values:
        values = {"_": 0}
    key = (name, *values)
    if key not in _bundles:
        _bundles[key] = namedtuple(name, [k if k != "_" else "empty" for k in values])
    return _bundles[key](*values.values())
