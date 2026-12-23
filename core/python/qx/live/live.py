"""What a run on bars and one on events have in common for whoever looks at it from outside, or asks something of it."""

from collections.abc import Callable, Coroutine
from typing import Any, Protocol, TypedDict

from qx.live.feed import Counts
from qx.live.standing import Standing
from qx.market import Instrument
from qx.strategy import AnyStrategy

# gets the book, the orders and, if the strategy has one, the state
type Does = Callable[..., Any]


class Open(TypedDict):
    """An order that may still do something."""

    id: int
    instrument: str
    type: str
    qty: float
    price: float
    status: str


def resting(name: str, order: tuple[int, int, float, float, bool]) -> Open:
    """`order`: as the kernel has it."""
    _, id, price, qty, stop = order
    return Open(id=id, instrument=name, type="stop" if stop else "limit", qty=qty, price=price, status="OPEN")


class Pulse(TypedDict):
    waiting: int  # events that came since the engine last took some, when it did
    late: list[str]  # streams with data that should be here
    delay: float | None  # seconds from when the last decision was due until it was made
    connections: Counts  # since the start
    heard: dict[str, dict[str, int]]  # by exchange and stream, up to when it is known


class Live(Protocol):
    strategy: AnyStrategy
    names: tuple[str, ...]
    instruments: tuple[Instrument, ...]
    paused: bool  # it makes no decisions; what it holds and its open orders stay

    def trade(self, stop: int) -> Coroutine[Any, Any, None]:
        """Until then. Whatever else is called, is between two of its steps."""
        ...

    def standing(self, t: int) -> Standing: ...

    def pulse(self, t: int) -> Pulse: ...

    def orders(self) -> list[Open]: ...

    def act(self, does: Does, note: dict[str, Any] | None) -> Any:
        """Sends the orders that it writes and keeps its state, with `note` in the journal. None: it only looks."""
        ...
