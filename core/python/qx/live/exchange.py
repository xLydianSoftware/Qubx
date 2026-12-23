"""What a venue must offer to take real orders. There is only a made-up one behind it so far, in the tests."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Placed:
    """An order on its way. `id` is ours and new: the venue takes one order with it and no second."""

    id: int
    instrument: str
    qty: float
    price: float | None  # None: whatever the market gives
    reduce: bool = False
    post: bool = False


@dataclass(frozen=True)
class Report:
    """An order as the venue knows it. Once ended it never changes, and `filled` is all that it will ever have."""

    id: int
    ended: bool
    filled: float  # without a sign
    price: float | None = None
    why: str = ""  # it ended without a trade or a cancel


@dataclass(frozen=True)
class Trade:
    """`id` tells it from every other trade, however often it is told. `order` is 0 when it was none of ours."""

    id: str
    order: int
    instrument: str
    qty: float
    price: float
    fee: float  # below zero: it was paid
    time: int
    maker: bool = False


class Refused(Exception):
    """The venue has read the request and did nothing. Any other error leaves open what it did."""


class Exchange(Protocol):
    """
    Requests about an order carry a time, `until`, after which the venue does nothing with them, however late they
    arrive. So a time comes when "no such order" means that there never will be one.
    """

    async def place(self, order: Placed, until: int) -> None: ...

    async def amend(self, id: int, price: float, until: int) -> None: ...

    async def cancel(self, id: int, until: int) -> None: ...

    async def report(self, id: int) -> Report | None:
        """None: the venue has no order with this id."""

    async def open_orders(self) -> list[Report]: ...

    async def trades(self, since: int) -> list[Trade]:
        """All trades of the account from then on, also those not ours. New ones may be missing for a while."""

    async def positions(self) -> dict[str, float]:
        """With at least every trade that `trades` has listed."""

    async def listen(self, hear: Callable[[Report | Trade], None], opened: Callable[[], None]) -> None:
        """
        Until it is cancelled: tells what happens, in any order, some of it twice or never. Calls `opened` whenever it
        listens anew: what happened before may not have been told.
        """
