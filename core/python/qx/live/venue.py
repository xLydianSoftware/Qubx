"""What a session on bars asks of a venue: the account, and that its orders get there."""

from dataclasses import dataclass, field
from typing import Protocol

from qx.live.exchange import Trade
from qx.orders import CANCEL, CANCEL_ALL, CANCEL_TAG, REDUCE_ONLY


@dataclass(frozen=True)
class Command:
    """An order or a cancel, as `qx.orders` codes it. Ids rise."""

    id: int
    code: int
    instrument: str
    qty: float
    price: float
    tag: int

    @property
    def cancels(self) -> bool:
        return self.code % REDUCE_ONLY in (CANCEL, CANCEL_ALL, CANCEL_TAG)


@dataclass(frozen=True)
class Account:
    """
    What the venue says, as `Book` has it: positions with average price and age, what each made by fees and funding,
    how many orders are open, and money per account. `mark`: last prices, however old.
    """

    time: int
    qty: dict[str, float]
    avg_price: dict[str, float]
    opened: dict[str, int]
    fees: dict[str, float]
    funding: dict[str, float]
    orders: dict[str, int]
    equity: dict[str, float]
    deposits: dict[str, float]
    mark: dict[str, float] = field(default_factory=dict)


class Venue(Protocol):
    def account(self) -> Account:
        """The account now. Raises when the venue does not answer; no answer is not "no position"."""

    def trades(self, since: int) -> list[Trade]:
        """All trades of the account from then on. A start asks for them when positions have no other explanation."""

    def send(self, commands: list[Command]) -> None:
        """
        Returns once each is there or was refused. One that is lost on the way goes again, under the same id. After a
        restart a cancel or an amend may come a second time, with all that came after it. So a cancel ends only orders
        with a smaller id than its own.
        """

    def arrived(self, ids: list[int]) -> set[int]:
        """Those orders that it has or had. What can still be on its way is waited for. Raises without an answer."""
