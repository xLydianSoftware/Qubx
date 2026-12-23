"""What `decide` reads and writes: the book, the order desk and the last fill. Works in plain Python and in numba."""

from typing import NamedTuple, SupportsIndex

import llvmlite.binding as llvm
import numpy as np
from numba import njit, types

from qx._kernel import addresses
from qx.methods import compiled

# order ids of fills the venue made itself, mirrored in src/venue.rs
SETTLED, LIQUIDATED = 0, -1
# mirrored in src/order.rs
MARKET, LIMIT, STOP, TARGET, CANCEL, CANCEL_ALL, CANCEL_TAG, TRANSFER, QUOTE_BID, QUOTE_ASK, AMEND = range(11)
REDUCE_ONLY, POST_ONLY, IMMEDIATE = 16, 32, 64

# news of an order; a refusal is one too
RESTING, ENDED = 0, -1

REFUSALS = {
    1: "below lot",
    2: "below min notional",
    3: "no price",
    4: "nothing to reduce",
    5: "invalid price",
    6: "invalid quantity",
    7: "would take",
    8: "no liquidity",
    9: "expired",
    10: "below the transfer fee",
    11: "not enough money",
    12: "no equity",
    13: "beyond the leverage",
    14: "no spread or impact",
    15: "too many messages",
    16: "frozen by the protection",
    17: "no such order",
}


@compiled
class Book(NamedTuple):
    """
    What we know now. Positions and prices per instrument; the best `bid` and `ask` only in runs on events.
    `resting`: how many orders of ours are not done yet, also those on their way; `opened`: when the position began, in
    ns, or 0; `funding`, `fees`: what they have added so far, so below zero when paid.

    Money is as of the last decision, fill or row of the report. `total()` is the equity of all accounts together. By
    account, each in its own currency: `equity`, without what is still `arriving` from another one; `deposits`, paid in
    and moved in, less what was moved out.
    `orders_left` and `quotes_left`: how many orders, and quotes of how many instruments, an account may send now;
    no quotes while we know that its protection holds.
    """

    qty: np.ndarray
    avg_price: np.ndarray
    mark: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    opened: np.ndarray
    resting: np.ndarray
    funding: np.ndarray
    fees: np.ndarray
    equity: np.ndarray
    deposits: np.ndarray
    arriving: np.ndarray
    orders_left: np.ndarray
    quotes_left: np.ndarray
    worth: np.ndarray  # one cell, for `total`
    clock: np.ndarray  # one cell, for `now`
    engine: np.ndarray  # its address, for `depth`

    def total(self) -> float:
        """The equity of all accounts and what is on its way between them, in the reporting currency."""
        return self.worth[0]

    def now(self) -> int:
        """The time, in ns."""
        return self.clock[0]


llvm.add_symbol("qx_depth", addresses()[1])
_depth = types.ExternalFunction("qx_depth", types.float64(types.int64, types.int64, types.int64, types.float64))


@njit
def depth(book: Book, i: SupportsIndex, side: int, price: float) -> float:
    """
    The quantity that rests on one side, +1 for bids and -1 for asks, from the best price down to this one. NaN when the
    data does not show it: bars show no book, and quotes only the best price.
    """
    return _depth(book.engine[0], i, side, price)


class Fill(NamedTuple):
    """`order` is the id the order got, or one of `SETTLED` and `LIQUIDATED`."""

    instrument: int
    qty: float
    price: float
    tag: int
    order: int


class News(NamedTuple):
    """
    What became of an order, beside its fills: `RESTING` when the venue took it or its new price, `ENDED` when what was
    left is cancelled, or the number of a refusal in `REFUSALS`.
    """

    instrument: int
    order: int
    what: int


class Event(NamedTuple):
    """
    A row of `qx.events` as `on_data` gets it; of an update of the book, its last row. The book already shows it.

    Of a stream `book` that `wakes` names, it says only which row: `if event.kind == x.book.kind` then
    `x.book.<column>[event.row]` is the value.
    """

    instrument: int
    kind: int
    side: int
    price: float
    size: float
    row: int


@compiled
class Orders(NamedTuple):
    """Orders go out when `decide` returns. Quantities are signed: positive buys. Each call returns the order's id."""

    count: np.ndarray
    next_id: np.ndarray
    code: np.ndarray
    instrument: np.ndarray
    qty: np.ndarray
    price: np.ndarray
    tag: np.ndarray

    def send(self, code: int, i: SupportsIndex, qty: float, price: float, tag: SupportsIndex) -> int:
        c = self.count[0]
        if c == len(self.code):
            raise ValueError("too many orders in one decision")
        self.code[c], self.instrument[c], self.qty[c], self.price[c], self.tag[c] = code, i, qty, price, tag
        self.count[0] = c + 1
        self.next_id[0] += 1
        return self.next_id[0] - 1

    def target(self, i: SupportsIndex, qty: float, tag: int = 0) -> int:
        """Trade to this position at the market. What earlier market orders are still to bring counts as there."""
        return self.send(TARGET, i, qty, 0.0, tag)

    def market(self, i: SupportsIndex, qty: float, tag: int = 0) -> int:
        return self.send(MARKET, i, qty, 0.0, tag)

    def limit(
        self,
        i: SupportsIndex,
        qty: float,
        price: float,
        tag: int = 0,
        reduce: bool = False,
        post: bool = False,
        now: bool = False,
    ) -> int:
        """`post`: refused if it would take. `now`: what does not trade on arrival is cancelled."""
        flags = (REDUCE_ONLY if reduce else 0) + (POST_ONLY if post else 0) + (IMMEDIATE if now else 0)
        return self.send(LIMIT + flags, i, qty, price, tag)

    def quote(self, i: SupportsIndex, bid: float, bid_qty: float, ask: float, ask_qty: float, tag: int = 0) -> None:
        """
        Our standing quote is now this. A side with price NaN or quantity 0 is withdrawn, an unchanged one keeps its
        place in the queue and is not sent again. Quotes never take.
        """
        self.send(QUOTE_BID, i, bid_qty, bid, tag)
        self.send(QUOTE_ASK, i, ask_qty, ask, tag)

    def stop(self, i: SupportsIndex, qty: float, price: float, tag: int = 0) -> int:
        """Closes at the market once the price is reached; never opens a position."""
        return self.send(STOP + REDUCE_ONLY, i, qty, price, tag)

    def cancel(self, i: SupportsIndex, order: int) -> None:
        """Of one that is over, or never was, `result.refused` says "no such order", with its id as `tag`."""
        self.send(CANCEL, i, 0.0, 0.0, order)

    def amend(self, i: SupportsIndex, order: int, price: float) -> None:
        """
        What is left of the order goes to this price, at the end of the queue there. One message, and it cannot trade
        twice, as a cancel and a new order can when the old one is filled in between. An amend that never leaves, for
        its price or for too many messages, changes nothing and is no news.
        """
        self.send(AMEND, i, 0.0, price, order)

    def cancel_all(self, i: SupportsIndex) -> None:
        self.send(CANCEL_ALL, i, 0.0, 0.0, 0)

    def cancel_tag(self, i: SupportsIndex, tag: int) -> None:
        self.send(CANCEL_TAG, i, 0.0, 0.0, tag)

    def transfer(self, source: SupportsIndex, target: SupportsIndex, amount: float) -> None:
        """
        Move money between two accounts of the same currency. The run's `Transfers` say when it lands and what it costs.
        """
        self.send(TRANSFER, source, amount, 0.0, target)
