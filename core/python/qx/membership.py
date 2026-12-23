"""What a strategy's orders become for instruments that are no members of its universe, in simulations and live."""

import numpy as np
from numba import njit

from qx.market import Market
from qx.orders import (
    AMEND,
    CANCEL,
    CANCEL_ALL,
    CANCEL_OPENING,
    CANCEL_TAG,
    IMMEDIATE,
    LEFT,
    MARKET,
    OUTSIDE,
    POST_ONLY,
    QUOTE_ASK,
    QUOTE_BID,
    REDUCE_ONLY,
    TARGET,
    TRANSFER,
    Book,
    Orders,
)
from qx.strategy import AnyStrategy, has

# in `x`, beside the signals
MEMBERS = "members_"
CLOSE, WAIT, CHANGE = range(3)
LEAVES = {"close": CLOSE, "wait": WAIT, "change": CHANGE}

# lots, and what `leaves` says
type Rule = tuple[np.ndarray, int]


def rule(strategy: AnyStrategy, market: Market) -> Rule | None:
    """None for a strategy whose instruments are all members, always."""
    if not has(strategy, "members"):
        return None
    if (leaves := strategy.leaves()) not in LEAVES:
        raise ValueError(f"{type(strategy).__name__}.leaves() gives {leaves!r}; it can be {', '.join(LEAVES)}")
    return np.array([x.lot for x in market.instruments]), LEAVES[leaves]


@njit
def confine(orders: Orders, book: Book, members: np.ndarray, lots: np.ndarray, leaves: int, decided: bool) -> None:
    """Rewrites what a callback has written. `decided`: it was `decide`, after which those who left are seen to."""
    for c in range(orders.count[0]):
        code = orders.code[c]
        kind = code & (REDUCE_ONLY - 1)
        i = orders.instrument[c]
        if kind == TRANSFER or i < 0 or i >= len(members) or members[i]:
            continue
        if kind in (CANCEL, CANCEL_ALL, CANCEL_TAG, CANCEL_OPENING, AMEND):
            continue
        held, qty = book.qty[i], orders.qty[c]
        if kind in (QUOTE_BID, QUOTE_ASK):
            side = 1.0 if kind == QUOTE_BID else -1.0
            # a withdrawal passes
            orders.qty[c] = min(abs(qty), abs(held)) if held * side < 0 and leaves != CLOSE else 0.0
            continue
        change = qty - held if kind == TARGET else qty
        if kind == TARGET and abs(change) < lots[i] / 2:
            continue
        if held == 0 or leaves == CLOSE:
            orders.code[c] = OUTSIDE
        elif leaves == CHANGE and kind in (MARKET, TARGET):
            orders.code[c], orders.qty[c] = TARGET, 0.0
        elif held * change > 0:
            orders.code[c] = OUTSIDE
        elif kind == TARGET:
            orders.qty[c] = qty if held * qty > 0 else 0.0
        else:
            orders.code[c] = kind | REDUCE_ONLY | code & (POST_ONLY | IMMEDIATE)
    if not decided:
        return
    for i in range(len(members)):
        if members[i] or (book.qty[i] == 0 and book.resting[i] == 0):
            continue
        if leaves == CLOSE:
            orders.cancel_all(i)
            if book.qty[i] != 0:
                orders.target(i, 0.0, LEFT)
        elif book.resting[i] != 0:
            orders.send(CANCEL_OPENING, i, 0.0, 0.0, 0)
            if book.qty[i] >= 0:
                orders.send(QUOTE_BID, i, 0.0, np.nan, 0)
            if book.qty[i] <= 0:
                orders.send(QUOTE_ASK, i, 0.0, np.nan, 0)
