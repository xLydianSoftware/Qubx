"""The account of a live run at one moment, as it is written to the journal every minute."""

from collections.abc import Mapping
from typing import TypedDict


class Position(TypedDict):
    """Money in the currency of its account. An unknown price, of what is not held, is None."""

    account: str
    qty: float
    price: float | None
    avg_price: float
    worth: float  # signed
    made: float  # since the run began, all in
    unrealized: float
    fees: float
    funding: float


class Money(TypedDict):
    """An account. `price`, `fees` and `funding` add up to what it made, each signed as it changed the equity."""

    capital: float
    equity: float
    price: float
    fees: float
    funding: float
    gross: float  # leverage
    net: float


class Standing(TypedDict):
    """All accounts together, and each."""

    capital: float
    equity: float
    gross: float  # leverage
    net: float
    accounts: dict[str, Money]
    positions: dict[str, Position]


def position(
    account: str,
    qty: float,
    price: float,
    avg_price: float,
    multiplier: float,
    made: float,
    fees: float,
    funding: float,
) -> Position:
    worth, unrealized = (qty * price * multiplier, qty * (price - avg_price) * multiplier) if qty else (0.0, 0.0)
    return Position(
        account=account,
        qty=qty,
        price=price if price == price else None,
        avg_price=avg_price if qty else 0.0,
        worth=worth,
        made=made,
        unrealized=unrealized,
        fees=fees,
        funding=funding,
    )


def standing(deposits: Mapping[str, float], positions: dict[str, Position]) -> Standing:
    accounts = {
        name: _money(paid_in, [p for p in positions.values() if p["account"] == name])
        for name, paid_in in deposits.items()
    }
    whole = _money(sum(deposits.values()), list(positions.values()))
    return Standing(
        capital=whole["capital"],
        equity=whole["equity"],
        gross=whole["gross"],
        net=whole["net"],
        accounts=accounts,
        positions=positions,
    )


def _money(capital: float, positions: list[Position]) -> Money:
    made, fees, funding = (sum(p[part] for p in positions) for part in ("made", "fees", "funding"))
    equity, worths = capital + made, [p["worth"] for p in positions]
    share = 1 / equity if equity > 0 else 0.0
    return Money(
        capital=capital,
        equity=equity,
        price=made - fees - funding,
        fees=fees,
        funding=funding,
        gross=sum(map(abs, worths)) * share,
        net=sum(worths) * share,
    )
