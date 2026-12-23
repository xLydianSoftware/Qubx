"""The account of a live run at one moment, as it is written to the journal every minute."""

from typing import TypedDict


class Position(TypedDict):
    """Money in the currency of the account. An unknown price, of what is not held, is None."""

    qty: float
    price: float | None
    avg_price: float
    worth: float  # signed
    made: float  # since the run began, all in
    unrealized: float
    fees: float
    funding: float


class Standing(TypedDict):
    capital: float
    equity: float
    gross: float  # leverage
    net: float
    positions: dict[str, Position]


def position(
    qty: float, price: float, avg_price: float, multiplier: float, made: float, fees: float, funding: float
) -> Position:
    worth, unrealized = (qty * price * multiplier, qty * (price - avg_price) * multiplier) if qty else (0.0, 0.0)
    return Position(
        qty=qty,
        price=price if price == price else None,
        avg_price=avg_price if qty else 0.0,
        worth=worth,
        made=made,
        unrealized=unrealized,
        fees=fees,
        funding=funding,
    )


def standing(capital: float, positions: dict[str, Position]) -> Standing:
    equity = capital + sum(p["made"] for p in positions.values())
    worths = [p["worth"] for p in positions.values()]
    share = 1 / equity if equity > 0 else 0.0
    gross, net = sum(map(abs, worths)) * share, sum(worths) * share
    return Standing(capital=capital, equity=equity, gross=gross, net=net, positions=positions)
