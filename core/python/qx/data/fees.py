"""What each exchange charges an account without volume discounts, as fractions of the notional."""

from collections.abc import Mapping
from typing import NamedTuple


class Fees(NamedTuple):
    maker: float
    taker: float


BASE = {
    "BINANCE": Fees(0.0010, 0.0010),
    "BINANCE.UM": Fees(0.0002, 0.0005),
    # hyperliquid.gitbook.io/hyperliquid-docs/trading/fees, read on 2026-12-23
    "HYPERLIQUID": Fees(0.0004, 0.0007),
    "HYPERLIQUID.F": Fees(0.00015, 0.00045),
    "KRAKEN.F": Fees(0.0002, 0.0005),
    "OKX.F": Fees(0.0002, 0.0005),
}


def of(exchange: str, own: Mapping[str, Fees]) -> Fees:
    fees = own.get(exchange) or BASE.get(exchange)
    if fees is None:
        raise LookupError(f"no fees known for {exchange}: pass fees={{{exchange!r}: Fees(maker, taker)}}")
    return Fees(*fees)
