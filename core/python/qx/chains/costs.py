"""What trading costs: `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`."""

from dataclasses import dataclass, field
from typing import Self

from qx.data import Fees


@dataclass(frozen=True)
class Costs:
    """`fees`: of each exchange. `funding`: positions in perpetuals pay it, as they always do here."""

    fees: dict[str, Fees] = field(default_factory=dict)
    funding: bool = False

    def __add__(self, other: Self) -> Self:
        if not isinstance(other, Costs):
            raise TypeError(f"{other!r} is no cost: add U.fees(maker=, taker=) and funding()")
        if twice := [name for name in self.fees if other.fees.get(name, self.fees[name]) != self.fees[name]]:
            raise ValueError(f"two different fees for {twice[0]}: an exchange has one pair")
        return type(self)(self.fees | other.fees, self.funding or other.funding)

    def __str__(self) -> str:
        fees = [f"{name} {fee.maker:.4%} as maker, {fee.taker:.4%} as taker" for name, fee in self.fees.items()]
        return "; ".join([*fees, *(["funding"] if self.funding else [])])


def funding() -> Costs:
    return Costs(funding=True)
