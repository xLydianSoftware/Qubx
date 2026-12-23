"""Money in several accounts, and signals over groups of instruments."""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Instrument, Market, Panel, StatefulStrategy, Table, Transfers, bars, simulate
from qx.schedule import Every

HOUR = pd.Timedelta("1h").value
START = pd.Timestamp("2024-01-01")
FIRST = START.value + HOUR
NAMES = ("X:A", "Y:A", "X:B", "Y:B")


def market(rows: int = 6) -> Market:
    end = START.value + HOUR * np.arange(1, rows + 1)
    price = Panel(np.full((rows, 4), 10.0), end, NAMES)
    px = Table("ohlc", {c: price for c in ("open", "high", "low", "close")}, start=end - HOUR)
    instruments = tuple(Instrument(n, 0.01, 0.001, taker=0.0, account=n[0], maker=0.0002) for n in NAMES)
    return Market(instruments, px, {"px": px})


class Pairs(NamedTuple):
    long: np.ndarray
    short: np.ndarray
    size: Panel


@dataclass(frozen=True)
class Hedged(StatefulStrategy):
    """Holds each pair long on one account and short on the other; moves money once."""

    def data(self):
        return {"px": bars("1h")}

    def schedule(self):
        return Every("1h")

    def signals(self, d):
        size = Panel(np.arange(12.0).reshape(6, 2), d.px.end, ("A", "B"))
        return given(pairs=Pairs(np.array([0, 2]), np.array([1, 3]), size))

    def state(self, d):
        return given(seen=np.zeros((len(d.instruments), 2)))

    def decide(self, x, book, orders, state):
        k = (book.now() - FIRST) // HOUR
        for j in range(2):
            orders.target(x.pairs.long[j], x.pairs.size[j])
            orders.target(x.pairs.short[j], -x.pairs.size[j])
        state.seen[:, 0] += book.arriving[1]
        if k == 1:
            orders.transfer(0, 1, 100.0)


@pytest.mark.parametrize("compiled", [True, False])
def test_a_group_keeps_its_own_columns(compiled):
    capital = {"X": 1000.0, "Y": 1000.0}
    r = simulate(Hedged(), market(), "2024-01-01", "2024-01-01 06:00", capital, report="1h", compile=compiled)
    # decided at the end of a bar, filled at the next open
    np.testing.assert_array_equal(r.cells.qty.iloc[2], [2, -2, 3, -3])


def test_the_arrays_of_the_state_can_be_read_after_the_run():
    seen = np.zeros((4, 2))
    kind = type("Taped", (Hedged,), {"state": lambda self, d: given(seen=seen)})
    simulate(
        kind(), market(), "2024-01-01", "2024-01-01 06:00", {"X": 1000.0, "Y": 1000.0}, transfers=Transfers("90min")
    )
    np.testing.assert_array_equal(seen, [[100, 0]] * 4)


def test_a_transfer_takes_time_and_costs_its_fee():
    terms = Transfers("90min", fee_bps=10.0, fee=1.0)
    r = simulate(
        Hedged(), market(), "2024-01-01", "2024-01-01 06:00", {"X": 1000.0, "Y": 1000.0}, transfers=terms, report="1h"
    )  # fmt: skip
    np.testing.assert_allclose(r.equities["X"], [1000, 900, 900, 900, 900, 900])
    # on its way it is Y's already
    np.testing.assert_allclose(r.equities["Y"], [1000, 1098.9, 1098.9, 1098.9, 1098.9, 1098.9])
    np.testing.assert_allclose(r.transfers.sum(), [-100, 98.9])
    np.testing.assert_allclose(r.equity, [2000, 1998.9, 1998.9, 1998.9, 1998.9, 1998.9])


@dataclass(frozen=True)
class Sends(Hedged):
    amount: float = 0.0

    def decide(self, x, book, orders, state):
        if book.now() == FIRST:
            orders.transfer(1, 0, self.amount)
            orders.transfer(1, 0, 600.0)


@pytest.mark.parametrize(
    ("amount", "why"),
    [
        (np.nan, "invalid quantity"),
        (np.inf, "invalid quantity"),
        (-5.0, "invalid quantity"),
        (0.0, "invalid quantity"),
        (1.0, "below the transfer fee"),
        (1000.01, "not enough money"),
        (500.0, None),
    ],
)
def test_a_transfer_that_makes_no_sense_is_refused_and_recorded(amount, why):
    r = simulate(
        Sends(amount=amount), market(), "2024-01-01", "2024-01-01 06:00", {"X": 1000.0, "Y": 1000.0},
        transfers=Transfers("1h", fee=1.0), report="1h",
    )  # fmt: skip
    # without the first one the second goes; after a good first one there is not enough left
    expected = (0, amount, why) if why else (0, 600.0, "not enough money")
    assert len(r.refused) == 1 and r.refused["instrument"][0] == "account Y"
    np.testing.assert_equal((r.refused["tag"][0], r.refused["qty"][0], r.refused["why"][0]), expected)
    sent = 600.0 if why else 500.0
    np.testing.assert_allclose(r.equities.iloc[-1], [1000 + sent - 1, 1000 - sent])


@dataclass(frozen=True)
class Withdraws(Hedged):
    amount: float = 0.0

    def decide(self, x, book, orders, state):
        if book.now() == FIRST:
            orders.target(0, 80.0)
        elif book.now() == FIRST + HOUR:
            orders.transfer(0, 1, self.amount)


@pytest.mark.parametrize("amount", [599.0, 601.0])
@pytest.mark.parametrize("holds", ["leverage", "tiers"])
def test_money_that_positions_need_cannot_be_moved(amount, holds):
    m, leverage = market(), 2.0  # 80 at 10 need half of 800
    if holds == "tiers":
        tiers = ((0.0, 0.25), (400.0, 0.75))  # 100 of the first 400 and 300 of the others
        m, leverage = replace(m, instruments=tuple(replace(i, tiers=tiers) for i in m.instruments)), None
    capital = {"X": 1000.0, "Y": 1000.0}
    r = simulate(Withdraws(amount=amount), m, "2024-01-01", "2024-01-01 06:00", capital, leverage=leverage)
    assert r.refused.why.tolist() == ["not enough money"] * (amount > 600)
    assert r.cells.qty.iloc[-1, 0] == 80.0 and r.fills.why.tolist() == ["order"]
