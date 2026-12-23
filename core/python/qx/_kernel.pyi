"""The Rust side, src/lib.rs."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from typing_extensions import CapsuleType

from qx.market import Instrument
from qx.simulate import BarColumns, EventColumns, Known

type Columns = dict[str, np.ndarray]
# time, instrument, value
type Dated = tuple[np.ndarray, np.ndarray, np.ndarray]
# the profile of each instrument, and each profile's times and delays
type Way = tuple[list[int], list[tuple[np.ndarray, np.ndarray]]]
# at once, nanoseconds until one more
type Rate = tuple[int, int]

# what a command does, and what is added to it
MARKET: int
LIMIT: int
STOP: int
TARGET: int
CANCEL: int
CANCEL_ALL: int
CANCEL_TAG: int
TRANSFER: int
QUOTE_BID: int
QUOTE_ASK: int
AMEND: int
OUTSIDE: int
CANCEL_OPENING: int
REDUCE_ONLY: int
POST_ONLY: int
IMMEDIATE: int
# news of an order; a refusal is one too, by its number
RESTING: int
ENDED: int
REFUSALS: dict[int, str]
# order ids of fills that the venue made itself
SETTLED: int
LIQUIDATED: int

class Kernel:
    def __init__(
        self,
        *,
        instruments: Sequence[Instrument],
        capital: list[float],
        start: int,
        stop: int,
        bars: BarColumns | None = None,
        costs: tuple[Known, Known] | None = None,
        instant: bool = False,
        events: list[EventColumns] | None = None,
        queue: float | None = None,
        wakes: list[int] | None = None,
        accounts: list[int] | None = None,
        converter: list[int | None] | None = None,
        rows: list[tuple[np.ndarray, np.ndarray, list[bool]]] | None = None,
        cashflows: Dated | None = None,
        settlements: Dated | None = None,
        decisions: np.ndarray | None = None,
        signals: list[tuple[np.ndarray, np.ndarray]] | None = None,
        report_at: np.ndarray | None = None,
        latency: tuple[Way, Way] | None = None,
        leverage: list[float] | None = None,
        limits: list[tuple[Rate, tuple[Rate, int] | None] | None] | None = None,
        protection: list[tuple[float, int, int] | None] | None = None,
        transfers: tuple[int, float, float] = (0, 0.0, 0.0),
        notify_fills: bool = False,
        notify_orders: bool = False,
    ) -> None: ...
    @property
    def address(self) -> int: ...
    @property
    def book(self) -> Columns: ...
    @property
    def desk(self) -> Columns: ...
    @property
    def traded(self) -> list[float]: ...
    @property
    def resting(self) -> list[tuple[int, int, float, float, bool]]: ...
    @property
    def report(self) -> Columns: ...
    def fills(self, since: int = 0) -> Columns: ...
    def refused(self, since: int = 0) -> Columns: ...
    def next_bar(self) -> None: ...
    def feed(self, columns: EventColumns) -> None: ...
    def decide_at(self, time: int, late: list[bool]) -> None: ...
    def pay(self, cashflows: Dated) -> None: ...
    def settle(self, settlements: Dated) -> None: ...
    def run_until(self, stop: int) -> None: ...
    def kept(self) -> bytes: ...
    def resume(self, kept: bytes) -> None: ...

def addresses() -> tuple[int, int]: ...
def files_in(folder: str | Path, limit: int | None) -> None: ...
def give_back() -> None: ...
def big_arrays() -> tuple[int, int]: ...
def most_in_arrays() -> int: ...
def room_for_arrays() -> int: ...
def numpy_memory() -> CapsuleType: ...
def use_memory(handler: CapsuleType) -> CapsuleType: ...
