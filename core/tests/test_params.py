import re
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pytest
from given import given
from numba import njit
from qx import Book, Bools, Floats, Ints, Market, Orders, StatefulStrategy, Strategy, simulate, zeros
from qx.schedule import Every
from qx.sweep import variants
from test_engine import market


class Limits(NamedTuple):
    budget: float = 1.0
    largest: float = 0.1


@dataclass(frozen=True)
class Sized(Strategy):
    limits: Limits = Limits(largest=0.2)
    steps: tuple[float, ...] = (1.0, 2.0)
    fast: int = 5
    names: tuple[str, ...] = ("a",)


def test_decide_reads_numbers_arrays_and_named_groups():
    p: Any = Sized().params
    assert p._fields == ("limits", "steps", "fast")
    assert p.limits.largest == 0.2 and p.fast == 5
    np.testing.assert_array_equal(p.steps, [1.0, 2.0])


@pytest.mark.parametrize("number", [np.int64(3), np.float32(3), np.float64(3), np.bool_(True)])
def test_numbers_of_numpy_are_parameters(number):
    p: Any = Sized(fast=number, steps=(number, number)).params
    assert p.fast == number and type(p.fast) in (int, float, bool)
    np.testing.assert_array_equal(p.steps, [number] * 2)
    assert [repr(vars(s)["fast"]) for s in variants(Sized(), {"fast": list(np.arange(1, 3))})] == ["1", "2"]


def test_a_strategy_with_parameters_must_be_a_dataclass():
    class Forgot(Strategy):
        speed: float = 1.0

    class Inherits(Forgot):
        pass

    for kind in (Forgot, Inherits):
        with pytest.raises(TypeError, match=r"Forgot has parameters: decorate it with @dataclass\(frozen=True\)"):
            simulate(kind(), Market((), None, {}), "2024-01-01", "2024-01-02")


class Seen(NamedTuple):
    close: Floats


class State(NamedTuple):
    bought: Floats


def test_a_strategy_remembers_what_its_state_holds():
    class Once(StatefulStrategy[Seen, State]):
        def schedule(self):
            return Every("1min")

        def state(self, d: Market) -> State:
            return State(bought=np.zeros(len(d.names)))

        def signals(self, d: Market) -> Seen:
            return Seen(close=d.px.close)

        def decide(self, x: Seen, book: Book, orders: Orders, state: State) -> None:
            if not state.bought[0]:
                orders.market(0, 1000.0 / x.close[0])
                state.bought[0] = 1

    assert len(simulate(Once(), market(3000, 1), "2024-01-01", "2024-01-01 00:05").fills) == 1


class Memory(NamedTuple):
    price: Floats
    count: Ints
    done: Bools


@dataclass(frozen=True)
class Ladder(StatefulStrategy[Seen, Memory]):
    steps: int = 3

    def schedule(self):
        return Every("1min")

    def state(self, d: Market) -> Memory:
        return zeros(Memory, d)

    def signals(self, d: Market) -> Seen:
        return Seen(close=d.px.close)

    def decide(self, x: Seen, book: Book, orders: Orders, state: Memory) -> None:
        for i in range(len(book.qty)):
            if not state.done[i]:
                self._climb(orders, i, state, first=1)

    def _climb(self, orders: Orders, i: int, state: Memory, first: int = 0) -> None:
        orders.market(i, self.size(i) + first)
        state.count[i] += 1
        state.done[i] = state.count[i] == self.steps

    def size(self, i: int) -> float:
        return 1000.0 * (i + 1)


@pytest.mark.parametrize("compile", [True, False])
def test_a_callback_calls_other_methods_of_its_strategy(compile):
    span = market(3000, 2), "2024-01-01", "2024-01-01 00:10"
    fills = simulate(Ladder(), *span, compile=compile).fills
    assert fills.qty.tolist() == [1001.0, 2001.0] * 3
    assert len(simulate(Ladder(steps=5), *span, compile=compile).fills) == 10

    class Larger(Ladder):
        def size(self, i: int) -> float:
            return 500.0

    assert simulate(Larger(), *span, compile=compile).fills.qty.tolist() == [501.0] * 6


def test_zeros_goes_by_the_types_of_the_state():
    state = zeros(Memory, market(3, 4))
    assert [(a.shape, a.dtype) for a in state] == [((4,), float), ((4,), int), ((4,), bool)]

    class Untyped(NamedTuple):
        close: np.ndarray

    with pytest.raises(TypeError, match="Untyped.close is .*: say Floats, Ints or Bools"):
        zeros(Untyped, market(3, 4))


def test_a_schedule_and_a_decision_need_each_other():
    class Never(Strategy):
        def decide(self, x, book, orders):
            pass

    class Idle(Strategy):
        def schedule(self):
            return Every("1min")

    for strategy in (Never(), Idle()):
        with pytest.raises(TypeError, match="both or neither"):
            simulate(strategy, market(3000, 1), "2024-01-01", "2024-01-03")


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ({"decide": lambda self, x, book, orders, state: None}, "one with a state is a StatefulStrategy"),
        ({"data": {}}, "data is a method: write def data"),
        ({"state": {}}, "has state, so it is a StatefulStrategy"),
        ({"late": "hold"}, "late is a method: write def late"),
        ({"decide": lambda k, x, book, orders, state, p: None}, "write def decide"),
    ],
)
def test_a_method_written_otherwise_is_an_error_that_says_how(body, why):
    with pytest.raises(TypeError, match=re.escape(why)):
        type("Old", (Strategy,), body)


def test_every_can_be_a_parameter():
    @dataclass(frozen=True)
    class Paced(Strategy):
        every: str = "1h"

        def schedule(self):
            return Every(self.every)

    assert Paced("2h").schedule() == Every("2h")


@dataclass(frozen=True)
class Reads(Sized):
    def schedule(self):
        return Every("1min")

    def reaches(self, x):
        return x.sied[0]


def plain(x):
    return x + 1


@njit
def helped(x):
    return x.sied[0]


@pytest.mark.parametrize(
    ("decide", "why"),
    [
        (lambda self, x, book, orders: self.names[0], "Mine.names is ('a',): compiled code can read numbers"),
        (
            lambda self, x, book, orders: self.schedule(),
            "Mine.schedule is called by the engine",
        ),
        (lambda self, x, book, orders: self.fats, "Mine has no parameter 'fats'"),
        (lambda self, x, book, orders: x.sied[0], "x has no 'sied'; did you mean 'side'?"),
        (lambda self, x, book, orders: helped(x), "return x.sied[0]"),
        (lambda self, x, book, orders: self.reaches(x), "return x.sied[0]"),
        (lambda self, x, book, orders: self.reaches(x, 1.0), "reaches does not work with (self, Signals, number)"),
        (lambda self, x, book, orders: orders.tarhet(0, 1.0), "orders has no 'tarhet'; did you mean 'target'?"),
        (lambda self, x, book, orders: book.total[0], "total is a method: write total()"),
        (lambda self, x, book, orders: x.side | x.up, "| does not work with (array of numbers, array of booleans)"),
        (lambda self, x, book, orders: plain(1.0), "Mine calls plain(), which is not compiled: put @njit on it"),
        (lambda self, x, book, orders: nowhere, "name 'nowhere' is not defined"),  # noqa: F821  # ty: ignore[unresolved-reference]
    ],
)
def test_a_mistake_in_a_callback_is_said_in_plain_words(decide, why):
    signals = lambda self, d: given(side=d.px.close, up=d.px.close > 1)
    strategy = type("Mine", (Reads,), {"decide": decide, "signals": signals})()
    with pytest.raises(TypeError, match=re.escape(why)):
        simulate(strategy, market(3000, 1), "2024-01-01", "2024-01-03")


class Ranked(NamedTuple):
    place: Ints


class Grouped(NamedTuple):
    pairs: Ranked


@pytest.mark.parametrize("group", [False, True])
def test_a_panel_is_no_whole_number(group):
    class Picks(Strategy):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            seen = Ranked(self.of(d))
            return Grouped(seen) if group else seen

        def of(self, d):
            return d.px.close

        def decide(self, x, book, orders):
            if (x.pairs if group else x).place[1] == 7:
                orders.market(1, 1.0)

    class Fixed(Picks):
        def of(self, d):
            return np.array([5, 7, 9])

    span = "2024-01-01", "2024-01-01 00:05"
    name = "pairs.place" if group else "place"
    with pytest.raises(TypeError, match=rf"signal '{name}' is declared Ints and is a Panel.*int\(x.{name}\[i\]\)"):
        simulate(Picks(), market(3000, 3), *span)
    assert len(simulate(Fixed(), market(3000, 3), *span, compile=False).fills) == 4  # the last has no bar left


def test_an_array_of_as_many_times_as_instruments_has_to_say_which_it_is():
    class Hourly(Strategy):
        def schedule(self):
            return Every("1min")

        def signals(self, d):
            return Seen(close=np.array([1.0, 2.0, 3.0]))

        def decide(self, x, book, orders):
            pass

    three = market(3000, 3)
    with pytest.raises(ValueError, match="'close' is an array with a row for each of 3 times.*put it in a NamedTuple"):
        simulate(Hourly(), three, "2024-01-01", "2024-01-01 00:03")
    simulate(Hourly(), three, "2024-01-01", "2024-01-01 00:01")  # at one time it is one per instrument
