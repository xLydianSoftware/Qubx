"""The strategy of a chain with `entry_by(ladder(...))`: buys below the price, and more below that."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from qx.chains import lengths
from qx.chains.chain import Chain
from qx.chains.closing import Ends, ended, ends, seconds
from qx.chains.expression import wrap
from qx.chains.position import Line, line
from qx.chains.reading import Reading
from qx.chains.steps import hedge, ladder
from qx.chains.values import spread
from qx.market import Market
from qx.orders import Book, Fill, Orders
from qx.panel import Panel
from qx.schedule import moment
from qx.strategy import Bools, Floats, Ints

FIRST, EXIT, TAKE, ADD = 1, 2, 3, 4


class Fixed(NamedTuple):
    """
    What is the same all run. By add: how far below the first price, how many times the first order. By part that is
    sold: at what age, how much. By number of adds filled: the take, in units of its line. By instrument: its rules.
    """

    far: np.ndarray
    size: np.ndarray
    age: np.ndarray
    part: np.ndarray
    takes: np.ndarray
    tick: np.ndarray
    lot: np.ndarray
    least: np.ndarray


class Rungs(NamedTuple):
    """
    `size`: what the first order is worth, as a share of the capital or the equity. The take is `times` a price of the
    position `plus` a price.
    """

    enters: Bools
    member: Bools
    size: Floats
    below: Floats
    rank: Floats
    session: Floats
    ends: Ends
    times: Floats
    plus: Floats
    fixed: Fixed


class Ladders(NamedTuple):
    """
    `on`: a ladder is open. `since`: the start of the bar that opened it, in seconds. `price`: of its first fill.
    `unit`: what its first order was worth. `bid`: what a first order that rests is worth. `asked`: the price of the
    take that rests. `parts`: how many parts were sold. `adds`: whether it may add. `left`: what each add is still to
    buy. `capital`: at the start.
    """

    on: Bools
    since: Floats
    price: Floats
    unit: Floats
    bid: Floats
    asked: Floats
    parts: Ints
    adds: Bools
    left: np.ndarray
    capital: np.ndarray


class Rules(NamedTuple):
    age: float
    bar: int
    most: int
    compound: bool
    raises: bool
    # the take is measured from the first price, not from the average
    from_open: bool


@dataclass(frozen=True)
class LadderChain(Chain[Rungs, Ladders]):
    rules: Rules = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.step(hedge):
            raise ValueError("hedge(...) goes with entry_by(market(...)), not with a ladder")
        grid, lines = self.home.grid, self._takes()
        if len({one.price for one in lines}) > 1:
            raise ValueError("the prices of a take are all of position.avg_price, or all of position.open_price")
        rules = Rules(
            age=(self.exits.age or np.inf) / 1e9,
            bar=0 if grid.calendar else grid.length,
            most=self.entries.max_entries or np.iinfo(np.int64).max,
            compound=self.tactic.compound,
            raises=self.tactic.raise_to_min,
            from_open=bool(lines) and lines[0].price.name == "open_price",
        )
        object.__setattr__(self, "rules", rules)

    @property
    def tactic(self) -> ladder:
        assert isinstance(self.entries.tactic, ladder)
        return self.entries.tactic

    def tags(self) -> type[IntEnum]:
        adds = {f"ADD{k + 1}": ADD + k for k in range(len(self.tactic.adds))}
        return IntEnum("Why", {"FIRST": FIRST, "EXIT": EXIT, "TAKE": TAKE} | adds)

    def _takes(self) -> list[Line]:
        if len(takes := self.exits.takes()) > 1:
            raise ValueError("a ladder has one take(...); take([...]) gives a price for each number of adds")
        return [line(price) for one in takes for price in one.prices]

    def state(self, d: Market) -> Ladders:
        n = len(d.names)
        some = {name: np.zeros(n) for name in ("since", "price", "unit", "bid", "asked")}
        left = np.zeros((n, len(self.tactic.adds)))
        flags = {name: np.zeros(n, bool) for name in ("on", "adds")}
        return Ladders(**some, **flags, parts=np.zeros(n, np.int64), left=left, capital=np.zeros(1))

    def axes(self, d: Market) -> dict[str, tuple[Sequence[str], ...]]:
        adds = tuple(str(k + 1) for k in range(len(self.tactic.adds)))
        return {"left": (d.names, adds), "capital": (("all",),)}

    def signals(self, d: Market) -> Rungs:
        r = Reading(d)
        over = r.table(self.home.stream).close
        grid, tactic = self.home.grid, self.tactic
        unknown = over.like(np.broadcast_to(np.nan, over.shape))
        rank = self.entries.rank_by
        lines = self._takes()
        many = len(lines) > 1
        if many and any(one.times.sets() or one.plus.sets() for one in lines):
            raise ValueError("take([...]) has multiples of a price of the position, such as 1.01 * position.avg_price")
        takes = [float(r(one.times)) for one in lines] if many else [1.0]  # ty: ignore[invalid-argument-type]
        times = unknown if not lines else spread(r(wrap(1.0) if many else lines[0].times), over)
        plus = unknown if not lines else spread(r(wrap(0.0) if many else lines[0].plus), over)
        adds = np.array(tactic.adds, float).reshape(-1, 2)
        parts = np.array([(lengths.ns(one.age) / 1e9, one.part) for one in self.exits.parts()], float).reshape(-1, 2)
        return Rungs(
            enters=self._enters(r, over),
            member=r.holds(self.trades),
            size=spread(r(tactic.size), over),
            below=spread(r(tactic.first_below), over),
            rank=unknown if rank is None else spread(r(rank), over),
            session=over.like(np.broadcast_to(grid.clock(over.end)[:, None], over.shape)),
            ends=ends(r, self.exits, 1, over),
            times=times,
            plus=plus,
            fixed=Fixed(
                *adds.T,
                *parts.T,
                np.array(takes),
                *(np.array([getattr(i, name) for i in d.instruments]) for name in ("tick", "lot", "min_notional")),
            ),
        )

    def _enters(self, r: Reading, over: Panel) -> Panel:
        moments = self.moments()
        times = moments.times(moment(over.end[0] - 1), self.home.grid.after(over.end[-1]))
        entries = moments.entries.times(moment(over.end[0] - 1), self.home.grid.after(over.end[-1]))
        holds = r.holds(self.tactic.entry).at(times)
        return holds.like(holds.values & np.isin(times, entries)[:, None])

    def decide(self, x: Rungs, book: Book, orders: Orders, state: Ladders) -> None:
        rules, n = self.rules, len(book.qty)
        if state.capital[0] == 0:
            state.capital[0] = book.total()
        opened = 0
        for i in range(n):
            # one whose sale did not come about is a ladder again
            if not state.on[i] and book.qty[i] > 0 and book.resting[i] == 0:
                state.on[i] = True
            if not state.on[i]:
                continue
            age = seconds(x.session[i], book.now(), rules.bar) - state.since[i]
            if age >= rules.age or ended(x.ends, i, state.price[i], book.avg_price[i]):
                orders.cancel_all(i)
                orders.target(i, 0.0, 2)
                state.on[i], state.asked[i] = False, 0.0
                continue
            opened += 1
            held = self.part_sold(x, book, orders, state, i, age)
            self.ask(x, book, orders, state, i, held)
        scale = book.total() if rules.compound else state.capital[0]
        can = x.enters & x.member & ~state.on
        free = rules.most - opened
        for i in np.argsort(-x.rank, kind="mergesort"):
            if state.bid[i] != 0 and not state.on[i]:
                orders.cancel_tag(i, 1)
                state.bid[i] = 0.0
            worth, price = x.size[i] * scale, book.mark[i] * (1 - x.below[i])
            if can[i] and free > 0 and worth > 0 and price > 0:
                free -= 1
                orders.limit(i, self.bought(x, i, worth / price, price), price, 1)
                state.bid[i] = worth

    def part_sold(self, x: Rungs, book: Book, orders: Orders, state: Ladders, i: int, age: float) -> float:
        """Sells the parts whose age has come, and what the adds are still to buy shrinks as much."""
        held, before = book.qty[i], state.parts[i]
        while state.parts[i] < len(x.fixed.age) and age >= x.fixed.age[state.parts[i]]:
            held *= 1 - x.fixed.part[state.parts[i]]
            state.parts[i] += 1
        if state.parts[i] == before:
            return held
        state.left[i] *= held / book.qty[i]
        orders.cancel_all(i)
        state.asked[i] = 0.0
        orders.target(i, held, 2)
        self.add(x, orders, state, i)
        return held

    def add(self, x: Rungs, orders: Orders, state: Ladders, i: int) -> None:
        for k in range(len(x.fixed.far)):
            if state.adds[i] and state.left[i, k] >= x.fixed.lot[i]:
                price = state.price[i] * (1 + x.fixed.far[k])
                state.left[i, k] = self.bought(x, i, state.left[i, k], price)
                orders.limit(i, state.left[i, k], price, 4 + k)

    def ask(self, x: Rungs, book: Book, orders: Orders, state: Ladders, i: int, held: float) -> None:
        """The take, for all that is held."""
        filled = 0
        while filled < len(x.fixed.far) and state.left[i, filled] < x.fixed.lot[i]:
            filled += 1
        of = state.price[i] if self.rules.from_open else book.avg_price[i]
        price = x.times[i] * x.fixed.takes[min(filled, len(x.fixed.takes) - 1)] * of + x.plus[i]
        if price == state.asked[i]:
            return
        if state.asked[i] != 0:
            orders.cancel_tag(i, 3)
            state.asked[i] = 0.0
        if price > 0:
            orders.limit(i, -held, price, 3, True)
            state.asked[i] = price

    def bought(self, x: Rungs, i: int, qty: float, price: float) -> float:
        """The quantity, or with `raise_to_min` the least that the exchange takes, if that is more."""
        lot, tick = x.fixed.lot[i], x.fixed.tick[i]
        # where the order will rest, and as many lots as there are but for rounding
        rests = np.floor(price / tick + 1e-9) * tick
        if not self.rules.raises or np.floor(qty / lot + 1e-9) * lot * rests >= x.fixed.least[i]:
            return qty
        return np.ceil(x.fixed.least[i] / rests / lot - 1e-9) * lot

    def on_fill(self, fill: Fill, x: Rungs, book: Book, orders: Orders, state: Ladders) -> None:
        i = fill.instrument
        if fill.qty < 0:
            if state.on[i] and book.qty[i] < x.fixed.lot[i] / 2:
                orders.cancel_all(i)
                state.on[i], state.asked[i] = False, 0.0
            return
        if fill.tag >= 4:
            state.left[i, fill.tag - 4] -= fill.qty
        elif not state.on[i]:
            self.begin(fill, x, book, orders, state)
        if state.asked[i] != 0:
            orders.cancel_tag(i, 3)
            state.asked[i] = 0.0

    def begin(self, fill: Fill, x: Rungs, book: Book, orders: Orders, state: Ladders) -> None:
        i, bar = fill.instrument, self.rules.bar
        state.since[i] = x.session[i] if bar == 0 else book.now() // bar * bar / 1e9
        state.on[i], state.price[i], state.parts[i], state.asked[i] = True, fill.price, 0, 0.0
        state.unit[i], state.bid[i] = state.bid[i], 0.0
        state.left[i] = state.unit[i] * x.fixed.size / (fill.price * (1 + x.fixed.far))
        opened = state.on.sum()
        state.adds[i] = opened <= self.rules.most
        if opened >= self.rules.most:
            for other in range(len(state.bid)):
                if state.bid[other] != 0 and not state.on[other]:
                    orders.cancel_tag(other, 1)
                    state.bid[other] = 0.0
        self.add(x, orders, state, i)
