"""The strategy of a chain with `entry_by(market(...))`."""

from dataclasses import dataclass, field
from enum import IntEnum
from functools import reduce
from typing import NamedTuple

import numpy as np

from qx.chains import lengths
from qx.chains.chain import Chain
from qx.chains.expression import Expr
from qx.chains.reading import Reading
from qx.chains.steps import entry_by, market
from qx.chains.values import spread
from qx.market import Market
from qx.orders import Book, Orders
from qx.panel import Panel
from qx.schedule import moment
from qx.strategy import Bools, Floats, Ints, zeros


class Why(IntEnum):
    ENTRY = 1
    EXIT = 2


class Wishes(NamedTuple):
    """`weight`: what a position is to be worth, as a share of the equity; unknown at a decision that is no entry."""

    weight: Floats
    member: Bools
    close_long: Bools
    close_short: Bools


class Ages(NamedTuple):
    """`since`: the decision that a position's age is counted from."""

    since: Ints


class Rules(NamedTuple):
    age: int
    hold: bool
    # a signal for an instrument that has left closes its position
    change: bool


@dataclass(frozen=True)
class MarketChain(Chain[Wishes, Ages]):
    rules: Rules = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        age = self.exits.age or np.iinfo(np.int64).max
        object.__setattr__(self, "rules", Rules(age, self.tactic.target.size.hold_qty, self.leaves() == "change"))

    @property
    def tactic(self) -> market:
        step = self.step(entry_by)
        assert step is not None
        return step.tactic

    def tags(self) -> type[IntEnum]:
        return Why

    def state(self, d: Market) -> Ages:
        return zeros(Ages, d)

    def signals(self, d: Market) -> Wishes:
        r = Reading(d)
        over = r.table(self.home.stream).close
        member = r.holds(self.trades)
        return Wishes(self._weights(r, member, over), member, *(self._closes(r, side, over) for side in (1, -1)))

    def _weights(self, r: Reading, member: Panel, over: Panel) -> Panel:
        # with rows for decisions after the last bar, which would else read an entry before it again
        when, last = self.moments(), over.end[-1] + 3 * lengths.ns(self.home.bars)
        times = when.times(moment(over.end[0] - 1), moment(last))
        side = spread(r(self.tactic.target.side), over).at(times)
        weights = self.tactic.target.size.weights(side, member.at(times))
        enters = np.isin(times, when.entries.times(moment(over.end[0] - 1), moment(last)))
        return weights.like(np.where(enters[:, None], weights.values, np.nan))

    def _closes(self, r: Reading, side: int, over: Panel) -> Panel:
        some: list[Expr] = self.exits.conditions(side)
        never = over.like(np.zeros(over.shape, bool))
        return reduce(lambda a, b: a | b, (spread(r(x), over) for x in some), never) if some else never

    def decide(self, x: Wishes, book: Book, orders: Orders, state: Ages) -> None:
        for i in range(len(book.qty)):
            qty, weight = book.qty[i], x.weight[i]
            closes = (qty > 0 and x.close_long[i]) or (qty < 0 and x.close_short[i])
            if qty != 0 and book.now() - state.since[i] >= self.rules.age:
                closes = True
            if np.isnan(weight) or (not x.member[i] and not self.rules.change):
                if closes:
                    orders.target(i, 0.0, 2)
            elif weight == 0 or not x.member[i]:
                if qty != 0:
                    orders.target(i, 0.0, 2)
            elif closes or not (self.rules.hold and qty * weight > 0):
                # an entry in place of an exit begins anew
                if closes or qty * weight <= 0:
                    state.since[i] = book.now()
                orders.target(i, weight * book.total() / book.mark[i], 1)
