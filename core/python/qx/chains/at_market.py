"""The strategy of a chain with `entry_by(market(...))`."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from qx.chains.chain import Chain
from qx.chains.closing import Ends, ended, ends, seconds
from qx.chains.expression import wrap
from qx.chains.reading import Reading
from qx.chains.steps import hedge, market
from qx.chains.values import spread
from qx.market import Market
from qx.orders import Book, Fill, Orders
from qx.panel import Panel
from qx.schedule import moment
from qx.strategy import Bools, Floats, zeros


class Why(IntEnum):
    ENTRY = 1
    EXIT = 2
    HEDGE = 3


class Least(NamedTuple):
    """What an exchange takes, by instrument."""

    lot: np.ndarray
    notional: np.ndarray


class Wishes(NamedTuple):
    """
    `weight`: what a position is to be worth, as a share of the equity; unknown at a decision that is no entry.
    `hedges`: the one held against the others. `ratio`: how much of it; unknown when it is not traded.
    """

    weight: Floats
    member: Bools
    session: Floats
    long: Ends
    short: Ends
    hedges: Bools
    ratio: Floats
    least: Least


class Held(NamedTuple):
    """
    `since`: the decision that a position's age is counted from, in seconds. `price`: of the fill that opened it.
    `anew`: an entry took the place of an exit, so its fill gives the price. `hedged`: how much is held against it.
    """

    since: Floats
    price: Floats
    anew: Bools
    hedged: Floats


class Rules(NamedTuple):
    """`ratio`: of a hedge that is fixed at each entry, or NaN. `of_equity`: of what another one is a multiple."""

    age: float
    bar: int
    hold: bool
    # a signal for an instrument that has left closes its position
    change: bool
    ratio: float
    of_equity: bool


@dataclass(frozen=True)
class MarketChain(Chain[Wishes, Held]):
    rules: Rules = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.exits.takes() or self.exits.parts():
            raise ValueError("take(...) and after(..., part=) go with entry_by(ladder(...)), not with market(...)")
        if self.entries.max_entries:
            raise ValueError("max_entries goes with entry_by(ladder(...)), not with market(...)")
        against, grid = self.step(hedge), self.home.grid
        rules = Rules(
            age=(self.exits.age or np.inf) / 1e9,
            bar=0 if grid.calendar else grid.length,
            hold=self.tactic.target.size.hold_qty,
            change=self.leaves() == "change",
            ratio=np.nan if against is None or against.fixed is None else against.fixed,
            of_equity=against is not None and against.per == "equity",
        )
        object.__setattr__(self, "rules", rules)

    @property
    def tactic(self) -> market:
        assert isinstance(self.entries.tactic, market)
        return self.entries.tactic

    def tags(self) -> type[IntEnum]:
        return Why

    def state(self, d: Market) -> Held:
        return zeros(Held, d)

    def members(self, d: Market) -> Panel:
        who = super().members(d)
        # a hedge is held also when the universe is without it
        return who | self._hedges(who) if self.step(hedge) else who

    def signals(self, d: Market) -> Wishes:
        r = Reading(d)
        over = r.table(self.home.stream).close
        member = r.holds(self.trades)
        grid = self.home.grid
        times = self.moments().times(moment(over.end[0] - 1), grid.after(over.end[-1]))
        session = over.like(np.broadcast_to(grid.clock(over.end)[:, None], over.shape))
        hedges = self._hedges(over)
        return Wishes(
            self._weights(r, member, over, times),
            member,
            session,
            ends(r, self.exits, 1, over),
            ends(r, self.exits, -1, over),
            hedges,
            self._ratio(r, over, times),
            Least(np.array([i.lot for i in d.instruments]), np.array([i.min_notional for i in d.instruments])),
        )

    def _weights(self, r: Reading, member: Panel, over: Panel, times: np.ndarray) -> Panel:
        # with rows for decisions after the last bar, which would else read an entry before it again
        side = spread(r(self.tactic.target.side), over).at(times)
        weights = self.tactic.target.size.weights(side, member.at(times))
        return _only_at(weights, self.moments().entries.times(moment(times[0] - 1), moment(times[-1])))

    def _hedges(self, over: Panel) -> Panel:
        against = self.step(hedge)
        name = against.rows.picked[0] if against else ""
        return over.like(np.broadcast_to(np.array([one == name for one in over.instruments]), over.shape))

    def _ratio(self, r: Reading, over: Panel, times: np.ndarray) -> Panel:
        if not (against := self.step(hedge)):
            return over.like(np.broadcast_to(np.nan, over.shape))
        ratio = spread(r(wrap(against.ratio)), over).at(times)
        traded = self.moments().more
        return _only_at(ratio, traded.times(moment(times[0] - 1), moment(times[-1]))) if traded else ratio

    def decide(self, x: Wishes, book: Book, orders: Orders, state: Held) -> None:
        rules, row = self.rules, -1
        for i in range(len(book.qty)):
            if x.hedges[i]:
                row = i
        worth = held = 0.0
        for i in range(len(book.qty)):
            if i == row:
                continue
            qty, weight, side = book.qty[i], x.weight[i], x.long if book.qty[i] > 0 else x.short
            now, wanted = seconds(x.session[i], book.now(), rules.bar), qty
            closes = qty != 0 and (
                now - state.since[i] >= rules.age or ended(side, i, state.price[i], book.avg_price[i])
            )
            if np.isnan(weight) or (not x.member[i] and not rules.change):
                if closes:
                    wanted = 0.0
                    orders.target(i, 0.0, 2)
            elif weight == 0 or not x.member[i]:
                if qty != 0:
                    wanted = 0.0
                    orders.target(i, 0.0, 2)
            elif closes or not (rules.hold and qty * weight > 0):
                # an entry in place of an exit begins anew
                if closes or qty * weight <= 0:
                    state.since[i], state.price[i], state.anew[i] = now, book.mark[i], True
                wanted = weight * book.total() / book.mark[i]
                orders.target(i, wanted, 1)
                if row >= 0:
                    state.hedged[i] = -rules.ratio * wanted * book.mark[i] / book.mark[row]
            if wanted == 0 and (qty != 0 or book.resting[i] == 0):
                state.hedged[i] = 0.0
            if wanted != 0 and not np.isnan(book.mark[i]):
                worth += wanted * book.mark[i]
            held += state.hedged[i]
        if row >= 0 and not np.isnan(x.ratio[row]) and book.mark[row] > 0:
            of = book.total() if rules.of_equity else worth
            against = held if not np.isnan(rules.ratio) else -x.ratio[row] * of / book.mark[row]
            change = abs(against - book.qty[row])
            if change >= x.least.lot[row] and change * book.mark[row] >= x.least.notional[row]:
                orders.target(row, against, 3)

    def on_fill(self, fill: Fill, x: Wishes, book: Book, orders: Orders, state: Held) -> None:
        i = fill.instrument
        # it was flat, or on the other side
        if state.anew[i] or (book.qty[i] - fill.qty) * book.qty[i] <= 0:
            state.price[i], state.anew[i] = fill.price, False


def _only_at(x: Panel, times: np.ndarray) -> Panel:
    return x.like(np.where(np.isin(x.end, times)[:, None], x.values, np.nan))
