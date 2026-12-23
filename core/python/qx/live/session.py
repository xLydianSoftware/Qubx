"""One strategy, live. The same `signals` and `decide` as a simulation, on the recent window and the real book."""

import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qx.data.tail import last_known
from qx.live.begun import tell_lost
from qx.live.exchange import Trade
from qx.live.live import Does
from qx.live.outbox import Outbox
from qx.live.store import Saved, Store
from qx.live.venue import Account, Command, Venue
from qx.market import Market
from qx.membership import confine, rule
from qx.orders import TRANSFER, Book, Orders
from qx.run import at_one_time
from qx.shown import values_of
from qx.simulate import signals_at
from qx.strategy import AnyStrategy, arrays, callbacks, has, remembered

logger = logging.getLogger(__name__)

ORDERS_PER_DECISION = 4096
LATE = 60 * 10**9  # a venue lists a trade at most so long after it


def tell(store: Store, t: int, strategy: AnyStrategy, shown: Any, names: tuple[str, ...]) -> None:
    """Writes down what a decision shows, and what the strategy says about it."""
    store.record(t, "shown", **values_of(shown, names))
    if text := strategy.says(shown, names):
        store.record(t, "message", text=text)


def with_last(prices: np.ndarray, names: Sequence[str], before: Mapping[str, float]) -> np.ndarray:
    """`prices`, and where nobody has traded for so long that there is none, the last one `before`."""
    return np.where(np.isnan(prices), [before.get(name, np.nan) for name in names], prices)


def checked(strategy: AnyStrategy) -> None:
    """Raises when a strategy cannot run live."""
    strategy.check()
    name = type(strategy).__name__
    if strategy.late() not in ("skip", "hold"):
        raise ValueError(f"{name}.late() gives {strategy.late()!r}; it can be 'skip' or 'hold'")
    if has(strategy, "axes") and strategy.late() == "skip":
        raise ValueError(f"{name} remembers more than instruments: with late bars it can only 'hold'")


def without_orders(late: Iterable[tuple[str, str]], names: tuple[str, ...]) -> set[str]:
    """The instruments that a decision sends nothing for: all, if what is late is one value for all."""
    stale = {instrument for _, instrument in late}
    return stale if stale <= set(names) else set(names)


class Unexplained(RuntimeError):
    """The account holds something our own record does not explain. A person decides."""


@dataclass
class Session:
    """
    `window(t)` returns the Market up to `t`, with the history that the streams ask for. Start with `start()`, then
    call `decide(t)` when the gate is ready. It writes its orders down; `send()` lets them out, once that is safe on
    disk. So the venue has no order that the record lacks, and a start asks it about those that a kill left between.
    """

    strategy: AnyStrategy
    window: Callable[[int], Market]
    venue: Venue
    store: Store
    read_only: bool = False  # decides and writes its orders down, and sends none
    paused: bool = False  # makes no decisions
    _state: dict[str, Saved] = field(default_factory=dict)
    _next_id: int = 1
    _lost: set[str] = field(default_factory=set)  # saved state that the strategy has no more, and that this was told
    _shown: dict[str, float] | None = None  # the positions last written to the journal
    _held: dict[str, float] = field(default_factory=dict)  # those of the last decision and the fills since
    _equity: float = 0.0

    def __post_init__(self) -> None:
        self._outbox = Outbox(self.store, self.venue, self.read_only)

    @property
    def name(self) -> str:
        return self.strategy.saved_as()

    def start(self, about: Mapping[str, Any] | None = None) -> None:
        """
        Saved state plus the account as it is. No trading is replayed. The record may lack its end, if it is a copy and
        the machine was lost: then the venue's trades of our orders say how we came to what we hold. `about`: what else
        the journal says of this start.
        """
        checked(self.strategy)
        saved = self.store.load_state(self.name) or {}
        account = self.venue.account()
        held = {i: q for i, q in account.qty.items() if q}
        if self._strange(saved, held):
            self._catch_up(saved)
            if strange := self._strange(saved, held):
                raise Unexplained(f"{self.name}: recorded and actual positions differ: {strange}")
        self._state = {k: v for k, v in saved.items() if not k.startswith("_")}
        # the venue may know orders that our record has lost, so ids go on from its clock: ms, and one more per order
        self._next_id = max(saved.get("_next", 1), account.time // 1_000_000)
        self._held, self._equity = dict(account.qty), sum(account.equity.values())
        self.store.record(account.time, "start", positions=held, **(about or {}))
        logger.info("%s starts with %d positions", self.name, len(held))
        self._outbox.settle(account.time)

    def move(self, window: Callable[[int], Market], venue: Venue) -> None:
        """The same account and state, from now on with other instruments."""
        self.window, self.venue = window, venue
        self._outbox = Outbox(self.store, venue, self.read_only)

    def on_fill(self, trade: Trade) -> None:
        name = trade.instrument
        self._held[name] = self._held.get(name, 0.0) + trade.qty
        about = {"instrument": name, "qty": trade.qty, "price": trade.price, "order": trade.order, "trade": trade.id}
        about |= {"fee": trade.fee, "maker": trade.maker}
        self.store.record(trade.time, "fill", **about, held=self._held[name], equity=self._equity)

    def decide(self, t: int, late: frozenset[tuple[str, str]] = frozenset()) -> list[Command]:
        """
        Late instruments get no new orders this time; what they hold stays. A strategy whose `late()` is "hold"
        then sends nothing at all and keeps its state.
        """
        if self.paused or (late and self.strategy.late() == "hold"):
            # not a decision: a restart explains positions by the fills since the last one
            self.store.record(t, "hold", late=sorted(map(list, late)), paused=self.paused)
            return []
        market = self.window(t)
        names = market.names
        account = self.venue.account()
        x = at_one_time(signals_at(self.strategy, market, np.array([t])))
        book, orders = self._book(t, account, market), self._desk()
        self._held, self._equity = dict(account.qty), float(book.total())
        state, called = self._remembered(market)
        tell_lost(self.store, t, self._state.keys() - called.keys() - self._lost)
        self._lost |= self._state.keys() - called.keys()
        decide, *_, shows = callbacks(self.strategy)
        assert decide is not None
        decide(self.strategy.params, x, book, orders, *state)
        if confined := rule(self.strategy, market):
            confine(orders, book, x.members_, *confined, True)
        stale = without_orders(late, names)
        commands = [c for c in self._commands(orders, names) if c.instrument not in stale]
        self._remember(state, called, stale)
        if account.qty != self._shown:
            self.store.record(t, "book", equity=self._equity, positions=account.qty)
            self._shown = account.qty
        self.store.record(t, "decision", late=sorted(map(list, late)), orders=len(commands), equity=self._equity)
        self._outbox.write(t, commands, dict(zip(names, book.mark.tolist(), strict=True)), self._equity)
        if shows:
            tell(self.store, t, self.strategy, shows(self.strategy.params, x, book, *state), names)
        own = {"_qty": {i: q for i, q in account.qty.items() if q}, "_time": account.time, "_next": self._next_id}
        self.store.save_state(self.name, t, {**self._state, **own})
        return commands

    def act(self, t: int, does: Does, note: dict[str, Any] | None) -> Any:
        """What somebody else does between two decisions; `note` says who. None: it only looks."""
        market = self.window(t)
        names, account = market.names, self.venue.account()
        book, orders = self._book(t, account, market), self._desk()
        state, called = self._remembered(market)
        answer = does(book, orders, *state)
        if note is None:
            return answer
        commands = self._commands(orders, names)
        self._remember(state, called)
        self.store.record(t, "action", **note, orders=len(commands))
        self._outbox.write(t, commands, dict(zip(names, book.mark.tolist(), strict=True)), self._equity)
        # the positions stay those of the last decision, since which the fills count
        saved = self.store.load_state(self.name) or {}
        self.store.save_state(self.name, t, {**saved, **self._state, "_next": self._next_id})
        return answer

    def send(self) -> None:
        """What was written down since the last time goes out. The step that wrote it must be over."""
        self._outbox.send()

    def _remembered(self, market: Market) -> tuple[tuple, dict[str, tuple[Sequence[str], ...]]]:
        """The state as it was left, and the names along the axes of its arrays."""
        state, called = remembered(self.strategy, market)
        for column, axes in called.items():
            values = arrays(state)[column]
            if not axes or tuple(map(len, axes)) != values.shape:
                raise ValueError(
                    f"{self.name}.state(): {column!r} has the shape {values.shape}. To be saved it "
                    f"needs a name for each place along every axis: say them in axes()"
                )
            _recall(values, axes, self._state.get(column, {}))
        return state, called

    def _remember(self, state: tuple, called: dict[str, Any], stale: Collection[str] = ()) -> None:
        for column, axes in called.items():
            fresh = {name: v for name, v in _by_name(arrays(state)[column], axes).items() if name not in stale}
            self._state[column] = {**self._state.get(column, {}), **fresh}

    def _explained(self, saved: dict[str, Any]) -> defaultdict[str, float]:
        """
        The positions by our record: those of the last decision and the fills written down since. The times of fills say
        nothing about what that decision knew.
        """
        known = defaultdict(float, saved.get("_qty", {}))
        for record in self.store.after(self.store.newest("decision"), most=-1):
            if record.kind == "fill":
                known[record.body["instrument"]] += record.body["qty"]
        return known

    def _strange(self, saved: dict[str, Any], held: dict[str, float]) -> dict[str, tuple[float, float]]:
        """(what the record says, what is there), where they differ."""
        known = self._explained(saved)
        both = {name: (known[name], held.get(name, 0.0)) for name in [*known, *held]}
        return {name: (was, now) for name, (was, now) in both.items() if not np.isclose(was, now)}

    def _catch_up(self, saved: dict[str, Any]) -> None:
        """Writes down the trades of our orders that the record lacks."""
        self._held = self._explained(saved)
        told = {fill["trade"] for fill in self.store.journal("fill")}
        found = self.venue.trades(saved.get("_time", 0) - LATE)
        for trade in sorted(found, key=lambda trade: trade.time):
            if trade.order and trade.id not in told:
                self.on_fill(trade)

    def _book(self, t: int, account: Account, market: Market) -> Book:
        names = market.names
        column = lambda values, default=0.0: np.array([values.get(n, default) for n in names])
        equity = np.array(list(account.equity.values()))
        zeros, unknown = np.zeros(len(names)), np.full(len(names), np.nan)
        return Book(
            qty=column(account.qty),
            avg_price=column(account.avg_price),
            mark=with_last(last_known(market.bars.close.values), names, account.mark),
            bid=unknown,
            ask=unknown.copy(),
            bid_size=zeros.copy(),
            ask_size=zeros.copy(),
            opened=column(account.opened, 0).astype(np.int64),
            resting=column(account.orders, 0).astype(np.int64),
            funding=column(account.funding),
            fees=column(account.fees),
            equity=equity,
            deposits=np.array([account.deposits[name] for name in account.equity]),
            arriving=np.zeros_like(equity),
            orders_left=np.full(len(equity), np.inf),
            quotes_left=np.full(len(equity), np.inf),
            worth=np.array([equity.sum()]),
            clock=np.array([t]),
            engine=np.zeros(1, np.int64),
        )

    def _desk(self) -> Orders:
        integers, numbers = (lambda: np.zeros(ORDERS_PER_DECISION, np.int64)), (lambda: np.zeros(ORDERS_PER_DECISION))
        count, next_id = np.zeros(1, np.int64), np.array([self._next_id])
        return Orders(count, next_id, integers(), integers(), numbers(), numbers(), integers())

    def _commands(self, orders: Orders, names: tuple[str, ...]) -> list[Command]:
        if (orders.code[: orders.count[0]] == TRANSFER).any():
            raise NotImplementedError(f"{self.name} moves money between accounts, which no live venue takes yet")
        first, self._next_id = self._next_id, int(orders.next_id[0])
        return [
            Command(
                id=first + c,
                code=int(orders.code[c]),
                instrument=names[orders.instrument[c]],
                qty=float(orders.qty[c]),
                price=float(orders.price[c]),
                tag=int(orders.tag[c]),
            )
            for c in range(orders.count[0])
        ]


def _by_name(values: np.ndarray, axes: tuple[Sequence[str], ...]) -> Saved:
    names, *inner = axes
    if len(set(names)) < len(names):
        raise ValueError("two rows of the state have the same name")
    return {n: _by_name(v, tuple(inner)) if inner else float(v) for n, v in zip(names, values, strict=True)}


def _recall(values: np.ndarray, axes: tuple[Sequence[str], ...], saved: Saved) -> None:
    """Writes what was saved into `values`; a name that is new keeps its initial value."""
    names, *inner = axes
    for i, name in enumerate(names):
        kept = saved.get(name)
        if isinstance(kept, dict):
            _recall(values[i], tuple(inner), kept)
        elif kept is not None:
            values[i] = kept
