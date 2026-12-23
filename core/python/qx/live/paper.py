"""Accounts that exist only here. Their orders meet the bars of a tail as they would in a simulation."""

from collections import defaultdict
from dataclasses import replace
from typing import Any

import numpy as np

from qx.data import Tail
from qx.live.contract import Contract
from qx.live.exchange import Trade
from qx.live.live import Open
from qx.live.session import with_last
from qx.live.standing import Position, Standing, position, standing
from qx.live.venue import Account, Command
from qx.orders import REDUCE_ONLY, TRANSFER

# of all that a paper run keeps, on bars and on events; `src/engine/kept.rs` is part of it. A change takes a new number
LAYOUT = 7
# a payment becomes known within this time
LATEST = 86_400 * 10**9


class Paper:
    """
    A `Venue` for linear contracts that trade all day. It charges fees and the funding the tail was told of, and does
    not liquidate. An instrument whose bars are late trades later, at the time and price it would have. What an
    exchange has taken off is paid out at its last price.
    `capital`: of one account, or by account, for a tail whose instruments name theirs.
    With what `kept` returned it goes on from there; the tail must have the bars and payments since.
    """

    def __init__(self, tail: Tail, capital: float | dict[str, float], kept: dict[str, Any] | None = None):
        self.tail, self.capital, self.funding = tail, capital, dict.fromkeys(tail.names, 0.0)
        self.deposits = capital if isinstance(capital, dict) else {"main": capital}
        self.now = tail.began
        if odd := [s.name for s in tail.instruments if s.inverse or s.auctions]:
            raise ValueError(f"paper trading knows only linear contracts without sessions, not {', '.join(odd)}")
        self.contracts = {
            s.name: Contract(replace(s, tiers=()), self.now, last)
            for s, last in zip(tail.instruments, tail.last(self.now).tolist(), strict=True)
        }
        self.left: dict[str, Position] = {}  # what instruments made that are no longer in the universe
        self._charged: set[tuple[int, str]] = set()
        if kept:
            self._resume(kept)
        self._share()

    def kept(self) -> dict[str, Any]:
        # a next run hears again of what was paid since then: it begins where the bars of the slowest end
        since = min(c.clock for c in self.contracts.values()) - LATEST
        self._charged = {p for p in self._charged if p[0] > since}
        return {
            "layout": LAYOUT,
            "time": self.now,
            "capital": self.capital,
            "funding": self.funding,
            "charged": list(self._charged),
            "contracts": {name: c.kept(since) for name, c in self.contracts.items()},
            "idle": {name: self._made(name) for name, c in self.contracts.items() if not c.qty and not c.open_orders},
            "left": self.left,
        }

    def _resume(self, kept: dict[str, Any]) -> None:
        gone = kept["contracts"].keys() - self.contracts.keys()
        if held := gone - kept["idle"].keys():
            raise ValueError(f"the run also has {', '.join(sorted(held))}, which the universe must keep")
        self.left = _added(kept["left"], {name: kept["idle"][name] for name in gone})
        self.now = kept["time"]
        self.funding |= {name: paid for name, paid in kept["funding"].items() if name not in gone}
        self._charged = {(time, name) for time, name in kept["charged"]}
        for name in kept["contracts"].keys() - gone:
            its = kept["contracts"][name]
            self.contracts[name] = Contract.resumed(self.contracts[name].spec, its)

    def refused(self) -> list[tuple[int, str, float, str]]:
        """When, which instrument, the quantity and why, of those since the last time that this was asked."""
        return sorted((time, i, qty, why) for i, c in self.contracts.items() for time, qty, why in c.refused())

    @property
    def waits(self) -> bool:
        """Whether an order may still do something."""
        return any(c.open_orders for c in self.contracts.values())

    @property
    def equity(self) -> dict[str, float]:
        """By account."""
        made = dict.fromkeys(self.deposits, 0.0)
        for name, contract in self.contracts.items():
            made[contract.spec.account] += contract.equity + self.funding[name]
        for its in self.left.values():
            made[its["account"]] += its["made"]
        return {name: paid_in + made[name] for name, paid_in in self.deposits.items()}

    def advance(self, t: int) -> list[Trade]:
        """Time passes to `t`: what the orders did."""
        self.now = t
        self._price()
        prices = self.tail.window(t).bars
        cells = [prices.columns[c].values for c in ("open", "high", "low", "close")]
        found = []
        for i, (name, contract) in enumerate(self.contracts.items()):
            known, over = min(t, self.tail.since(self.tail.fills, name).value), self.tail.gate.ends[name]
            for k in np.flatnonzero((prices.starts >= contract.clock) & (prices.end <= known)):
                if prices.end[k] > over:
                    contract.settle(over)
                found += contract.meet(int(prices.starts[k]), int(prices.end[k]), tuple(c[k, i] for c in cells))
            if known >= over:
                contract.settle(over)
                found += contract.pass_to(max(over, contract.clock))
        self._charge()
        self._share()
        return sorted(found, key=lambda trade: trade.time)

    def account(self) -> Account:
        each = self.contracts.items()
        return Account(
            time=self.now,
            qty={name: c.qty for name, c in each},
            avg_price={name: float(c.book["avg_price"][0]) for name, c in each},
            opened={name: int(c.book["opened"][0]) for name, c in each if c.qty},
            fees={name: float(c.book["fees"][0]) for name, c in each},
            funding=dict(self.funding),
            orders={name: c.open_orders for name, c in each},
            equity=self.equity,
            deposits=dict(self.deposits),
            mark={name: c.mark for name, c in each},
        )

    def orders(self) -> list[Open]:
        return [order for contract in self.contracts.values() for order in contract.orders()]

    def standing(self, t: int) -> Standing:
        """The accounts at the last prices known at `t`."""
        prices = self._marks(t)
        its = {name: self._made(name, prices[name]) for name in self.contracts}
        return standing(self.deposits, _added(self.left, its))

    def _made(self, name: str, price: float | None = None) -> Position:
        c, paid = self.contracts[name], self.funding[name]
        price = c.mark if price is None else price
        avg, fees = float(c.book["avg_price"][0]), float(c.book["fees"][0])
        made = c.equity_at(price) + paid
        return position(c.spec.account, c.qty, price, avg, c.spec.multiplier, made, fees, paid)

    def trades(self, since: int) -> list[Trade]:
        """None that the journal lacks: it is written together with the account."""
        return []

    def send(self, commands: list[Command]) -> None:
        if any(c.code % REDUCE_ONLY == TRANSFER for c in commands):
            raise NotImplementedError("paper trading moves no money between accounts")
        by_name = defaultdict(list)
        for c in commands:
            by_name[c.instrument].append(c)
        for name, its in by_name.items():
            self.contracts[name].send(self.now, its)

    def arrived(self, ids: list[int]) -> set[int]:
        """None: that it has an order is saved together with the order's being sent."""
        return set()

    def _share(self) -> None:
        """Every contract stands on all the money of its account."""
        equity = self.equity
        for contract in self.contracts.values():
            contract.back(equity[contract.spec.account] - contract.equity)

    def _price(self) -> None:
        """The lake may end before the start: what the feed has filled in since is known now."""
        unknown = {name: c for name, c in self.contracts.items() if np.isnan(c.mark)}
        for clock in {c.clock for c in unknown.values()}:
            last = self._marks(clock)
            for name, contract in unknown.items():
                if contract.clock == clock:
                    contract.price(last[name])

    def _charge(self) -> None:
        """A payment that becomes known later is still for the position and the last close of its time."""
        due = [p for p in self.tail.payments.keys() - self._charged if p[0] <= self.contracts[p[1]].clock]
        self._charged.update(due)
        rates = {p: self.tail.payments.pop(p) for p in due}
        marks = {time: self._marks(time) for time in {time for time, _ in due}}
        for time, name in due:
            contract = self.contracts[name]
            if held := contract.held(time):
                self.funding[name] -= held * marks[time][name] * contract.spec.multiplier * rates[time, name]

    def _marks(self, t: int) -> dict[str, float]:
        met = {name: c.mark for name, c in self.contracts.items()}
        return dict(zip(self.tail.names, with_last(self.tail.last(t), self.tail.names, met).tolist(), strict=True))


def _added(before: dict[str, Position], now: dict[str, Position]) -> dict[str, Position]:
    """A name that was listed twice made what both of them did."""
    both = before | now
    for name in before.keys() & now.keys():
        a, b = before[name], now[name]
        made, fees, funding = a["made"] + b["made"], a["fees"] + b["fees"], a["funding"] + b["funding"]
        both[name] = Position(**{**b, "made": made, "fees": fees, "funding": funding})
    return both
