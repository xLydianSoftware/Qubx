"""One instrument at the paper venue: an engine of its own, which goes on whenever its next bar is known."""

from dataclasses import astuple
from typing import Any, Self

import numpy as np

from qx._kernel import Kernel
from qx.live.exchange import Trade
from qx.live.live import Open, resting
from qx.live.rows import KINDS
from qx.live.store import packed, unpacked
from qx.live.venue import Command
from qx.market import Instrument
from qx.orders import REDUCE_ONLY, REFUSALS, Fill
from qx.run import DONE, ERRORS, FILL, advance

NOTHING = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
AT_ONCE = ([0], [(np.zeros(1, np.int64), np.zeros(1, np.int64))])


class Contract:
    """Its orders and position. `clock` is the end of the last bar its orders met; what is sent later waits for it."""

    def __init__(self, spec: Instrument, now: int, last: float):
        self.spec, self.clock = spec, now
        self.fills: list[tuple[int, bool, Fill]] = []  # when, and whether at the open of a bar
        self._heard = 0  # fills of the kernel
        self._traded = 0.0
        self._told = 0  # how many refusals
        self._waiting: list[tuple[int, list[Command]]] = []
        self.over = False  # its listing has ended
        # the last bar and the next one
        self._times = np.full((2, 2), now)
        self._prices = np.full((4, 2, 1), last)
        start, end = self._times
        open, high, low, close = self._prices
        self._kernel = Kernel(
            instruments=(spec,),
            accounts=[0],
            capital=[0.0],
            converter=[None],
            prices=((start, end, open, high, low, close), None),
            rows=[],
            cashflows=NOTHING,
            settlements=NOTHING,
            decisions=NOTHING[0],
            signals=[],
            report_at=NOTHING[0],
            start=now,
            stop=now,
            latency=(AT_ONCE, AT_ONCE),
            leverage=[np.inf],
            limits=[None],
            protection=[None],
            transfers=(0, 0.0, 0.0),
            notify_fills=True,
            notify_orders=False,
        )
        self.book, self._desk = self._kernel.book, self._kernel.desk
        self.book["mark"][0] = last
        self._run(now)

    def kept(self, since: int) -> dict[str, Any]:
        """What `resumed` needs, with the fills after `since`."""
        return {
            "clock": self.clock,
            "last": float(self.book["mark"][0]),
            "traded": self._traded,
            "over": self.over,
            "waiting": [(time, [astuple(c) for c in commands]) for time, commands in self._waiting],
            "fills": [fill for fill in self.fills if fill[0] > since],
            "engine": packed(self._kernel.kept()),
        }

    @classmethod
    def resumed(cls, spec: Instrument, kept: dict[str, Any]) -> Self:
        contract = cls(spec, kept["clock"], kept["last"])
        contract._traded = kept["traded"]
        contract._waiting = [(time, [Command(*c) for c in commands]) for time, commands in kept["waiting"]]
        contract.fills = [(time, at_open, Fill(*fill)) for time, at_open, fill in kept["fills"]]
        contract._kernel.resume(unpacked(kept["engine"]))
        if kept["over"]:
            contract.settle(contract.clock)
            contract._go_on(contract.clock)
        return contract

    @property
    def qty(self) -> float:
        return float(self.book["qty"][0])

    @property
    def open_orders(self) -> int:
        """Those that wait for their bar included."""
        waiting = sum(c.code % REDUCE_ONLY in KINDS for _, commands in self._waiting for c in commands)
        return int(self.book["resting"][0]) + waiting

    def orders(self) -> list[Open]:
        """Those that rest, and those that wait for their bar."""
        waiting = [c for _, commands in self._waiting for c in commands if c.code % REDUCE_ONLY in KINDS]
        return [resting(self.spec.name, order) for order in self._kernel.resting] + [
            Open(id=c.id, instrument=c.instrument, type=KINDS[c.code % REDUCE_ONLY], qty=c.qty, price=c.price,
                 status="PENDING")
            for c in waiting
        ]  # fmt: skip

    @property
    def mark(self) -> float:
        """The last price that its orders met, however long ago."""
        return float(self.book["mark"][0])

    @property
    def equity(self) -> float:
        """What it made, fees paid and without funding."""
        return self.equity_at(self.mark)

    def equity_at(self, price: float) -> float:
        worth = self.qty * price * self.spec.multiplier if self.qty else 0.0
        return float(self._traded + worth + self.book["fees"][0])

    def refused(self) -> list[tuple[int, float, str]]:
        """When, the quantity and why, of those since the last time that this was asked."""
        found = self._kernel.refused(self._told)
        self._told += len(found["time"])
        columns = (found[c].tolist() for c in ("time", "qty", "why"))
        return [(time, qty, REFUSALS[why]) for time, qty, why in zip(*columns, strict=True)]

    def held(self, time: int) -> float:
        """The position that pays funding then: a bar that opens at that time comes after it."""
        return self.qty - sum(fill.qty for t, at_open, fill in self.fills if (t, at_open) > (time, False))

    def back(self, others: float) -> None:
        """`others`: the equity of the account without this contract, which its losses may use up."""
        self.book["deposits"][0] = others

    def price(self, last: float) -> None:
        """What it cost before the bars that its orders will meet, for one that began without knowing."""
        self.book["mark"][0] = self._prices[:, 1] = last

    def send(self, time: int, commands: list[Command]) -> None:
        self._waiting.append((time, commands))
        self._go_on(self.clock)

    def meet(self, start: int, end: int, prices: tuple[float, ...]) -> list[Trade]:
        """The next bar: open, high, low, close."""
        self._times[:, 0], self._prices[:, 0] = self._times[:, 1], self._prices[:, 1]
        self._times[:, 1], self._prices[:, 1, 0] = (start, end), prices
        self._kernel.next_bar()
        self.clock = end
        return self.pass_to(end)

    def settle(self, time: int) -> None:
        """Its listing ends then: the venue cancels its orders and pays the position out at the last price before."""
        if not self.over:
            self.over = True
            self._kernel.settle((np.array([max(time, self.clock)]), np.zeros(1, np.int64), np.array([self.mark])))

    def pass_to(self, end: int) -> list[Trade]:
        """What happens until then, as far as its bars are known."""
        before = len(self.fills)
        self._go_on(end)
        if not (new := self.fills[before:]):
            return []
        found = self._kernel.fills(self._heard - len(new))
        fees, makers = (found[c].tolist() for c in ("fee", "maker"))
        return [
            Trade("", f.order, self.spec.name, f.qty, f.price, fee, time, maker)
            for (time, _, f), fee, maker in zip(new, fees, makers, strict=True)
        ]

    def _go_on(self, end: int) -> None:
        while self._waiting and self._waiting[0][0] <= end:
            time, commands = self._waiting.pop(0)
            for command in commands:
                self._run(time)
                self._write(command)
        self._run(end)

    def _write(self, c: Command) -> None:
        self._desk["code"][0], self._desk["tag"][0] = c.code, c.tag
        self._desk["qty"][0], self._desk["price"][0] = c.qty, c.price
        self._desk["count"][0], self._desk["next_id"][0] = 1, c.id + 1

    def _run(self, stop: int) -> None:
        self._kernel.run_until(stop)
        while (event := advance(self._kernel.address)) == FILL:
            (_, tag, order), (qty, price) = self._desk["fill_ref"].tolist(), self._desk["fill_num"].tolist()
            time = int(self._desk["now"][0])
            self.fills.append((time, bool(time == self._times[0, 1]), Fill(0, qty, price, tag, order)))
            self._heard += 1
            self._traded -= qty * price * self.spec.multiplier
        if event != DONE:
            raise ERRORS[event]
