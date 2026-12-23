"""A venue made up for tests, and a network between it and us that loses, doubles, delays and disorders."""

import asyncio
import random
import selectors
from collections import defaultdict
from dataclasses import dataclass, replace

from qx.live.exchange import Placed, Refused, Report, Trade

S = 10**9


class Jumping(selectors.SelectSelector):
    def __init__(self, loop):
        super().__init__()
        self.loop = loop

    def select(self, timeout=None):
        self.loop._now += timeout or 0.0
        return super().select(0)


class Instant(asyncio.SelectorEventLoop):
    """Its clock jumps to the next thing to do, so that hours pass in a moment and every run is the same."""

    def __init__(self):
        self._now = 1.0
        super().__init__(Jumping(self))

    def time(self):
        return self._now

    def clock(self) -> int:
        return round(self._now * S)


@dataclass
class Network:
    """Chances, each of one message, and the longest delay in seconds."""

    lost: float = 0.0
    doubled: float = 0.0
    slow: float = 0.0
    silent: float = 0.0  # seconds between two breaks of the connection that tells us things; 0: it holds


class FakeExchange:
    """
    The truth is in `orders`, `held` and `traded`. Whoever wants to trade against us does it with `hit`. A request may
    be lost before it arrives, or its answer after; or come late; one that is late beyond its `until` does nothing.
    """

    def __init__(self, clock, network: Network, seed: int):
        self.clock, self.network, self.chance = clock, network, random.Random(seed)
        self.orders: dict[int, Report] = {}
        self.placed: dict[int, Placed] = {}
        self.left: dict[int, float] = {}
        self.held: defaultdict[str, float] = defaultdict(float)
        self.traded: list[Trade] = []
        self.arrived = defaultdict(int)
        self._hear = lambda news: None

    # requests

    async def place(self, order, until):
        return await self._request(lambda: self._place(order, until))

    async def amend(self, id, price, until):
        return await self._request(lambda: self._amend(id, price, until))

    async def cancel(self, id, until):
        return await self._request(lambda: self._cancel(id, until))

    async def report(self, id):
        return await self._request(lambda: self.orders.get(id))

    async def open_orders(self):
        return await self._request(lambda: [order for order in self.orders.values() if not order.ended])

    async def trades(self, since):
        # the last ones are not listed yet
        seen = self.clock() - self.chance.choice([0, 2, 10]) * S if self.network.slow else self.clock()
        return await self._request(lambda: [t for t in self.traded if since <= t.time <= seen])

    async def positions(self):
        return await self._request(lambda: dict(self.held))

    async def listen(self, hear, opened):
        while True:
            self._hear = hear
            opened()
            await asyncio.sleep(self.network.silent * self.chance.uniform(0.5, 1.5) or 1e9)
            self._hear = lambda news: None
            await asyncio.sleep(self.chance.uniform(0, 5))

    async def _request(self, does):
        await self._travel()
        if self._happens(self.network.lost):
            if self._happens(0.5):
                # not lost at all, but later than we wait for its answer
                asyncio.get_running_loop().call_later(self.chance.uniform(0, 10), self._again, does)
            await asyncio.sleep(3)
            raise TimeoutError("the request was lost")
        if self._happens(self.network.doubled):
            asyncio.get_running_loop().call_later(self._delay(), self._again, does)
        answer = does()
        await self._travel()
        if self._happens(self.network.lost):
            await asyncio.sleep(3)
            raise TimeoutError("the answer was lost")
        return answer

    @staticmethod
    def _again(does):
        try:
            does()
        except Refused:
            pass

    async def _travel(self):
        await asyncio.sleep(self._delay())

    def _delay(self):
        long = self._happens(0.1)
        return self.network.slow * self.chance.random() * (1.0 if long else 0.05)

    def _happens(self, chance):
        return self.chance.random() < chance

    # what the venue does

    def _place(self, order, until):
        self._in_time(until)
        if order.id in self.orders:
            raise Refused("there is an order with this id")
        self.arrived[order.id] += 1
        if order.qty == 0:
            raise Refused("nothing to trade")
        self.placed[order.id], self.left[order.id] = order, abs(order.qty)
        self.orders[order.id] = Report(order.id, False, 0.0, order.price)
        if order.price is None:
            self._trade(order.id, abs(order.qty), 100.0)
        else:
            self._tell(self.orders[order.id])

    def _amend(self, id, price, until):
        self._in_time(until)
        self._alive(id)
        self.orders[id] = replace(self.orders[id], price=price)
        self._tell(self.orders[id])

    def _cancel(self, id, until):
        self._in_time(until)
        self._alive(id)
        self.orders[id] = replace(self.orders[id], ended=True)
        self._tell(self.orders[id])

    def _in_time(self, until):
        if self.clock() > until:
            raise Refused("too late")

    def _alive(self, id):
        if id not in self.orders or self.orders[id].ended:
            raise Refused("no such order: never placed, cancelled or filled")

    def hit(self, id, qty):
        """Somebody trades with an order of ours, if it rests."""
        if id in self.orders and not self.orders[id].ended:
            self._trade(id, min(qty, self.left[id]), self.orders[id].price)

    def stranger(self, instrument, qty):
        """A trade that is none of our orders', such as a liquidation."""
        self._book(0, instrument, qty, 100.0)

    def _trade(self, id, qty, price):
        order = self.placed[id]
        self.left[id] = round(self.left[id] - qty, 9)
        filled = round(abs(order.qty) - self.left[id], 9)
        self.orders[id] = replace(self.orders[id], filled=filled, ended=self.left[id] == 0)
        self._book(id, order.instrument, qty if order.qty > 0 else -qty, price)
        self._tell(self.orders[id])

    def _book(self, id, instrument, qty, price):
        trade = Trade(f"t{len(self.traded)}", id, instrument, qty, price, 0.0, self.clock())
        self.traded.append(trade)
        self.held[instrument] = round(self.held[instrument] + qty, 9)
        self._tell(trade)

    def _tell(self, news):
        """Each one on a way of its own, so a later one may overtake it."""
        if self._happens(self.network.lost):
            return
        for _ in range(1 + self._happens(self.network.doubled)):
            asyncio.get_running_loop().call_later(self._delay(), lambda: self._hear(news))
