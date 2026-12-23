"""Our orders at a venue and what we hold, true whatever gets lost, comes twice or comes late on the way."""

import asyncio
import contextlib
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from qx.live.exchange import Exchange, Placed, Refused, Report, Trade
from qx.live.session import Unexplained

logger = logging.getLogger(__name__)

SECOND = 10**9
WINDOW = 5 * SECOND  # how long a request may travel
LATE = 60 * SECOND  # a venue lists a trade at most so long after it
EVERY = 30.0  # seconds between two looks at all the venue has of us
PATIENCE = 90 * SECOND  # how long positions may differ, or an order lack trades, before a person must look
SHORT, LONG = 0.25, 8.0  # seconds between two questions


@dataclass
class Working:
    """An order of ours until all of it is known. What traded is counted in lots, which add up without a rest."""

    order: Placed
    sent: int  # when
    known: bool = False  # the venue has it, or had
    price: float | None = None  # the last that was told of it
    booked: int = 0
    filled: int = 0  # as the venue says, which can be ahead of the trades it told us of
    ended: bool = False
    why: str = ""
    lacking: int | None = None  # since when it lacks trades
    # one request at a time, in the order in which they were made; only a cancel does not wait
    lane: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def lacks(self) -> bool:
        """The venue says that more traded than we know of."""
        return self.filled > self.booked


class Ledger:
    """
    Four rules, and no exception to them:

    - What we hold is what we held at the start and every trade since, each counted once by its id. Nothing else
      changes it, no list of positions either.
    - A request without an answer is not repeated and not forgotten: the venue is asked for the order, by our id, until
      it knows it or can no longer get it.
    - An order is over once the venue says that it ended and we have every trade it ended with. Only then
      `on_end(id, why)` is called: after the last `on_trade`. `on_rest(id, price)`: it is there, at this price.
    - The venue's positions only check ours. If one goes on to differ, `run` raises `Unexplained`, whatever orders rest.

    `lots`: of what all amounts are multiples, for every instrument that the account may hold.
    """

    def __init__(
        self,
        exchange: Exchange,
        clock: Callable[[], int],
        lots: Mapping[str, float],
        on_trade: Callable[[Trade], None] = lambda trade: None,
        on_rest: Callable[[int, float], None] = lambda id, price: None,
        on_end: Callable[[int, str], None] = lambda id, why: None,
    ):
        self.exchange, self.clock, self.lots = exchange, clock, lots
        self.on_trade, self.on_rest, self.on_end = on_trade, on_rest, on_end
        self._held: defaultdict[str, int] = defaultdict(int)  # in lots
        self._differs: dict[str, int] = {}  # since when the venue holds something else
        self.working: dict[int, Working] = {}
        self._booked: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._asked = clock()  # when we last asked for all trades
        self._look = asyncio.Event()
        self._failed: BaseException | None = None

    @property
    def qty(self) -> dict[str, float]:
        return {name: count * self.lots[name] for name, count in self._held.items() if count}

    async def start(self) -> None:
        """Ends what an earlier run left open, then takes the positions as they are."""
        for left in await _answer(self.exchange.open_orders):
            while not (await _answer(lambda left=left: self.exchange.report(left.id)) or left).ended:
                with contextlib.suppress(Exception):
                    await self.exchange.cancel(left.id, self.clock() + WINDOW)
                await asyncio.sleep(SHORT)
        listed: set[str] | None = None
        while listed != self._booked:
            # a trade must be in both or in neither
            listed = self._booked
            await asyncio.sleep(LATE / SECOND if listed is None else SHORT)
            held = await _answer(self.exchange.positions)
            self._booked = {trade.id for trade in await self._trades()}
        self._held.clear()
        self._held.update({name: self._count(name, qty) for name, qty in held.items()})

    async def run(self) -> None:
        """Until it is cancelled, or the positions cannot be explained."""
        listening = asyncio.create_task(self.exchange.listen(self.hear, self._look.set))
        listening.add_done_callback(self._ended)
        pause = SHORT
        checked = self.clock()
        try:
            while True:
                lacking = any(order.lacks for order in self.working.values())
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._look.wait(), pause if lacking else EVERY)
                pause = SHORT if self._look.is_set() else min(2 * pause, LONG)
                self._look.clear()
                if self._failed:
                    raise self._failed
                await self._catch_up()
                if not lacking or self.clock() - checked > EVERY * SECOND:
                    checked = self.clock()
                    await self._check()
        finally:
            for task in (listening, *self._tasks):
                task.cancel()

    def place(self, order: Placed) -> None:
        if order.id in self.working:
            raise ValueError(f"there is an order {order.id} already")
        self.working[order.id] = working = Working(order, self.clock())
        self._begin(self._place(working))

    def amend(self, id: int, price: float) -> None:
        """Nothing happens to an order that is over."""
        if order := self.working.get(id):
            self._begin(self._amend(order, price))

    def cancel(self, id: int) -> None:
        if order := self.working.get(id):
            self._begin(self._cancel(order))

    def hear(self, news: Report | Trade) -> None:
        if isinstance(news, Trade):
            self._book(news)
        elif order := self.working.get(news.id):
            self._learn(order, news)

    # requests

    async def _place(self, order: Working) -> None:
        async with order.lane:
            until = self.clock() + WINDOW
            try:
                await self.exchange.place(order.order, until)
                self._rests(order, order.order.price)
            except Refused as why:
                self._learn(order, Report(order.order.id, True, 0.0, why=str(why)))
            except Exception as lost:
                logger.warning("order %d has no answer: %r", order.order.id, lost)
                await self._ask(order, until)

    async def _amend(self, order: Working, price: float) -> None:
        async with order.lane:
            if order.ended:
                return
            until = self.clock() + WINDOW
            try:
                await self.exchange.amend(order.order.id, price, until)
                self._rests(order, price)
            except Exception as why:
                # refused or lost: the order itself says at which price it is, once the request can do nothing any more
                logger.warning("order %d is not known to have moved: %r", order.order.id, why)
                order.price = None
                if not isinstance(why, Refused):
                    await self._sleep_until(until)
                await self._ask(order, until)

    async def _cancel(self, order: Working) -> None:
        """At once, also when the order is still on its way: it is said again until the order has ended."""
        while not order.ended:
            until = self.clock() + WINDOW
            try:
                await self.exchange.cancel(order.order.id, until)
            except Exception as why:
                # also a refusal does not say whether the order is alive
                logger.warning("order %d is not known to be cancelled: %r", order.order.id, why)
            await self._ask(order, until)
            if not order.ended:
                await asyncio.sleep(SHORT)

    async def _ask_in_lane(self, order: Working) -> None:
        async with order.lane:
            await self._ask(order, self.clock())

    async def _ask(self, order: Working, until: int) -> None:
        """What became of an order whose last request can do nothing after `until`."""
        while not order.ended:
            over = self.clock() > until
            report = await _answer(lambda: self.exchange.report(order.order.id))
            if report is not None:
                self._learn(order, report)
                return self._rests(order, report.price)
            # some venues need a while to find what they have taken
            if over and not order.known:
                return self._learn(order, Report(order.order.id, True, 0.0, why="never arrived"))
            await asyncio.sleep(SHORT)

    # what we learn

    def _learn(self, order: Working, report: Report) -> None:
        """Reports come in any order: an end is final, and `filled` only grows."""
        filled = self._count(order.order.instrument, report.filled)
        if filled > max(order.filled, order.booked):
            self._look.set()
        order.filled = max(order.filled, filled)
        if not order.ended:
            order.ended, order.why, order.known = report.ended, report.why, True
        self._close(order)

    def _rests(self, order: Working, price: float | None) -> None:
        order.known = True
        if price is not None and price != order.price and not order.ended:
            order.price = price
            self.on_rest(order.order.id, price)

    def _book(self, trade: Trade) -> None:
        if trade.id in self._booked:
            return
        self._booked.add(trade.id)
        count = self._count(trade.instrument, trade.qty)
        self._held[trade.instrument] += count
        self.on_trade(trade)
        if order := self.working.get(trade.order):
            order.booked += abs(count)
            self._close(order)

    def _close(self, order: Working) -> None:
        if not order.lacks:
            order.lacking = None
        if order.ended and not order.lacks and self.working.pop(order.order.id, None):
            self.on_end(order.order.id, order.why)

    async def _catch_up(self) -> None:
        for trade in sorted(await self._trades(), key=lambda trade: trade.time):
            self._book(trade)
        now = self.clock()
        for order in self.working.values():
            if order.lacks and order.lacking is None:
                order.lacking = now
            elif order.lacking is not None and now - order.lacking > PATIENCE:
                logger.error("order %d filled %d lots and we know of %d", order.order.id, order.filled, order.booked)
                order.lacking = now

    async def _trades(self) -> list[Trade]:
        """What may have been missing when we last asked, and since; of an order that lacks some, since it went."""
        now, lacking = self.clock(), [order.sent for order in self.working.values() if order.lacks]
        since = min([self._asked, *lacking]) - LATE
        found = await _answer(lambda: self.exchange.trades(since))
        self._asked = now
        return found

    async def _check(self) -> None:
        """
        Raises when the venue has long held something else than we do. After its positions it is asked for the orders
        and the trades: if none is news, nothing on its way explains a difference. If some is, the next check decides.
        """
        ours = self._held.copy()
        said = await _answer(self.exchange.positions)
        unsure = {order.order.instrument for order in self.working.values() if order.lane.locked()}
        free = [order for order in self.working.values() if not order.lane.locked()]
        if asking := {self._begin(self._ask_in_lane(order)): order.order.instrument for order in free}:
            _, silent = await asyncio.wait(asking, timeout=LONG)
            unsure |= {asking[task] for task in silent}
        await self._catch_up()
        unsure |= {order.order.instrument for order in self.working.values() if order.lacks}
        for name in ours.keys() | said.keys():
            if ours[name] == self._count(name, said.get(name, 0.0)):
                self._differs.pop(name, None)
            elif ours[name] == self._held[name] and name not in unsure:
                self._differs.setdefault(name, self.clock())
        if lasting := [name for name, since in self._differs.items() if self.clock() - since > PATIENCE]:
            both = {name: (ours[name] * self.lots[name], said.get(name, 0.0)) for name in lasting}
            raise Unexplained(f"we hold, and the venue says: {both}")

    def _count(self, name: str, qty: float) -> int:
        return round(qty / self.lots[name])

    # tasks

    def _begin(self, work: Awaitable[None]) -> asyncio.Task[None]:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._ended)
        return task

    def _ended(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (why := task.exception()):
            self._failed = why
            self._look.set()

    async def _sleep_until(self, time: int) -> None:
        while (left := time - self.clock()) >= 0:
            await asyncio.sleep(left / SECOND + 0.001)


async def _answer[T](ask: Callable[[], Awaitable[T]]) -> T:
    """Asks until there is an answer. Only for questions: asking twice changes nothing."""
    wait = SHORT
    while True:
        try:
            return await ask()
        except Exception as why:
            logger.warning("no answer yet: %r", why)
        await asyncio.sleep(wait)
        wait = min(2 * wait, LONG)
