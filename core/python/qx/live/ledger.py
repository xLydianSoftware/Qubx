"""Our orders at a venue and what we hold, true whatever gets lost, comes twice or comes late on the way."""

import asyncio
import contextlib
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from qx.live.exchange import Exchange, Placed, Refused, Report, Trade
from qx.live.session import Unexplained

logger = logging.getLogger(__name__)

SECOND = 10**9
WINDOW = 5 * SECOND  # how long a request may travel
LATE = 60 * SECOND  # a venue lists a trade at most so long after it
EVERY = 30.0  # seconds between two looks at all the venue has of us
PATIENCE = 3  # looks in a row that differ before a person must look
SHORT, LONG = 0.25, 8.0  # seconds between two questions
DUST = 1e-9


@dataclass
class Working:
    """An order of ours until all of it is known."""

    order: Placed
    known: bool = False  # the venue has it, or had
    price: float | None = None  # the last that was told of it
    booked: float = 0.0
    filled: float = 0.0  # as the venue says, which can be ahead of the trades it told us of
    ended: bool = False
    why: str = ""
    # one request at a time, in the order in which they were made; only a cancel does not wait
    lane: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def lacks(self) -> bool:
        """The venue says that more traded than we know of."""
        return self.filled > self.booked + DUST


class Ledger:
    """
    Four rules, and no exception to them:

    - What we hold is what we held at the start and every trade since, each counted once by its id. Nothing else
      changes it, no list of positions either.
    - A request without an answer is not repeated and not forgotten: the venue is asked for the order, by our id, until
      it knows it or can no longer get it.
    - An order is over once the venue says that it ended and we have every trade it ended with. Only then
      `on_end(id, why)` is called: after the last `on_trade`. `on_rest(id, price)`: it is there, at this price.
    - The venue's positions only check ours. If they go on to differ, `run` raises `Unexplained`.
    """

    def __init__(
        self,
        exchange: Exchange,
        clock: Callable[[], int],
        on_trade: Callable[[Trade], None] = lambda trade: None,
        on_rest: Callable[[int, float], None] = lambda id, price: None,
        on_end: Callable[[int, str], None] = lambda id, why: None,
    ):
        self.exchange, self.clock = exchange, clock
        self.on_trade, self.on_rest, self.on_end = on_trade, on_rest, on_end
        self.qty: defaultdict[str, float] = defaultdict(float)
        self.working: dict[int, Working] = {}
        self._booked: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._asked = clock()  # when we last asked for all trades
        self._look = asyncio.Event()
        self._failed: BaseException | None = None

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
        self.qty.clear()
        self.qty.update(held)

    async def run(self) -> None:
        """Until it is cancelled, or the positions cannot be explained."""
        listening = asyncio.create_task(self.exchange.listen(self.hear, self._look.set))
        listening.add_done_callback(self._ended)
        differed = 0
        try:
            while True:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._look.wait(), EVERY)
                self._look.clear()
                if self._failed:
                    raise self._failed
                for order in list(self.working.values()):
                    self._begin(self._ask_in_lane(order))
                await self._catch_up()
                while any(order.lacks for order in self.working.values()):
                    await asyncio.sleep(SHORT)
                    await self._catch_up()
                differed = differed + 1 if await self._differs() else 0
                if differed >= PATIENCE:
                    raise Unexplained(f"we hold {dict(self.qty)}, the venue says {await self.exchange.positions()}")
        finally:
            for task in (listening, *self._tasks):
                task.cancel()

    def place(self, order: Placed) -> None:
        if order.id in self.working:
            raise ValueError(f"there is an order {order.id} already")
        self.working[order.id] = working = Working(order)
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
        order.filled = max(order.filled, report.filled)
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
        self.qty[trade.instrument] += trade.qty
        self.on_trade(trade)
        if order := self.working.get(trade.order):
            order.booked += abs(trade.qty)
            self._close(order)

    def _close(self, order: Working) -> None:
        if order.lacks:
            self._look.set()
        elif order.ended and self.working.pop(order.order.id, None):
            self.on_end(order.order.id, order.why)

    async def _catch_up(self) -> None:
        for trade in sorted(await self._trades(), key=lambda trade: trade.time):
            self._book(trade)

    async def _trades(self) -> list[Trade]:
        """All that may have been missing when we last asked, and since."""
        now, since = self.clock(), self._asked - LATE
        found = await _answer(lambda: self.exchange.trades(since))
        self._asked = now
        return found

    async def _differs(self) -> bool:
        """Whether the venue holds something else, at a moment when nothing is on its way."""
        known = len(self._booked)
        theirs = await _answer(self.exchange.positions)
        if self.working or len(self._booked) != known:
            return False
        return any(abs(self.qty[name] - theirs.get(name, 0.0)) > DUST for name in self.qty.keys() | theirs.keys())

    # tasks

    def _begin(self, work: Awaitable[None]) -> None:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._ended)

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
