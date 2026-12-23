"""Orders are written down, then sent: whenever the process dies, none is lost and none is there twice."""

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from typing import NamedTuple

import pytest
from fake_exchange import FakeExchange, Instant, Network
from qx import Every, Floats, StatefulStrategy, bars, zeros
from qx.live.exchange import Placed, Trade
from qx.live.ledger import WINDOW, Ledger
from qx.live.outbox import LAPSE, Outbox
from qx.live.session import Session
from qx.live.store import Store
from qx.live.venue import Account, Command
from qx.orders import AMEND, CANCEL_ALL, CANCEL_TAG, LIMIT
from test_engine import market
from test_live import PaperVenue, window

LOTS = {f"X:C{i}": 0.001 for i in range(9)}

SECOND = 10**9
FINE, BAD = Network(slow=1.0), Network(lost=0.2, doubled=0.3, slow=4.0)
M = market(100, 2)
A, B = M.names
TIMES = [int(t) for t in M.bars.end[60:64]]


class State(NamedTuple):
    calls: Floats
    order: Floats


class Turns(StatefulStrategy[None, State]):
    """Another target for one coin at a time. It never says it again, so an order that is lost stays so."""

    def data(self):
        return {"px": bars("1h")}

    def schedule(self):
        return Every("1h")

    def state(self, d):
        return zeros(State, d)

    def decide(self, x, book, orders, state):
        state.calls[:] += 1
        n = int(state.calls[0])
        orders.target(n % 2, 3.0 * n)
        if n == 3:
            orders.target(0, -1.0)


class Life:
    """Of a process: how much it does until it dies. None: it lives."""

    def __init__(self, left: int | None):
        self.left = left

    def go_on(self):
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                self.left = None
                raise KeyboardInterrupt


class Mortal(Store):
    def __init__(self, path, life):
        super().__init__(path)
        self.life = life

    @contextmanager
    def step(self):
        with super().step():
            yield
            self.life.go_on()
        self.life.go_on()

    def record(self, time, kind, **body):
        self.life.go_on()
        super().record(time, kind, **body)

    def save_state(self, strategy, time, state):
        self.life.go_on()
        super().save_state(strategy, time, state)

    def reached(self, sink, id):
        self.life.go_on()
        super().reached(sink, id)
        self.life.go_on()


class Far(FakeExchange):
    """Whoever asks may die before the request has left, while it is on its way, and before the answer is here."""

    life = Life(None)

    async def _request(self, does):
        self.life.go_on()
        try:
            self.life.go_on()
        except KeyboardInterrupt:
            asyncio.get_running_loop().call_later(self.chance.uniform(0, 8), self._again, does)
            raise
        answer = await super()._request(does)
        self.life.go_on()
        return answer


class Desk:
    """A venue for a session: the ledger of a `Far` exchange, run until it knows what became of each order."""

    def __init__(self, loop, exchange):
        self.loop, self.exchange = loop, exchange
        self.hear: Callable[[Trade], None] = lambda trade: None
        self.ledger = Ledger(exchange, loop.clock, LOTS, on_trade=lambda trade: self.hear(trade), on_end=self._over)
        self.why: dict[int, str] = {}
        loop.run_until_complete(self.ledger.start())
        self.running = loop.create_task(self.ledger.run())

    def account(self):
        return Account(self.loop.clock(), dict(self.ledger.qty), {}, {}, {}, {}, {}, {"main": 1e5}, {"main": 1e5})

    def trades(self, since):
        return self.loop.run_until_complete(self._ask(lambda: self.exchange.trades(since)))

    def arrived(self, ids):
        async def there():
            await asyncio.sleep(WINDOW / SECOND + 1)
            return {id for id in ids if await self._ask(lambda id=id: self.exchange.report(id))}

        return self.loop.run_until_complete(there())

    def send(self, commands):
        async def answered():
            for c in commands:
                while self.why.get(c.id, "never arrived") == "never arrived":
                    self.ledger.place(Placed(c.id, c.instrument, c.qty - self.ledger.qty.get(c.instrument, 0.0), None))
                    while self.ledger.working:
                        await asyncio.sleep(0.1)

        self.loop.run_until_complete(answered())

    def _over(self, id, why):
        self.why[id] = why

    async def _ask(self, question):
        while True:
            try:
                return await question()
            except TimeoutError:
                await asyncio.sleep(1)


class Clock(Instant):
    """The loop's own time stays small: a float of today's seconds loses short waits."""

    def clock(self) -> int:
        return TIMES[0] + super().clock()

    def pass_to(self, t):
        self._now = max(self._now, (t - TIMES[0]) / SECOND)


class World:
    """The exchange and the disk, which stay, and one process after another."""

    def __init__(self, path, network, seed=0):
        self.path, self.loop, self.deaths = path, Clock(), 0
        self.loop.set_exception_handler(lambda loop, about: None)  # it tells of every task that died with its process
        self.exchange = Far(self.loop.clock, network, seed)

    def run(self, lives, away=20.0):
        """Decides at all times. Every process but the last does as much as `lives` says, then `away` seconds pass."""
        for left in [*lives, None]:
            self.exchange.life = life = Life(left)
            try:
                self._process(Mortal(self.path, life))
                return
            except KeyboardInterrupt:
                self.deaths += 1
                self.exchange.life = Life(None)
                self.exchange._hear = lambda news: None
                self._end_tasks()
                self.loop.run_until_complete(asyncio.sleep(away))

    def _process(self, store):
        venue = Desk(self.loop, self.exchange)
        session = Session(Turns(), window(M, 50), venue, store)
        venue.hear = session.on_fill
        session.start()
        for t in TIMES:
            if t not in {d["time"] for d in store.journal("decision")}:
                # hours pass; the ledger's questions in between are not what this is about
                self.loop.pass_to(t)
                with store.step():
                    session.decide(t)
                session.send()
        self._end_tasks()

    def _end_tasks(self):
        tasks = asyncio.all_tasks(self.loop)
        for task in tasks:
            task.cancel()
        if tasks:
            self.loop.run_until_complete(asyncio.wait(tasks))

    def ended(self):
        """The orders that were left out as too old. Each of the others was sent, once, and none is unknown."""
        store, there = Store(self.path), self.exchange.arrived
        ids = {order["id"] for order in store.journal("order")}
        lapsed = {id for message in store.journal("message") for id in message["lapsed"]}
        left = {order["instrument"] for order in store.journal("order") if order["id"] in lapsed}
        assert all(any(name in message["text"] for message in store.journal("message")) for name in left)
        assert len(ids) == 5 and ids == lapsed | set(there) and not lapsed & set(there)
        assert set(there.values()) <= {1}
        if not lapsed:
            assert dict(self.exchange.held) == {A: 12.0, B: 9.0}
        assert sum(fill["qty"] for fill in store.journal("fill")) == sum(self.exchange.held.values())
        return lapsed


def test_no_order_is_lost_or_doubled_at_whatever_moment_the_process_dies(tmp_path):
    for left in range(10_000):
        world = World(tmp_path / f"{left}.db", FINE)
        world.run([left])
        assert not world.ended()
        if not world.deaths:
            break
    assert left > 60, "it died at every write and every request"


@pytest.mark.parametrize("seed", range(40))
def test_nor_on_a_bad_line_and_when_it_dies_again_as_it_starts(tmp_path, seed):
    world = World(tmp_path / "s.db", BAD, seed)
    draw = world.exchange.chance
    world.run([draw.randrange(120), draw.randrange(40), draw.randrange(40), draw.randrange(120)])
    world.ended()


def test_what_is_too_old_is_left_out_and_said(tmp_path):
    went, lapsed = 0, 0
    for left in range(10_000):
        world = World(tmp_path / f"{left}.db", FINE)
        world.run([left], away=LAPSE / SECOND + 60)
        told = world.ended()
        went, lapsed = went + (not told), lapsed + bool(told)
        if not world.deaths:
            break
    assert went > 10 and lapsed > 5


def test_a_run_from_before_there_was_a_place_sends_nothing_again(tmp_path):
    store = Store(tmp_path / "s.db")
    about = {"code": 1, "instrument": A, "qty": 1.0, "price": 0.0, "tag": 0, "sent": True}
    store.record(TIMES[0], "order", id=1, **about)
    world = World(tmp_path / "s.db", FINE)
    world.run([])
    assert 1 not in world.exchange.arrived


def test_read_only_sends_nothing_also_after_a_restart(tmp_path):
    world = World(tmp_path / "s.db", FINE)
    for t in TIMES[:2]:
        session = Session(Turns(), window(M, 50), Desk(world.loop, world.exchange), Store(world.path), read_only=True)
        session.start()
        session.decide(t)
        session.send()
        world._end_tasks()
    orders = session.store.journal("order")
    assert len(orders) == 2 and not any(order["sent"] for order in orders)
    assert not world.exchange.arrived


def test_a_cancel_goes_again_however_old_and_an_order_only_while_it_is_young(tmp_path):
    class Remembers(PaperVenue):
        def arrived(self, ids):
            assert ids == [2, 3, 5], "of a cancel no venue can say that it came"
            return {3}

    store, venue = Store(tmp_path / "s.db"), Remembers(M)
    outbox, now = Outbox(store, venue, read_only=False), TIMES[0]
    outbox.settle(now)
    marks = {A: 1.0, B: 1.0}
    of = lambda id, code: Command(id, code, A, 1.0, 1.0, 0)
    outbox.write(now, [of(1, CANCEL_ALL), of(2, LIMIT), of(3, LIMIT)], marks, 1.0)
    outbox.write(now + LAPSE, [of(4, CANCEL_TAG), of(5, LIMIT)], marks, 1.0)
    Outbox(store, venue, read_only=False).settle(now + LAPSE + 1)
    assert [c.id for c in venue.sent] == [1, 4, 5]
    assert [message["lapsed"] for message in store.journal("message")] == [[2]]
    outbox.send()
    assert len(venue.sent) == 3


class Quotes(StatefulStrategy[None, State]):
    """Takes back its orders and rests new ones, at every decision."""

    def data(self):
        return {"px": bars("1h")}

    def schedule(self):
        return Every("1h")

    def state(self, d):
        return zeros(State, d)

    def decide(self, x, book, orders, state):
        state.calls[:] += 1
        n = state.calls[0]
        orders.cancel_all(0)
        orders.limit(0, 1.0, 10.0 + n)
        orders.limit(0, -1.0, 90.0 + n)


class Moves(Quotes):
    """Rests one order and moves it, there and back, at every decision. The last word counts."""

    def decide(self, x, book, orders, state):
        state.calls[:] += 1
        if state.calls[0] == 1:
            state.order[:] = orders.limit(0, 1.0, 10.0)
        for price in (50.0, 10.0):
            orders.amend(0, int(state.order[0]), price + state.calls[0])


class Resting(PaperVenue):
    """What rests at it stays when the process dies: before an order is there, or before that is known."""

    def __init__(self):
        super().__init__(M)
        self.life, self.now, self.rest, self.ids = Life(None), TIMES[0], {}, set()

    def account(self):
        return Account(self.now, {}, {}, {}, {}, {}, {}, {"main": 1e5}, {"main": 1e5})

    def arrived(self, ids):
        return self.ids & set(ids)

    def send(self, commands):
        for c in commands:
            self.life.go_on()
            if c.cancels:
                self.rest = {id: price for id, price in self.rest.items() if id > c.id}
            elif c.code == AMEND:
                self.rest |= {c.tag: c.price} if c.tag in self.rest else {}
            else:
                assert c.id not in self.ids
                self.ids.add(c.id)
                self.rest[c.id] = c.price
            self.life.go_on()


def rests(strategy, path, left, away):
    """The prices that rest in the end, if the process dies once, and whether it did."""
    venue, died = Resting(), False
    for life in (Life(left), Life(None)):
        venue.life = life
        store = Mortal(path, life)
        try:
            session = Session(strategy, window(M, 50), venue, store)
            session.start()
            for t in TIMES:
                if t not in {d["time"] for d in store.journal("decision")}:
                    venue.now = t
                    with store.step():
                        session.decide(t)
                    session.send()
            break
        except KeyboardInterrupt:
            died = True
            venue.now += away
    return sorted(venue.rest.values()), died


@pytest.mark.parametrize(
    "strategy, whole, away",
    [(Quotes(), [14.0, 94.0], 20 * SECOND), (Quotes(), [14.0, 94.0], LAPSE + SECOND), (Moves(), [14.0], 20 * SECOND)],
)
def test_what_rests_is_the_same_at_whatever_moment_the_process_dies(tmp_path, strategy, whole, away):
    assert rests(strategy, tmp_path / "whole.db", None, 0) == (whole, False)
    for left in range(10_000):
        found, died = rests(strategy, tmp_path / f"{left}.db", left, away)
        if away < LAPSE:
            assert found == whole, left
        else:
            assert set(found) <= set(whole), "no order that was taken back is there"
        if not died:
            break
    assert left > 40
