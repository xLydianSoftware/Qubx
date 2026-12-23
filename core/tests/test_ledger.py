"""What we believe we hold is what the venue says we hold, in every kind of network."""

import asyncio
import random
from collections import Counter

import pytest
from fake_exchange import FakeExchange, Instant, Network
from qx.live.exchange import Placed, Refused, Report
from qx.live.ledger import Ledger
from qx.live.session import Unexplained

A, B = "X:A", "X:B"
FINE = Network()
BAD = Network(lost=0.15, doubled=0.2, slow=4.0, silent=40.0)
WORST = Network(lost=0.4, doubled=0.5, slow=12.0, silent=8.0)


class Desk:
    """A venue, our ledger of it, and what the ledger told."""

    def __init__(self, loop, network=FINE, seed=0):
        self.venue = FakeExchange(loop.clock, network, seed)
        self.told = []
        self.ledger = Ledger(
            self.venue,
            loop.clock,
            on_trade=lambda trade: self.told.append(("trade", trade.order, trade.qty)),
            on_rest=lambda id, price: self.told.append(("rests", id, price)),
            on_end=lambda id, why: self.told.append(("end", id, why)),
        )


def play(script, network=FINE, seed=0):
    """Runs `script(desk)` beside the ledger."""
    loop = Instant()

    async def both():
        desk = Desk(loop, network, seed)
        running = asyncio.create_task(desk.ledger.run())
        acting = asyncio.create_task(script(desk))
        await asyncio.wait([running, acting], return_when=asyncio.FIRST_COMPLETED)
        running.cancel()
        if not acting.done():
            acting.cancel()
            running.result()
        acting.result()
        return desk

    try:
        return loop.run_until_complete(both())
    finally:
        loop.close()


def test_an_order_from_the_first_word_to_the_last():
    async def script(desk):
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        await asyncio.sleep(1)
        desk.ledger.amend(1, 98.0)
        await asyncio.sleep(1)
        desk.venue.hit(1, 1.0)
        await asyncio.sleep(1)
        desk.ledger.cancel(1)
        await asyncio.sleep(1)

    desk = play(script)
    assert desk.told == [("rests", 1, 99.0), ("rests", 1, 98.0), ("trade", 1, 1.0), ("end", 1, "")]
    assert desk.ledger.qty == {A: 1.0} and not desk.ledger.working


def test_a_refusal_ends_an_order_and_says_why():
    async def script(desk):
        desk.ledger.place(Placed(1, A, 0.0, 99.0))
        await asyncio.sleep(1)

    assert play(script).told == [("end", 1, "nothing to trade")]


@pytest.mark.parametrize("network", [BAD, WORST], ids=["bad", "worst"])
@pytest.mark.parametrize("seed", range(60))
def test_the_position_is_true_in_the_end(network, seed):
    """Five minutes of orders, amends, cancels and trades, ours and a stranger's; then all orders are cancelled."""

    async def script(desk):
        chance, ids = random.Random(1000 + seed), []
        for id in range(1, 61):
            price = chance.choice([None, 99.0, 98.0, 97.0])
            desk.ledger.place(Placed(id, chance.choice([A, B]), chance.choice([-1, 1]) * chance.randint(1, 5), price))
            ids.append(id)
            for _ in range(3):
                await asyncio.sleep(chance.uniform(0, 3))
                which = chance.choice(ids[-6:])
                act = chance.choice(["hit", "hit", "cancel", "amend", "stranger"])
                if act == "hit":
                    desk.venue.hit(which, chance.randint(1, 3))
                elif act == "cancel":
                    desk.ledger.cancel(which)
                elif act == "amend":
                    desk.ledger.amend(which, chance.choice([96.0, 95.0]))
                elif chance.random() < 0.1:
                    desk.venue.stranger(A, -1.0)
        for id in ids:
            desk.ledger.cancel(id)
        await asyncio.sleep(600)

    desk = play(script, network, seed)
    venue, ledger = desk.venue, desk.ledger
    assert not ledger.working and all(order.ended for order in venue.orders.values())
    assert {k: v for k, v in ledger.qty.items() if v} == {k: v for k, v in venue.held.items() if v}
    assert max(venue.arrived.values()) == 1, "no order was placed twice"
    trades = [t for t in desk.told if t[0] == "trade"]
    assert Counter(trades) == Counter(("trade", t.order, t.qty) for t in venue.traded), "each trade was told once"
    ends = [id for what, id, _ in desk.told if what == "end"]
    assert sorted(ends) == list(range(1, 61)), "each order ended once"
    for id in ends:
        told = [what for what, of, _ in desk.told if of == id]
        assert told[-1] == "end", "nothing is told of an order after its end"
    never = {id for what, id, why in desk.told if what == "end" and why == "never arrived"}
    assert never.isdisjoint(venue.orders), "what never arrived is not there"


def test_an_order_the_venue_took_is_not_given_up_when_it_cannot_find_it():
    async def script(desk):
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        await asyncio.sleep(1)
        hidden, desk.venue.orders = desk.venue.orders, {}
        await asyncio.sleep(100)
        assert 1 in desk.ledger.working
        desk.venue.orders = hidden
        desk.venue.hit(1, 3.0)
        await asyncio.sleep(1)

    assert play(script).told[-2:] == [("trade", 1, 3.0), ("end", 1, "")]


def test_an_order_that_ends_in_silence_is_found_out():
    async def script(desk):
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        desk.ledger.place(Placed(2, A, 1.0, 99.0))
        await asyncio.sleep(1)
        desk.venue._tell = lambda news: None
        desk.venue.hit(1, 3.0)
        desk.venue._cancel(2, desk.venue.clock())
        await asyncio.sleep(40)

    desk = play(script)
    assert desk.ledger.qty == {A: 3.0} and not desk.ledger.working
    assert sorted(desk.told[2:]) == [("end", 1, ""), ("end", 2, ""), ("trade", 1, 3.0)]


@pytest.mark.parametrize("seed", range(20))
def test_the_last_of_many_amends_is_the_one_that_stays(seed):
    async def script(desk):
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        for price in (98.0, 97.0, 96.0):
            desk.ledger.amend(1, price)
        await asyncio.sleep(100)

    desk = play(script, Network(slow=4.0), seed)
    assert desk.venue.orders[1].price == 96.0 and desk.told[-1] == ("rests", 1, 96.0)


@pytest.mark.parametrize("seed", range(40))
def test_what_we_were_told_of_an_amend_is_where_the_order_rests(seed):
    async def script(desk):
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        await asyncio.sleep(30)
        desk.ledger.amend(1, 98.0)
        await asyncio.sleep(100)

    desk = play(script, Network(lost=0.4, slow=4.0), seed)
    if 1 in desk.venue.orders:
        assert desk.told[-1] == ("rests", 1, desk.venue.orders[1].price)


def test_an_amend_that_arrives_after_we_stopped_waiting_counts():
    async def script(desk):
        async def late(id, price, until):
            asyncio.get_running_loop().call_later(3, desk.venue._amend, id, price, until)
            raise TimeoutError

        desk.venue.amend = late
        desk.ledger.place(Placed(1, A, 3.0, 99.0))
        desk.ledger.amend(1, 98.0)
        await asyncio.sleep(10)

    assert play(script).told == [("rests", 1, 99.0), ("rests", 1, 98.0)]


def test_a_position_nobody_can_explain_stops_the_run():
    async def script(desk):
        await asyncio.sleep(1)
        desk.venue.held[A] = 5.0
        await asyncio.sleep(1000)

    with pytest.raises(Unexplained, match="we hold"):
        play(script)


def test_a_start_ends_what_was_left_and_takes_what_is_held():
    loop = Instant()

    async def begin():
        desk = Desk(loop, BAD)
        desk.venue._place(Placed(7, A, 5.0, 99.0), loop.clock())
        desk.venue.hit(7, 2.0)
        desk.venue.stranger(B, -1.0)
        await desk.ledger.start()
        return desk

    desk = loop.run_until_complete(begin())
    loop.close()
    assert desk.venue.orders[7] == Report(7, True, 2.0, 99.0)
    assert desk.ledger.qty == {A: 2.0, B: -1.0} and desk.told == []


def test_a_listener_that_dies_ends_the_run():
    async def script(desk):
        await asyncio.sleep(1000)

    async def dies(self, hear, opened):
        raise OSError("no network")

    with pytest.MonkeyPatch.context() as patch, pytest.raises(OSError, match="no network"):
        patch.setattr(FakeExchange, "listen", dies)
        play(script)


def test_a_request_that_comes_too_late_does_nothing():
    venue = FakeExchange(lambda: 10, FINE, 0)
    with pytest.raises(Refused, match="too late"):
        venue._place(Placed(1, A, 1.0, 99.0), 9)
