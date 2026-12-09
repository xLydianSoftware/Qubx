"""Fills the venue reports for an order we no longer hold open, end to end (real AccountManager and
ProcessingManager): a late deal of an evicted order, a deal recovered by a hist-deals fetch, and an
order the venue still lists open after we terminalized it. Each fill reaches the strategy once."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from qubx.core.account_manager import AccountManager
from qubx.core.basics import (
    Deal,
    Instrument,
    Order,
    OrderOrigin,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    RejectCause,
)
from qubx.core.events import (
    AccountSnapshot,
    AccountSnapshotEvent,
    DealEvent,
    OrderAcceptedEvent,
    OrderCanceledEvent,
    OrderFilledEvent,
    OrderRejectedEvent,
)
from qubx.core.lookups import lookup
from qubx.core.mixins.processing import ProcessingManager
from tests.qubx.core.conftest import make_pm

T0 = np.datetime64("2026-05-28T00:00:00", "ns")


def _inst(symbol: str) -> Instrument:
    inst = lookup.find_symbol("BINANCE.UM", symbol)
    assert inst is not None
    return inst


BTC = _inst("BTCUSDT")
ETH = _inst("ETHUSDT")
EX = BTC.exchange


class _Clock:
    def __init__(self):
        self.t = T0

    def time(self) -> np.datetime64:
        return self.t

    def at(self, seconds: int) -> np.datetime64:
        self.t = T0 + np.timedelta64(seconds, "s")
        return self.t


def _setup(*, read_only: bool = False) -> tuple[AccountManager, ProcessingManager, _Clock, MagicMock]:
    clock, connector = _Clock(), MagicMock()
    am = AccountManager(connectors={EX: connector}, base_currencies={EX: "USDT"}, time=clock, read_only=read_only)
    return am, make_pm(_account_manager=am), clock, connector


def _order(cid: str, instrument: Instrument = BTC, status: OrderStatus = OrderStatus.SUBMITTED, vid=None) -> Order:
    return Order(
        client_order_id=cid,
        type=OrderType.LIMIT,
        instrument=instrument,
        quantity=1.0,
        side=OrderSide.BUY,
        time_in_force="gtc",
        status=status,
        venue_order_id=vid,
        price=100.0,
        submitted_at=T0,
        origin=OrderOrigin.FRAMEWORK,
    )


def _deal(cid: str | None, vid: str, at: np.datetime64, *, instrument: Instrument = BTC, historical: bool = False):
    deal = Deal(trade_id=f"{vid}-1", order_id=vid, time=at, amount=0.5, price=100.0, aggressive=False)
    return DealEvent(instrument=instrument, client_order_id=cid, venue_order_id=vid, deal=deal, historical=historical)


def _reject_unacked(am: AccountManager, pm: ProcessingManager, cid: str) -> None:
    # - the order went out, the venue's ack is late, and a status probe answered "not present"
    am.add_order(_order(cid))
    pm.process_event(
        OrderRejectedEvent(instrument=BTC, client_order_id=cid, reason="not present", cause=RejectCause.NOT_FOUND)
    )


def test_a_late_deal_of_an_evicted_rejected_order_reaches_the_strategy_once():
    am, pm, clock, _ = _setup()
    _reject_unacked(am, pm, "c1")
    clock.at(31)
    am.get_state(EX).prune_terminal_orders(clock.t, np.timedelta64(30, "s"))
    assert not am.get_state(EX).has_active_order("c1")

    late = _deal("c1", "V1", clock.at(35))
    pm.process_event(late)

    pm._strategy.on_execution.assert_called_once()
    assert pm._strategy.on_execution.call_args.args[1:] == (BTC, late.deal)
    pm._position_gathering.on_execution_report.assert_called_once()
    assert am.get_position(BTC).quantity == 0.5
    # - the strategy can tell the deal is its own: the order is found by the deal's venue id
    found = am.find_order_by_id("V1")
    assert found is not None and found.client_order_id == "c1" and found.origin is OrderOrigin.FRAMEWORK

    pm.process_event(_deal("c1", "V1", clock.t))  # the same trade again
    pm._strategy.on_execution.assert_called_once()
    assert am.get_position(BTC).quantity == 0.5


def test_a_late_deal_a_snapshot_already_counted_still_reaches_the_strategy():
    am, pm, clock, _ = _setup()
    _reject_unacked(am, pm, "c1")
    clock.at(31)
    state = am.get_state(EX)
    state.prune_terminal_orders(clock.t, np.timedelta64(30, "s"))
    # - a snapshot correction already moved the position by the fill
    state.set_position(BTC, Position(BTC, quantity=0.5, pos_average_price=100.0))
    state.mark_position_reconcile(BTC, T0 + np.timedelta64(40, "s"))

    pm.process_event(_deal("c1", "V1", clock.at(35)))

    pm._strategy.on_execution.assert_called_once()
    assert am.get_position(BTC).quantity == 0.5  # moved by 0


def test_a_recovered_deal_of_a_live_order_on_another_instrument_reaches_the_strategy_once():
    # A hist-deals fetch asked for BTC returns the account's recent fills, an ETH fill among them,
    # before that fill's live delta arrives. The ETH order is live, so the snapshot never covered it.
    am, pm, clock, _ = _setup()
    am.add_order(_order("c-eth", ETH, OrderStatus.ACCEPTED, vid="VE"))

    recovered = _deal("c-eth", "VE", clock.at(1), instrument=ETH, historical=True)
    pm.process_event(recovered)

    pm._strategy.on_execution.assert_called_once()
    assert pm._strategy.on_execution.call_args.args[1:] == (ETH, recovered.deal)
    pm._position_gathering.on_execution_report.assert_called_once()
    pm._logging.save_deals.assert_called_once()
    assert am.get_position(ETH).quantity == 0.5

    pm.process_event(_deal("c-eth", "VE", clock.at(2), instrument=ETH))  # its live delta
    pm._strategy.on_execution.assert_called_once()
    pm._position_gathering.on_execution_report.assert_called_once()
    assert am.get_position(ETH).quantity == 0.5


def test_a_snapshot_listing_a_rejected_order_open_cancels_it_and_its_fill_still_books():
    am, pm, clock, connector = _setup()
    _reject_unacked(am, pm, "c1")

    venue_view = _order("c1", status=OrderStatus.ACCEPTED, vid="V1")
    venue_view.last_update_time = T0
    snap = AccountSnapshot(exchange=EX, as_of=clock.at(10), open_orders=[venue_view], positions=[], balances=[])
    pm.process_event(AccountSnapshotEvent(instrument=None, snapshot=snap))

    connector.cancel_order.assert_called_once_with(venue_view)
    assert am.get_order("c1").status is OrderStatus.REJECTED  # our verdict stands

    # - the venue's answer to the cancel changes nothing locally; a fill that beat it still books
    pm.process_event(OrderCanceledEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1"))
    pm._strategy.on_order.assert_called_once()  # only the reject
    pm.process_event(_deal("c1", "V1", clock.at(40)))
    pm._strategy.on_execution.assert_called_once()
    assert am.get_position(BTC).quantity == 0.5


def _evict(am: AccountManager, clock: _Clock) -> None:
    clock.at(31)
    am.get_state(EX).prune_terminal_orders(clock.t, np.timedelta64(30, "s"))


def _full_snapshot_listing(venue_view: Order, at: np.datetime64) -> AccountSnapshotEvent:
    return AccountSnapshotEvent(
        instrument=None,
        snapshot=AccountSnapshot(exchange=EX, as_of=at, open_orders=[venue_view], positions=[], balances=[]),
    )


def test_a_rejected_order_evicted_before_the_snapshot_listing_it_open_is_cancelled_not_recovered():
    am, pm, clock, connector = _setup()
    _reject_unacked(am, pm, "c1")
    _evict(am, clock)

    venue_view = _order("c1", status=OrderStatus.ACCEPTED, vid="V1")
    venue_view.last_update_time = T0
    pm.process_event(_full_snapshot_listing(venue_view, clock.at(60)))

    connector.cancel_order.assert_called_once_with(venue_view)
    assert not am.get_state(EX).has_active_order("c1")  # not brought back as a recovered order
    assert am.get_order("c1").status is OrderStatus.REJECTED


@pytest.mark.parametrize("fill_at, evicted", [(58, True), (4, False)], ids=["evicted", "retained"])
def test_a_late_fill_just_before_the_snapshot_does_not_defer_the_cancel(fill_at, evicted):
    # - the order is filling at the venue: grace runs from our verdict, not from its latest fill
    am, pm, clock, connector = _setup()
    _reject_unacked(am, pm, "c1")
    if evicted:
        _evict(am, clock)
    pm.process_event(_deal("c1", "V1", clock.at(fill_at)))
    pm._strategy.on_execution.assert_called_once()

    venue_view = _order("c1", status=OrderStatus.ACCEPTED, vid="V1")
    venue_view.last_update_time = clock.t
    pm.process_event(_full_snapshot_listing(venue_view, clock.at(fill_at + 2)))

    connector.cancel_order.assert_called_once_with(venue_view)


def test_a_read_only_manager_never_cancels_an_order_the_venue_lists_open():
    am, pm, clock, connector = _setup(read_only=True)
    _reject_unacked(am, pm, "c1")

    venue_view = _order("c1", status=OrderStatus.ACCEPTED, vid="V1")
    venue_view.last_update_time = T0
    pm.process_event(_full_snapshot_listing(venue_view, clock.at(10)))

    connector.cancel_order.assert_not_called()


def test_a_recovered_deal_by_venue_id_alone_is_attributed_to_the_evicted_order():
    # Recovered deals on some venues carry only the venue order id.
    am, pm, clock, _ = _setup()
    am.add_order(_order("c1"))
    pm.process_event(OrderAcceptedEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1", accepted_at=T0))
    pm.process_event(OrderCanceledEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1"))
    _evict(am, clock)

    pm.process_event(_deal(None, "V1", clock.at(35), historical=True))

    pm._strategy.on_execution.assert_called_once()
    assert am.get_position(BTC).quantity == 0.5
    found = am.find_order_by_id("V1")
    assert found is not None and found.client_order_id == "c1" and found.origin is OrderOrigin.FRAMEWORK
    assert am.get_state(EX).get_orders() == {}  # no external order made up for it


def test_a_recovered_deal_and_the_live_fill_report_of_the_same_trade_reach_the_strategy_once():
    # The ack is late, so the recovered deal (venue id only) books under an external order; the live
    # report then carries the same trade under our cid.
    am, pm, clock, _ = _setup()
    am.add_order(_order("c1"))
    deal = Deal(trade_id="V1-1", order_id="V1", time=clock.at(1), amount=1.0, price=100.0, aggressive=False)
    pm.process_event(DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=deal, historical=True))
    pm._strategy.on_execution.assert_called_once()

    pm.process_event(
        OrderFilledEvent(
            instrument=BTC,
            client_order_id="c1",
            venue_order_id="V1",
            fill=deal,
            venue_filled_quantity=1.0,
            venue_avg_price=100.0,
        )
    )

    pm._strategy.on_execution.assert_called_once()
    pm._position_gathering.on_execution_report.assert_called_once()
    assert am.get_position(BTC).quantity == 1.0
    assert am.get_order("c1").status is OrderStatus.FILLED
