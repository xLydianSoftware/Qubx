"""Reducer acceptance tests ported from PR #302's reducer_test.py.

Adapted to this branch's API: events live in qubx.core.events (no timestamp field on
ChannelMessage, instrument is an explicit kwarg), Order/event fields are
client_order_id/venue_order_id, state mutators are unprefixed, and reducer.apply takes
a kw-only snapshot_grace (threaded once via the local apply wrapper below).
"""

from typing import TypeVar

import numpy as np
import pytest

from qubx.core.account_manager import reducer
from qubx.core.account_manager.state import AccountState
from qubx.core.basics import (
    Balance,
    Deal,
    Instrument,
    MarketType,
    Order,
    OrderChange,
    OrderOrigin,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from qubx.core.events import (
    BalanceUpdateEvent,
    DealEvent,
    FundingPaymentEvent,
    OrderAcceptedEvent,
    OrderCanceledEvent,
    OrderCancelRejectedEvent,
    OrderExpiredEvent,
    OrderFilledEvent,
    OrderLostEvent,
    OrderPartiallyFilledEvent,
    OrderRejectedEvent,
    OrderUpdatedEvent,
    OrderUpdateRejectedEvent,
)
from qubx.core.lookups import lookup

_BOOKED_AT = np.datetime64("2026-08-28T00:00:00", "ns")

T0 = np.datetime64("2026-05-28T00:00:00", "ns")
T1 = np.datetime64("2026-05-28T00:01:00", "ns")

_T = TypeVar("_T")


def _present(value: _T | None) -> _T:
    assert value is not None
    return value


def apply(state: AccountState, event, now: np.datetime64) -> reducer.ApplyResult:
    return reducer.apply(state, event, now)


_btc = lookup.find_symbol("BINANCE.UM", "BTCUSDT")
assert _btc is not None
BTC: Instrument = _btc


def _state() -> AccountState:
    return AccountState("binance", "USDT")


def _fill(trade_id: str = "t1", amount: float = 0.5, price: float = 100.0) -> Deal:
    return Deal(trade_id=trade_id, order_id="v1", time=T0, amount=amount, price=price, aggressive=True)


def _order(
    state: AccountState,
    cid: str = "c1",
    status: OrderStatus = OrderStatus.SUBMITTED,
    venue_id=None,
    side: OrderSide = OrderSide.BUY,
) -> Order:
    order = Order(
        client_order_id=cid,
        type=OrderType.LIMIT,
        instrument=BTC,
        quantity=1.0,
        side=side,
        time_in_force="gtc",
        status=status,
        venue_order_id=venue_id,
        price=100.0,
        last_update_time=T0 if status.is_terminal else None,
        origin=OrderOrigin.FRAMEWORK,
    )
    state.add_order(order)
    return order


def test_accept_transitions_and_sets_venue_id():
    state = _state()
    _order(state)
    r = apply(state, OrderAcceptedEvent(instrument=None, client_order_id="c1", venue_order_id="V1", accepted_at=T0), T1)
    assert r.order is not None
    assert r.order.status is OrderStatus.ACCEPTED
    assert r.order.venue_order_id == "V1"
    assert r.order.last_update_time == T1
    assert r.order_change is OrderChange.ACCEPTED
    assert r.deal is None and r.position is None


def test_accept_on_terminal_is_noop():
    state = _state()
    _order(state, status=OrderStatus.FILLED)
    r = apply(state, OrderAcceptedEvent(instrument=None, client_order_id="c1", accepted_at=T0), T1)
    assert r.order is None


def test_accept_unknown_order_is_noop():
    r = apply(_state(), OrderAcceptedEvent(instrument=None, client_order_id="nope", accepted_at=T0), T1)
    assert r.order is None


def test_cancel_transitions_to_terminal():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1"), T1)
    assert r.order is not None and r.order.status is OrderStatus.CANCELED
    assert r.order_change is OrderChange.CANCELED


def test_cancel_on_terminal_is_noop():
    state = _state()
    _order(state, status=OrderStatus.FILLED)
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1"), T1)
    assert r.order is None


def test_lost_transitions_to_terminal():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderLostEvent(instrument=None, client_order_id="c1", reason="give-up"), T1)
    assert r.order is not None and r.order.status is OrderStatus.LOST
    assert r.order_change is OrderChange.LOST


def test_lost_on_terminal_is_noop():
    state = _state()
    _order(state, status=OrderStatus.FILLED)
    r = apply(state, OrderLostEvent(instrument=None, client_order_id="c1", reason="give-up"), T1)
    assert r.order is None


def test_cancel_with_matching_venue_id_transitions_to_terminal():
    # A real cancel (the event's venue id == the order's current id) still cancels.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="B")
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1", venue_order_id="B"), T1)
    assert r.order is not None and r.order.status is OrderStatus.CANCELED


def test_cancel_of_superseded_oid_after_modify_is_ignored():
    # A cancel-and-replace modify (HL): the modify cancels the OLD oid A but emits its CANCELED
    # carrying the SAME cloid as the now-live replacement, which already moved to a NEW oid B.
    # Resolving by cloid would cancel the live order — the reducer must ignore a CANCELED whose
    # venue id is not the order's current one.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="A")
    # the modify's WS open(B) lands the order at the new oid (same cloid)
    apply(state, OrderAcceptedEvent(instrument=None, client_order_id="c1", venue_order_id="B", accepted_at=T0), T1)
    assert state.get_order("c1").venue_order_id == "B"
    # the modify's stale CANCELED for the OLD oid A must NOT cancel the live order
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1", venue_order_id="A"), T1)
    assert r.order is None  # ignored — empty ApplyResult
    assert state.get_order("c1").status is OrderStatus.ACCEPTED  # the live order survives


def test_cancel_without_venue_id_cancels_by_cloid():
    # A pre-ack cancel (no venue id on the event) still resolves by cloid and cancels — the
    # superseded-oid guard only fires when the event carries a (differing) venue id.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="A")
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1"), T1)
    assert r.order is not None and r.order.status is OrderStatus.CANCELED


def test_expire_transitions_to_terminal():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderExpiredEvent(instrument=None, client_order_id="c1"), T1)
    assert r.order is not None and r.order.status is OrderStatus.EXPIRED
    assert r.order_change is OrderChange.EXPIRED


def test_reject_transitions_and_records_reason():
    state = _state()
    _order(state)
    r = apply(state, OrderRejectedEvent(instrument=None, client_order_id="c1", reason="insufficient margin"), T1)
    assert r.order is not None
    assert r.order.status is OrderStatus.REJECTED
    assert r.order.rejected_reason == "insufficient margin"
    assert r.order_change is OrderChange.REJECTED


def test_reject_unknown_order_is_noop():
    r = apply(_state(), OrderRejectedEvent(instrument=None, client_order_id="nope", reason="x"), T1)
    assert r.order is None


def test_reject_resolves_by_venue_id():
    # client_order_id=None: venue-only addressing — the event resolves via the venue index.
    state = _state()
    _order(state, cid="c1", status=OrderStatus.ACCEPTED, venue_id="V1")
    r = apply(state, OrderRejectedEvent(instrument=None, client_order_id=None, venue_order_id="V1", reason="x"), T1)
    assert r.order is not None and r.order.client_order_id == "c1"
    assert r.order.status is OrderStatus.REJECTED


def test_fill_with_embedded_deal():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.5)), T1)
    assert r.order is not None and r.order.status is OrderStatus.FILLED
    assert r.order_change is OrderChange.FILLED
    assert _present(r.deal).trade_id == "t1"
    assert r.order.filled_quantity == 0.5


def test_fill_without_deal_split_stream():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="c1"), T1)
    assert r.order is not None and r.order.status is OrderStatus.FILLED
    assert r.deal is None
    assert r.order.filled_quantity == 0.0  # deal arrives separately via DealEvent


def test_fill_duplicate_deal_not_double_counted():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    f = _fill("t1", 0.5)
    state.apply_fill("c1", f, T0)  # already applied (e.g. earlier DealEvent)
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=f), T1)
    assert r.order is not None and r.order.status is OrderStatus.FILLED
    assert r.deal is None  # deduped -> no on_execution
    assert r.order.filled_quantity == 0.5


def test_partial_fill_first_transitions():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.3)), T1)
    assert r.order is not None and r.order.status is OrderStatus.PARTIALLY_FILLED
    assert r.order_change is OrderChange.PARTIALLY_FILLED
    assert _present(r.deal).trade_id == "t1"
    assert r.order.filled_quantity == 0.3


def test_partial_fill_before_accept():
    state = _state()
    _order(state, status=OrderStatus.SUBMITTED)
    r = apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.3)), T1)
    assert r.order is not None and r.order.status is OrderStatus.PARTIALLY_FILLED


def test_subsequent_partial_fill_is_execution_only():
    state = _state()
    _order(state, status=OrderStatus.PARTIALLY_FILLED)
    r = apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t2", 0.2)), T1)
    assert r.order is None  # no status transition
    assert _present(r.deal).trade_id == "t2"


def test_partial_fill_while_pending_is_execution_only():
    state = _state()
    _order(state, status=OrderStatus.PENDING_CANCEL)
    r = apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.2)), T1)
    assert r.order is None  # pending status not disturbed
    assert _present(r.deal).trade_id == "t1"
    assert _present(state.get_active_order("c1")).status is OrderStatus.PENDING_CANCEL


def test_deal_event_applies_and_reports_execution_only():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, DealEvent(instrument=None, client_order_id="c1", deal=_fill("t1", 0.4)), T1)
    assert r.order is None  # deal event never changes status
    assert _present(r.deal).trade_id == "t1"
    assert _present(state.get_active_order("c1")).filled_quantity == 0.4


def test_deal_event_with_no_cid_resolves_by_venue_id():
    # Split-stream trade arriving before the connector's cid index is seeded: cid=None,
    # venue id present — resolves via the venue index, never materializes an external.
    state = _state()
    _order(state, cid="c1", status=OrderStatus.ACCEPTED, venue_id="V1")
    r = apply(state, DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=_fill("t1", 0.4)), T1)
    assert _present(r.deal).trade_id == "t1"
    assert _present(state.get_active_order("c1")).filled_quantity == 0.4
    assert state.get_order("ext:V1") is None


def test_deal_event_duplicate_is_noop():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    f = _fill("t1", 0.4)
    apply(state, DealEvent(instrument=None, client_order_id="c1", deal=f), T1)
    r = apply(state, DealEvent(instrument=None, client_order_id="c1", deal=f), T1)
    assert r.order is None and r.deal is None


def test_dedup_across_deal_and_order_stream():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    f = _fill("t1", 0.5)
    r1 = apply(state, DealEvent(instrument=None, client_order_id="c1", deal=f), T1)
    assert _present(r1.deal).trade_id == "t1"
    r2 = apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=f), T1)
    assert r2.order is not None and r2.order.status is OrderStatus.FILLED
    assert r2.deal is None  # already applied via DealEvent
    assert r2.order.filled_quantity == 0.5


# --------------------------------------------------------------------------- #
# F26 — venue balance pushes
# --------------------------------------------------------------------------- #


def _total_push(total: float, currency: str = "USDT") -> Balance:
    # futures pushes carry no free/locked split — total only (NaN split by contract)
    return Balance(exchange="binance", currency=currency, free=np.nan, locked=np.nan, total=total)


def test_balance_push_applies_absolutely_preserving_locked():
    state = _state()
    state.update_balance("USDT", Balance(exchange="binance", currency="USDT", free=80.0, locked=20.0, total=100.0))
    r = apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(150.0), as_of=T1), T1)
    bal = _present(state.get_balance("USDT"))
    assert r.balance is bal  # internal visibility only — fires NO strategy callback
    assert (bal.total, bal.free, bal.locked) == (150.0, 130.0, 20.0)


def test_balance_push_stale_ratchet_returns_empty():
    state = _state()
    apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(150.0), as_of=T1), T1)
    r = apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(90.0), as_of=T0), T1)
    assert r.is_empty()
    assert _present(state.get_balance("USDT")).total == 150.0


def test_deal_covered_by_balance_push_books_position_but_skips_cash_leg():
    # A balance push at/after the deal's venue time already carries the deal's cash
    # effect: position/r_pnl still book, the settle adjust_balance leg is skipped —
    # correct under both [deal, push] and [push, deal] orderings.
    state = _state()
    _order(state, cid="c1", status=OrderStatus.ACCEPTED)
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.5, 50_000.0)), T0)
    apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(1010.0), as_of=T1), T1)
    # closing deal at T0 (<= push as_of T1): pnl +12, fee 2 — already in the pushed total
    closing = Deal(trade_id="t2", order_id="v2", time=T0, amount=-0.5, price=50_024.0, aggressive=True, fee_amount=2.0)
    _order(state, cid="c2", status=OrderStatus.ACCEPTED)
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="c2", fill=closing), T1)
    pos = _present(r.position)
    assert pos.quantity == 0.0
    assert pos.r_pnl == 12.0
    assert _present(state.get_balance("USDT")).total == 1010.0  # the push figure stands


def test_deal_not_covered_by_older_push_still_adjusts_balance():
    state = _state()
    apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(1000.0), as_of=T0), T0)
    _order(state, status=OrderStatus.ACCEPTED)
    deal = Deal(trade_id="t1", order_id="v1", time=T1, amount=0.5, price=50_000.0, aggressive=True, fee_amount=2.0)
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=deal), T1)
    assert _present(state.get_balance("USDT")).total == 998.0  # 1000 - fee


def test_spot_deal_legs_covered_independently():
    # Spot books two legs (quote debit, base credit); each is guarded against its OWN
    # currency's push as_of.
    spot = Instrument(
        symbol="ETHUSDT",
        market_type=MarketType.SPOT,
        exchange="binance",
        base="ETH",
        quote="USDT",
        settle="USDT",
        exchange_symbol="ETHUSDT",
        tick_size=0.01,
        lot_size=0.001,
        min_size=0.001,
        contract_size=1.0,
    )
    state = _state()
    _seed_usdt(state, 1000.0)
    apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(900.0), as_of=T1), T1)
    deal = Deal(trade_id="t1", order_id="v1", time=T0, amount=0.1, price=1_000.0, aggressive=True)
    apply(state, OrderFilledEvent(instrument=spot, client_order_id="x", venue_order_id="E1", fill=deal), T1)
    assert _present(state.get_balance("USDT")).total == 900.0  # quote leg covered by the push
    assert _present(state.get_balance("ETH")).total == 0.1  # base leg uncovered -> still credited


def test_funding_books_amount_to_position_and_balance():
    state = _state()
    pos = Position(BTC, quantity=1.0, pos_average_price=50_000.0)
    state.set_position(BTC, pos)
    _seed_usdt(state, 1000.0)
    r = apply(state, FundingPaymentEvent(instrument=BTC, time=T1, amount=-7.25), T1)
    assert r.position is pos
    assert abs(pos.cumulative_funding - (-7.25)) < 1e-9
    assert abs(pos.r_pnl - (-7.25)) < 1e-9
    assert pos.last_funding_time == T1
    # attribution only — never cash (live wallets are venue-synced; sim debits in the sim AM)
    assert _present(state.get_balance("USDT")).total == 1000.0


def test_funding_duplicate_delivery_dedups_to_one():
    # same settle time delivered twice (WS + REST sweep) books once
    state = _state()
    pos = Position(BTC, quantity=1.0, pos_average_price=50_000.0)
    state.set_position(BTC, pos)
    apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-3.0), T1)
    r = apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-3.0), T1)
    assert r.position is None
    assert abs(pos.cumulative_funding - (-3.0)) < 1e-9


def test_funding_books_on_flat_position():
    # a settlement on a since-closed position is account truth: books despite qty=0
    state = _state()
    pos = Position(BTC)
    state.set_position(BTC, pos)
    _seed_usdt(state, 1000.0)
    r = apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-2.0), T1)
    assert r.position is pos
    assert abs(pos.cumulative_funding - (-2.0)) < 1e-9
    assert _present(state.get_balance("USDT")).total == 1000.0  # attribution only, no cash


def test_funding_without_position_record_skips():
    # no position record at all -> nothing books, and the bucket is NOT consumed
    state = _state()
    _seed_usdt(state, 1000.0)
    r = apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-2.0), T1)
    assert r.is_empty()
    assert _present(state.get_balance("USDT")).total == 1000.0
    # once a record exists, a re-delivery books (the earlier skip didn't burn the bucket)
    state.set_position(BTC, Position(BTC))
    r2 = apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-2.0), T1)
    assert r2.position is not None


def test_funding_never_touches_balances_around_pushes():
    # the wallet is owned by venue pushes/snapshots: a funding event books attribution only,
    # never cash — whatever the last FUNDING_FEE push set stands, before or after booking
    state = _state()
    pos = Position(BTC, quantity=1.0, pos_average_price=50_000.0)
    state.set_position(BTC, pos)
    _seed_usdt(state, 1000.0)
    apply(state, BalanceUpdateEvent(instrument=None, balance=_total_push(992.5), as_of=T1, reason="FUNDING_FEE"), T1)
    apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-7.5), T1)
    assert abs(pos.cumulative_funding - (-7.5)) < 1e-9  # funding still books on the position
    assert _present(state.get_balance("USDT")).total == 992.5  # the push figure stands untouched


def test_funding_dedup_drop_logged():
    from qubx import logger

    state = _state()
    pos = Position(BTC, quantity=1.0, pos_average_price=50_000.0)
    state.set_position(BTC, pos)
    apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-5.0), T1)

    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(m), level="DEBUG")
    try:
        apply(state, FundingPaymentEvent(instrument=BTC, time=T0, amount=-5.0), T1)
    finally:
        logger.remove(sink_id)

    assert any("dedup drop" in m and "BTCUSDT" in m for m in messages)


# --------------------------------------------------------------------------- #
# 4.3 — deal -> position / balance ledger
# --------------------------------------------------------------------------- #


def _seed_usdt(state: AccountState, amount: float = 1000.0) -> None:
    state.update_balance("USDT", Balance(exchange="binance", currency="USDT", free=amount, locked=0.0, total=amount))


def test_fill_books_position_and_sets_result_position():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.5, 50_000.0)), T1)
    assert r.position is not None
    assert r.position.quantity == 0.5
    assert _present(state.get_position(BTC)).quantity == 0.5


def test_partial_fills_accumulate_position():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.3, 50_000.0)), T1)
    apply(state, OrderPartiallyFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t2", 0.2, 50_000.0)), T1)
    assert _present(state.get_position(BTC)).quantity == 0.5


def test_duplicate_deal_not_double_booked():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    f = _fill("t1", 0.5, 50_000.0)
    apply(state, DealEvent(instrument=None, client_order_id="c1", deal=f), T1)
    r = apply(state, DealEvent(instrument=None, client_order_id="c1", deal=f), T1)
    assert r.position is None  # deduped -> no second booking
    assert _present(state.get_position(BTC)).quantity == 0.5


def test_deal_event_books_position():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, DealEvent(instrument=None, client_order_id="c1", deal=_fill("t1", 0.4, 50_000.0)), T1)
    assert r.position is not None and r.position.quantity == 0.4


def test_deal_at_or_before_position_reconcile_watermark_books_pnl_only():
    # situation II: snapshot owns the size up to a venue watermark. A deal at/under it is booked
    # r_pnl-ONLY — size is NOT moved (snapshot already has it). A deal after the watermark is a
    # genuinely-new execution and books fully.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    state.set_position(BTC, Position(BTC, quantity=0.5, pos_average_price=50_000.0))
    state.mark_position_reconcile(BTC, T1)  # snapshot accounted everything up to T1

    # a same-side (opening) deal under the watermark: realizes nothing, must not move size
    stale = Deal(trade_id="t_old", order_id="v1", time=T0, amount=0.5, price=50_000.0, aggressive=True)  # T0 < T1
    r = apply(state, DealEvent(instrument=BTC, client_order_id="c1", deal=stale), T1)
    assert r.deal is not None  # recorded for the ledger (logs + dedup)
    assert _present(state.get_position(BTC)).quantity == 0.5  # size NOT moved (snapshot owns it)
    assert _present(state.get_position(BTC)).r_pnl == 0.0  # opening deal realizes nothing

    # a deal AFTER the watermark is a genuinely-new execution -> books fully
    T2 = T1 + np.timedelta64(60, "s")
    fresh = Deal(trade_id="t_new", order_id="v1", time=T2, amount=0.3, price=50_000.0, aggressive=True)
    r2 = apply(state, DealEvent(instrument=BTC, client_order_id="c1", deal=fresh), T2)
    assert r2.position is not None
    assert _present(state.get_position(BTC)).quantity == 0.8


def test_recovered_closing_deal_under_watermark_realizes_rpnl_only():
    # situation II: snapshot owns size + balance; a recovered close (venue ts <= watermark) is booked
    # r_pnl-ONLY — realized PnL lands on the position, but size and balance are untouched (no
    # double-move, no double-count).
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    # post-snapshot local position: LONG 0.003 @ 59_000 (snapshot already shrank it from 0.005)
    state.set_position(BTC, Position(BTC, quantity=0.003, pos_average_price=59_000.0))
    state.update_balance("USDT", Balance(exchange="binance", currency="USDT", free=100.0, total=100.0))
    state.mark_position_reconcile(BTC, T1)  # snapshot accounted the size up to T1

    # the missed closing SELL 0.002 @ 59_500 (realizes +1.0); venue time T0 <= watermark T1
    closing = Deal(trade_id="hist1", order_id="v1", time=T0, amount=-0.002, price=59_500.0, aggressive=True)
    r = apply(state, DealEvent(instrument=BTC, client_order_id="c1", deal=closing), T1)

    pos = _present(state.get_position(BTC))
    assert r.deal is not None  # recorded for the ledger + dedup
    assert r.position is not None  # position returned — r_pnl was realized
    assert pos.quantity == 0.003  # size unchanged (snapshot owns it; NOT driven to 0.001)
    assert pos.r_pnl == 1.0  # 0.002 * (59_500 - 59_000) realized from the recovered close
    assert state.get_balance("USDT").total == 100.0  # balance untouched (snapshot reconciled it)


def test_historical_deal_for_untracked_order_materializes_terminal_not_phantom():
    # situation II: a RequestHistDeals recovery deal arrives for an order we never tracked
    # (already completed; restore was off). It must NOT create an ACCEPTED phantom that the
    # next snapshot chases as a missing open order (status-fetch loop). Record it as a
    # TERMINAL FILLED external order (audit) and realize-only against the snapshot-owned position.
    state = _state()
    state.set_position(BTC, Position(BTC, quantity=0.001, pos_average_price=60_055.0))
    state.mark_position_reconcile(BTC, T1)  # snapshot owns the size up to T1
    deal = Deal(trade_id="h1", order_id="V-DONE", time=T0, amount=0.001, price=60_055.0, aggressive=True)
    r = apply(
        state,
        DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V-DONE", deal=deal, historical=True),
        T1,
    )

    o = state.get_order_by_venue_id("V-DONE")
    assert o is not None
    assert o.status is OrderStatus.FILLED  # terminal audit record, NOT an ACCEPTED phantom
    assert o.origin is OrderOrigin.EXTERNAL
    assert r.deal is not None  # recorded for the ledger
    assert _present(state.get_position(BTC)).quantity == 0.001  # snapshot owns size; realize-only


def test_live_deal_for_untracked_order_still_materializes_accepted_external():
    # Non-historical (live split-stream) deal on an unknown order keeps the old behavior:
    # materialize an ACCEPTED external order (it exists at the venue).
    state = _state()
    deal = Deal(trade_id="d1", order_id="V-LIVE", time=T0, amount=0.001, price=60_000.0, aggressive=True)
    apply(state, DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V-LIVE", deal=deal), T1)
    o = state.get_order_by_venue_id("V-LIVE")
    assert o is not None and o.status is OrderStatus.ACCEPTED and o.origin is OrderOrigin.EXTERNAL


def test_futures_fee_debits_settle_balance():
    state = _state()
    _seed_usdt(state, 1000.0)
    _order(state, status=OrderStatus.ACCEPTED)
    deal = Deal(trade_id="t1", order_id="v1", time=T0, amount=0.5, price=50_000.0, aggressive=True, fee_amount=2.0)
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=deal), T1)
    # futures: settle (USDT) += realized_pnl - fee = 0 - 2
    assert _present(state.get_balance("USDT")).total == 998.0


def test_closing_fill_clears_venue_reported_margins():
    # Venues report margins for OPEN positions only, so a value a snapshot stamped on the
    # position (set_external_*_margin) has no refresh path once the deal ledger books the size
    # to zero. The closing fill itself must drop it — otherwise total_maint_margin() and
    # margin_ratio() keep reporting a maintenance requirement with no position behind it.
    state = _state()
    _seed_usdt(state, 1000.0)
    _order(state, status=OrderStatus.ACCEPTED)
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill("t1", 0.5, 50_000.0)), T1)

    pos = _present(state.get_position(BTC))
    pos.set_external_maint_margin(107.40)  # as reconcile_position_from_snapshot does
    pos.set_external_initial_margin(268.5)
    assert state.total_maint_margin() == 107.40
    assert state.margin_ratio() < 100.0

    _order(state, cid="c2", status=OrderStatus.ACCEPTED, side=OrderSide.SELL)
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c2", fill=_fill("t2", -0.5, 51_000.0)), T1)

    assert pos.quantity == 0.0
    assert state.total_maint_margin() == 0.0
    assert state.total_initial_margin() == 0.0
    assert state.margin_ratio() == 100.0


# --------------------------------------------------------------------------- #
# 4.4 — update / cancel-rejected / update-rejected
# --------------------------------------------------------------------------- #


def test_update_applies_params_and_confirms_pending_update():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)  # captures pre_pending=ACCEPTED
    r = apply(state, OrderUpdatedEvent(instrument=None, client_order_id="c1", new_price=110.0, new_quantity=2.0), T1)
    assert r.order is not None
    assert r.order.status is OrderStatus.ACCEPTED  # reverted to pre-pending
    assert r.order.price == 110.0 and r.order.quantity == 2.0
    assert r.order_change is OrderChange.UPDATED
    assert state.get_pre_pending("c1") is None  # cleared on leaving pending


def test_update_confirms_back_to_partially_filled():
    state = _state()
    _order(state, status=OrderStatus.PARTIALLY_FILLED)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)  # pre_pending = PARTIALLY_FILLED
    r = apply(state, OrderUpdatedEvent(instrument=None, client_order_id="c1", new_price=110.0, new_quantity=None), T1)
    assert r.order is not None and r.order.status is OrderStatus.PARTIALLY_FILLED


def test_update_on_non_pending_applies_params_without_status_change():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    r = apply(state, OrderUpdatedEvent(instrument=None, client_order_id="c1", new_price=120.0, new_quantity=None), T1)
    assert r.order is not None
    assert r.order.status is OrderStatus.ACCEPTED  # unchanged
    assert r.order.price == 120.0
    assert r.order_change is OrderChange.UPDATED  # fires on_order despite no status change


def test_cancel_rejected_reverts_to_pre_pending():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    state.transition_order("c1", OrderStatus.PENDING_CANCEL, T0)
    r = apply(state, OrderCancelRejectedEvent(instrument=None, client_order_id="c1", reason="too late"), T1)
    assert r.order is not None and r.order.status is OrderStatus.ACCEPTED
    assert r.order_change is OrderChange.CANCEL_REJECTED


def test_cancel_rejected_does_not_advance_last_update_time():
    # The venue refusing our cancel says nothing new about the order; stamping `now` here is
    # what starved the Differ's grace gate for 20h in prod (2026-09-19).
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    _present(state.get_order("c1")).last_update_time = T0
    state.transition_order("c1", OrderStatus.PENDING_CANCEL, T0, venue_state=False)
    r = apply(state, OrderCancelRejectedEvent(instrument=None, client_order_id="c1", reason="gone"), T1)
    assert r.order is not None and r.order.status is OrderStatus.ACCEPTED
    assert r.order.last_update_time == T0


def test_update_rejected_does_not_advance_last_update_time():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    _present(state.get_order("c1")).last_update_time = T0
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0, venue_state=False)
    r = apply(state, OrderUpdateRejectedEvent(instrument=None, client_order_id="c1", reason="gone"), T1)
    assert r.order is not None and r.order.status is OrderStatus.ACCEPTED
    assert r.order.last_update_time == T0


def test_cancel_rejected_wrong_state_is_noop():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)  # not PENDING_CANCEL
    r = apply(state, OrderCancelRejectedEvent(instrument=None, client_order_id="c1", reason="x"), T1)
    assert r.order is None


def test_update_rejected_reverts_to_pre_pending():
    state = _state()
    _order(state, status=OrderStatus.PARTIALLY_FILLED)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)
    r = apply(state, OrderUpdateRejectedEvent(instrument=None, client_order_id="c1", reason="x"), T1)
    assert r.order is not None and r.order.status is OrderStatus.PARTIALLY_FILLED
    assert r.order_change is OrderChange.UPDATE_REJECTED


def test_update_rejected_then_canceled_lands_terminal():
    # The simulated connector's failed cancel+recreate emits UpdateRejected then Canceled
    # (the original is gone at the venue): the order must converge to terminal CANCELED,
    # not strand at the reverted pre-pending status.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="V1")
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)
    r = apply(state, OrderUpdateRejectedEvent(instrument=None, client_order_id="c1", reason="would trigger"), T1)
    assert r.order is not None and r.order.status is OrderStatus.ACCEPTED
    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1", venue_order_id="V1"), T1)
    assert r.order is not None and r.order.status is OrderStatus.CANCELED
    assert r.order_change is OrderChange.CANCELED
    assert _present(state.get_active_order("c1")).status.is_terminal  # later cancels no-op on terminal


def test_accept_during_pending_update_preserves_marker():
    # The ccxt connector emits ACCEPTED twice by design (REST ack + WS ack): a duplicate
    # accept racing a pending update must not wipe PENDING_UPDATE, so the venue's later
    # verdict (here a rejection) still reverts via the preserved pre-pending capture.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="V1")
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)
    r = apply(state, OrderAcceptedEvent(instrument=None, client_order_id="c1", venue_order_id="V1", accepted_at=T0), T1)
    assert r.order is None  # suppressed — no callback fires
    assert _present(state.get_active_order("c1")).status is OrderStatus.PENDING_UPDATE
    r = apply(state, OrderUpdateRejectedEvent(instrument=None, client_order_id="c1", reason="below filled"), T1)
    assert r.order is not None and r.order.status is OrderStatus.ACCEPTED
    assert r.order_change is OrderChange.UPDATE_REJECTED


def test_update_ack_total_below_filled_clamps_remaining_at_zero():
    # ACE 2026-08-05 regression class: an ack whose total is below cumulative fills
    # must never make remaining (= quantity - filled) negative. Clamp to filled and
    # let the snapshot/status refetch reconcile.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)  # quantity=1.0
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill(amount=0.6)), T0)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)

    r = apply(state, OrderUpdatedEvent(instrument=None, client_order_id="c1", new_price=None, new_quantity=0.4), T1)

    o = r.order
    assert o is not None
    assert o.filled_quantity == 0.6
    assert o.quantity == 0.6  # clamped to filled, not 0.4
    assert o.quantity - o.filled_quantity == 0.0  # remaining never negative


def test_update_ack_total_above_filled_applies_verbatim():
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)  # quantity=1.0
    apply(state, OrderFilledEvent(instrument=None, client_order_id="c1", fill=_fill(amount=0.6)), T0)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)

    r = apply(state, OrderUpdatedEvent(instrument=None, client_order_id="c1", new_price=None, new_quantity=2.0), T1)

    o = r.order
    assert o is not None
    assert o.quantity == 2.0
    assert o.quantity - o.filled_quantity == pytest.approx(1.4)


def test_canceled_during_pending_update_terminalizes_and_clears_pre_pending():
    # Binance/Gate amend with total <= executedQty silently cancels the order; the
    # connector surfaces that as OrderCanceledEvent while we sit in PENDING_UPDATE.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED)
    state.transition_order("c1", OrderStatus.PENDING_UPDATE, T0)

    r = apply(state, OrderCanceledEvent(instrument=None, client_order_id="c1"), T1)

    assert r.order is not None
    assert r.order.status is OrderStatus.CANCELED
    assert state.get_pre_pending("c1") is None


# --------------------------------------------------------------------------- #
# 4.5 — external-order materialization
# --------------------------------------------------------------------------- #


def test_external_fill_materializes_books_and_fires_all():
    state = _state()
    _seed_usdt(state, 1000.0)
    # order unknown to us -> external
    r = apply(
        state,
        OrderFilledEvent(instrument=BTC, client_order_id="x", venue_order_id="EXT1", fill=_fill("t1", 0.5, 50_000.0)),
        T1,
    )
    assert r.order is not None
    assert r.order.origin is OrderOrigin.EXTERNAL
    assert r.order.client_order_id == "x"
    assert r.order.status is OrderStatus.FILLED
    assert r.deal is not None
    assert r.position is not None and r.position.quantity == 0.5


def test_materialize_skipped_without_instrument():
    state = _state()
    r = apply(state, OrderFilledEvent(instrument=None, client_order_id="x", venue_order_id="EXT1", fill=_fill()), T1)
    assert r.order is None and r.deal is None and r.position is None


def test_external_order_resolves_same_on_second_event():
    state = _state()
    apply(state, DealEvent(instrument=BTC, client_order_id="x", venue_order_id="EXT1", deal=_fill("t1", 0.3)), T1)
    apply(state, DealEvent(instrument=BTC, client_order_id="x", venue_order_id="EXT1", deal=_fill("t2", 0.2)), T1)
    order = state.get_order_by_venue_id("EXT1")
    assert order is not None and order.client_order_id == "x"
    assert _present(state.get_position(BTC)).quantity == 0.5  # accumulated on one external order


def test_event_venue_ts_stamps_order_last_update_time():
    # when the event carries a venue update ts, the order is stamped with it (venue clock),
    # NOT the local apply clock (T1). Falls back to now only when the event has none.
    state = _state()
    _order(state)
    venue_ts = np.datetime64("2026-05-28T00:05:00", "ns")
    r = apply(
        state,
        OrderAcceptedEvent(
            instrument=None, client_order_id="c1", venue_order_id="V1", accepted_at=T0, last_update_time=venue_ts
        ),
        T1,
    )
    assert r.order is not None
    assert r.order.last_update_time == venue_ts  # venue ts, not T1


USDC_PERP = Instrument(
    symbol="BTCUSDC",
    market_type=MarketType.SWAP,
    exchange="hyperliquid",
    base="BTC",
    quote="USDC",
    settle="USDC",
    exchange_symbol="BTCUSDC",
    tick_size=0.01,
    lot_size=0.001,
    min_size=0.001,
    contract_size=1.0,
)


def test_futures_deal_marks_settle_currency_as_cash():
    # Round trip on a USDC-settled perp inside a USDT-based state: buy 1 @ 100, sell 1 @ 110.
    state = AccountState("hyperliquid", "USDT")
    reducer._book_deal(state, USDC_PERP, _fill(amount=1.0, price=100.0), _BOOKED_AT)
    reducer._book_deal(state, USDC_PERP, _fill(trade_id="t2", amount=-1.0, price=110.0), _BOOKED_AT)

    assert state.conversion_rate_to_base("USDC") == 1.0
    assert state.get_balance("USDC").total == pytest.approx(10.0)
    assert state.total_capital() == pytest.approx(10.0)  # flat book: cash only, no market value


BTC_PERP = Instrument(
    symbol="ETHBTC",
    market_type=MarketType.SWAP,
    exchange="binance.um",
    base="ETH",
    quote="BTC",
    settle="BTC",
    exchange_symbol="ETHBTC",
    tick_size=0.00001,
    lot_size=0.001,
    min_size=0.001,
    contract_size=1.0,
)


def test_btc_settled_deal_does_not_become_cash():
    # BINANCE.UM:ETHBTC is BTC-settled; 0.01 BTC of realized PnL is not 0.01 of capital.
    state = AccountState("binance.um", "USDT")
    reducer._book_deal(state, BTC_PERP, _fill(amount=1.0, price=0.05), _BOOKED_AT)
    reducer._book_deal(state, BTC_PERP, _fill(trade_id="t2", amount=-1.0, price=0.06), _BOOKED_AT)

    assert state.conversion_rate_to_base("BTC") is None
    assert state.get_balance("BTC").total == pytest.approx(0.01)
    assert state.total_capital() == 0.0


# - a two-stream venue (bybit/okx/bitfinex) delivers fills on watch_my_trades, separately from the
#   order-status stream. A market order's fill can beat its own submit ack, and the order is already
#   in state (registered before submit), so what resolves it decides whether it books correctly.
def _two_stream_market_fill(deal_cid: str | None) -> tuple[AccountState, Order]:
    state = _state()
    order = _order(state, status=OrderStatus.SUBMITTED)  # registered, venue id not yet known
    state.ensure_position(BTC)
    deal = DealEvent(instrument=BTC, client_order_id=deal_cid, venue_order_id="v1", deal=_fill("t1", 1.0))
    apply(state, deal, T0)  # the fill arrives FIRST
    apply(state, OrderAcceptedEvent(instrument=BTC, client_order_id="c1", venue_order_id="v1", accepted_at=T1), T1)
    apply(state, OrderFilledEvent(instrument=BTC, client_order_id="c1", venue_order_id="v1"), T1)
    return state, order


def test_venue_id_only_fill_before_ack_orphans_the_order():
    """The defect the client-id seam exists to avoid: with no cid the deal cannot resolve an order
    whose venue id is not mapped yet, so it materializes a phantom that absorbs the fill."""
    state, order = _two_stream_market_fill(deal_cid=None)

    assert order.status is OrderStatus.FILLED
    assert order.filled_quantity == 0.0  # the fill went somewhere else
    phantom = _present(state.get_order("ext:v1"))
    assert phantom.origin is OrderOrigin.EXTERNAL and phantom.filled_quantity == 1.0
    assert state.ensure_position(BTC).quantity == 1.0  # the position is right either way


def test_client_id_on_the_fill_resolves_the_real_order():
    state, order = _two_stream_market_fill(deal_cid="c1")

    assert order.status is OrderStatus.FILLED
    assert order.filled_quantity == 1.0
    assert state.get_order("ext:v1") is None  # no phantom
    assert state.ensure_position(BTC).quantity == 1.0


def test_redelivered_trade_does_not_double_book():
    """The phantom keeps the seen-trade-ids while the venue-id index points at the real order, so a
    re-delivery (ws replay, hist-deals) books twice. Resolving by cid keeps the dedup intact."""
    state, _ = _two_stream_market_fill(deal_cid="c1")
    apply(state, DealEvent(instrument=BTC, client_order_id="c1", venue_order_id="v1", deal=_fill("t1", 1.0)), T1)

    assert state.ensure_position(BTC).quantity == 1.0


def test_historical_refetch_of_a_booked_trade_after_eviction_is_a_noop():
    # A trade booked live, its order then evicted (terminal retention), and the SAME trade
    # re-fetched by RequestHistDeals behind a later size mismatch (a spot buy's base-asset fee
    # trims the holding, so every PM spot buy takes this path). The refetch carries only the
    # venue order id, which no longer resolves; it must not book its fee (or pnl) a second time.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="V1")
    fill = Deal(
        trade_id="t1",
        order_id="V1",
        time=T0,
        amount=0.5,
        price=100.0,
        aggressive=True,
        fee_amount=0.05,
        fee_currency="USDT",
    )
    apply(state, OrderFilledEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1", fill=fill), T0)
    pos = _present(state.get_position(BTC))
    assert pos.commissions == pytest.approx(0.05)

    state.evict_to_history("c1")
    state.mark_position_reconcile(BTC, T1)
    r = apply(
        state, DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=fill, historical=True), T1
    )

    assert r.deal is None
    assert pos.commissions == pytest.approx(0.05)
    assert state.get_order_by_venue_id("V1") is None  # no external phantom materialized


def test_historical_trade_never_booked_still_realizes_after_eviction():
    # The dedup is by trade id: a trade of an evicted order that was never booked live (WS fill
    # missed) is still recovered realize-only.
    state = _state()
    _order(state, status=OrderStatus.ACCEPTED, venue_id="V1")
    apply(state, OrderFilledEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1", fill=_fill("t1", 0.5)), T0)
    state.evict_to_history("c1")
    state.mark_position_reconcile(BTC, T1)
    missed = Deal(
        trade_id="t2",
        order_id="V1",
        time=T0,
        amount=0.5,
        price=100.0,
        aggressive=True,
        fee_amount=0.05,
        fee_currency="USDT",
    )
    r = apply(
        state, DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=missed, historical=True), T1
    )

    assert r.deal is not None
    assert _present(state.get_position(BTC)).commissions == pytest.approx(0.05)


_TRX = Instrument(
    symbol="TRXUSDT",
    market_type=MarketType.SPOT,
    exchange="binance",
    base="TRX",
    quote="USDT",
    settle="USDT",
    exchange_symbol="TRXUSDT",
    tick_size=0.0001,
    lot_size=0.1,
    min_size=0.1,
    contract_size=1.0,
)


def _spot_fill(state: AccountState, cid: str, tid: str, amount: float, price: float, fee: float, fee_ccy: str):
    state.add_order(
        Order(
            client_order_id=cid,
            type=OrderType.MARKET,
            instrument=_TRX,
            quantity=abs(amount),
            side=OrderSide.BUY if amount > 0 else OrderSide.SELL,
            time_in_force="gtc",
            status=OrderStatus.ACCEPTED,
            price=0.0,
            origin=OrderOrigin.FRAMEWORK,
        )
    )
    deal = Deal(tid, "v" + tid, T0, amount, price, True, fee_amount=fee, fee_currency=fee_ccy)
    return apply(state, OrderFilledEvent(instrument=_TRX, client_order_id=cid, fill=deal), T1)


def test_spot_buy_with_base_asset_fee_books_the_net_holding():
    # Binance takes a spot buy's fee out of the bought asset: 36.3 bought, 36.2637 held. The fill
    # books what the venue holds (off the lot grid), the fee's quote value as commission, and the
    # base balance credited net. A later snapshot agrees: nothing to re-sync.
    state = _state()
    _seed_usdt(state, 100.0)
    _spot_fill(state, "b1", "t1", 36.3, 0.3315, 0.0363, "TRX")
    pos = _present(state.get_position(_TRX))
    assert pos.quantity == pytest.approx(36.2637)
    assert pos.commissions == pytest.approx(0.0363 * 0.3315)
    assert pos.position_avg_price == pytest.approx(0.3315)
    assert _present(state.get_balance("TRX")).total == pytest.approx(36.2637)
    assert _present(state.get_balance("USDT")).total == pytest.approx(100.0 - 36.3 * 0.3315)

    # - 36.2637 + 31 - 0.031
    _spot_fill(state, "b2", "t2", 31.0, 0.3316, 0.031, "TRX")
    assert pos.quantity == pytest.approx(67.2327)

    # - a sell pays its fee in the quote: the lots go, the dust stays, as at the venue
    _spot_fill(state, "s1", "t3", -67.2, 0.3314, 0.0223, "USDT")
    assert pos.quantity == pytest.approx(0.0327)
    assert not pos.is_open()
    assert _present(state.get_balance("TRX")).total == pytest.approx(0.0327)


def test_a_buy_on_top_of_dust_books_the_whole_holding():
    # 0.0973 of dust + 45.2 bought - 0.0452 fee = 45.2521: a lot more than the fill alone nets
    state = _state()
    state.set_position(_TRX, Position(_TRX, quantity=0.0973, pos_average_price=0.33))
    _spot_fill(state, "b1", "t1", 45.2, 0.3311, 0.0452, "TRX")
    pos = _present(state.get_position(_TRX))
    assert pos.quantity == pytest.approx(45.2521)
    assert pos.is_open()


def test_snapshot_size_is_the_exact_spot_holding():
    state = _state()
    state.set_position(_TRX, Position(_TRX, quantity=36.2637, pos_average_price=0.3315))
    snap = Position(_TRX, quantity=36.2637, pos_average_price=0.33)
    assert state.reconcile_position_from_snapshot(snap) is False  # same size: no change reported
    assert _present(state.get_position(_TRX)).quantity == pytest.approx(36.2637)


# - late deals: the venue filled an order after we held it terminal and evicted it (a reject for
#   an order that was live); the fill still books once
_REJECTED_AT = T0
_EVICTED_AT = T0 + np.timedelta64(31, "s")
_LATE_AT = T0 + np.timedelta64(35, "s")


def _rejected_then_evicted(state: AccountState) -> Order:
    order = _order(state, cid="c1", status=OrderStatus.SUBMITTED)  # rejected before its ack: no venue id
    apply(state, OrderRejectedEvent(instrument=BTC, client_order_id="c1", reason="not present"), _REJECTED_AT)
    state.prune_terminal_orders(_EVICTED_AT, np.timedelta64(30, "s"))
    assert not state.has_active_order("c1")
    return order


def _late_deal(trade_id: str = "t1", amount: float = 0.5) -> DealEvent:
    deal = Deal(trade_id=trade_id, order_id="V1", time=_LATE_AT, amount=amount, price=100.0, aggressive=True)
    return DealEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1", deal=deal)


def test_late_deal_on_an_evicted_rejected_order_books_once():
    state = _state()
    order = _rejected_then_evicted(state)

    r = apply(state, _late_deal(), _LATE_AT)

    assert _present(r.deal).trade_id == "t1"
    assert _present(r.position).quantity == 0.5
    assert r.order is None  # status stays REJECTED
    assert order.status is OrderStatus.REJECTED
    assert order.filled_quantity == 0.5
    assert order.venue_order_id == "V1"  # adopted from the deal
    assert state.get_order("ext:V1") is None  # booked under its own order, no phantom


def test_redelivered_late_deal_fires_nothing():
    state = _state()
    _rejected_then_evicted(state)
    apply(state, _late_deal(), _LATE_AT)

    assert apply(state, _late_deal(), _LATE_AT).is_empty()
    # - an event without an instrument skips the early dedup and is caught on the order's instrument
    no_instrument = _late_deal()
    no_instrument = DealEvent(instrument=None, client_order_id="c1", venue_order_id="V1", deal=no_instrument.deal)
    assert apply(state, no_instrument, _LATE_AT).is_empty()
    assert _present(state.get_position(BTC)).quantity == 0.5


def test_late_deal_after_a_snapshot_correction_moves_the_position_by_zero():
    state = _state()
    _rejected_then_evicted(state)
    state.set_position(BTC, Position(BTC, quantity=0.5, pos_average_price=100.0))  # the snapshot counted it
    state.mark_position_reconcile(BTC, _LATE_AT)

    r = apply(state, _late_deal(), _LATE_AT)

    assert _present(r.deal).trade_id == "t1"  # still reported
    assert _present(state.get_position(BTC)).quantity == 0.5  # not booked twice


def _canceled_then_evicted(state: AccountState) -> Order:
    # - acked as V1, then canceled; a fill that raced the cancel arrives after eviction
    order = _order(state, cid="c1", status=OrderStatus.SUBMITTED)
    apply(state, OrderAcceptedEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1", accepted_at=T0), T0)
    apply(state, OrderCanceledEvent(instrument=BTC, client_order_id="c1", venue_order_id="V1"), _REJECTED_AT)
    state.prune_terminal_orders(_EVICTED_AT, np.timedelta64(30, "s"))
    assert not state.has_active_order("c1")
    return order


def test_a_recovered_deal_by_venue_id_alone_books_on_the_evicted_order():
    state = _state()
    order = _canceled_then_evicted(state)
    deal = _late_deal().deal

    r = apply(
        state,
        DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=deal, historical=True),
        _LATE_AT,
    )

    assert _present(r.deal).trade_id == "t1"
    assert _present(r.position).quantity == 0.5
    assert order.filled_quantity == 0.5 and order.status is OrderStatus.CANCELED
    assert state.get_order("ext:V1") is None


def test_an_embedded_fill_by_venue_id_alone_books_on_the_evicted_order_once():
    state = _state()
    order = _canceled_then_evicted(state)
    fill = OrderPartiallyFilledEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", fill=_late_deal().deal)

    r = apply(state, fill, _LATE_AT)

    assert _present(r.deal).trade_id == "t1"
    assert r.order is None  # no status change on a terminal order
    assert order.filled_quantity == 0.5 and order.status is OrderStatus.CANCELED
    assert state.get_order("ext:V1") is None
    assert apply(state, fill, _LATE_AT).is_empty()
    assert _present(state.get_position(BTC)).quantity == 0.5


def test_a_trade_booked_under_another_order_is_not_booked_again_by_its_fill_report():
    # - a recovered deal carrying only a venue id we did not know yet (late ack) books under a
    #   materialized external order; the live fill report then carries the same trade under our cid
    state = _state()
    order = _order(state, cid="c1", status=OrderStatus.SUBMITTED)
    deal = _fill(trade_id="t1", amount=1.0)
    apply(state, DealEvent(instrument=BTC, client_order_id=None, venue_order_id="V1", deal=deal, historical=True), T0)
    assert _present(state.get_position(BTC)).quantity == 1.0

    r = apply(
        state,
        OrderFilledEvent(
            instrument=BTC,
            client_order_id="c1",
            venue_order_id="V1",
            fill=deal,
            venue_filled_quantity=1.0,
            venue_avg_price=100.0,
        ),
        T1,
    )

    assert r.deal is None and r.position is None
    assert r.order_change is OrderChange.FILLED
    assert order.filled_quantity == 1.0  # the order's own fill still counts, so no fill-gap is booked
    assert _present(state.get_position(BTC)).quantity == 1.0


def test_a_late_fill_leaves_the_evicted_orders_clock_at_its_verdict():
    # - the Differ's grace for a terminal order the venue lists open runs from this clock
    state = _state()
    order = _rejected_then_evicted(state)
    verdict_at = order.last_update_time

    apply(state, _late_deal(), _LATE_AT)

    assert order.filled_quantity == 0.5
    assert order.last_update_time == verdict_at


def test_a_fill_on_a_retained_terminal_order_leaves_its_clock_at_its_verdict():
    state = _state()
    order = _order(state, cid="c1", status=OrderStatus.SUBMITTED)
    apply(state, OrderRejectedEvent(instrument=BTC, client_order_id="c1", reason="not present"), _REJECTED_AT)
    assert state.has_active_order("c1")

    r = apply(state, _late_deal(), _REJECTED_AT + np.timedelta64(4, "s"))

    assert _present(r.deal).trade_id == "t1"
    assert order.last_update_time == _REJECTED_AT


def test_a_venue_id_alone_does_not_resolve_an_evicted_order_of_another_instrument():
    # - a venue may number orders per symbol: an ETH deal with the venue id of an evicted BTC order
    eth = _present(lookup.find_symbol("BINANCE.UM", "ETHUSDT"))
    state = _state()
    btc_order = _canceled_then_evicted(state)
    deal = Deal(trade_id="e1", order_id="V1", time=_LATE_AT, amount=0.5, price=2_000.0, aggressive=True)

    r = apply(
        state,
        DealEvent(instrument=eth, client_order_id=None, venue_order_id="V1", deal=deal, historical=True),
        _LATE_AT,
    )

    assert _present(r.deal).trade_id == "e1"
    assert _present(state.get_position(eth)).quantity == 0.5
    assert btc_order.filled_quantity == 0.0
    assert state.get_position(BTC) is None or _present(state.get_position(BTC)).quantity == 0.0
