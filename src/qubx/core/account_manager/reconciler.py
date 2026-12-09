"""Reconciler — stage 2: resolve live-trading discrepancies over time.

Owns the domain logic — the `Differ`, the snapshot due-timer, the diff→task mapping — and a
small task registry (opaque `key -> task`, one per key) it routes inputs through. Its entry
points (`on_tick` / `on_snapshot` / `on_event`) return a `list[Action]` describing the I/O the
driver (AccountManager0) must perform, and may mutate the in-memory `AccountState` they
are handed — but never do I/O themselves. So every live scenario is a mock-free data test.

See docs/account-management/reconciliation-redesign.md (+ .canvas).
"""

from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np

from qubx import area_logger
from qubx.core.account_manager.diffs import (
    BalanceMismatch,
    Diff,
    Differ,
    LocalBalanceMissing,
    LocalOrderMissing,
    LocalPositionMissing,
    OrderFieldMismatch,
    OriginalBalanceMissing,
    OriginalOrderMissing,
    OriginalPositionMissing,
    PositionFieldMismatch,
    PositionSizeMismatch,
    TerminalOrderOpen,
)
from qubx.core.account_manager.state import AccountState, VenueAccountFigures
from qubx.core.account_manager.state_machine import can_transition
from qubx.core.basics import (
    Balance,
    Instrument,
    Order,
    OrderOrigin,
    OrderStatus,
    Position,
    RejectCause,
    external_client_id,
)
from qubx.core.events import (
    AccountSnapshot,
    DealEvent,
    OrderCancelRejectedEvent,
    OrderLostEvent,
    OrderPartiallyFilledEvent,
    OrderUpdateRejectedEvent,
)
from qubx.utils.time import to_timedelta

# Area-tagged logger: important reconcile outcomes log at INFO (always visible); per-tick / per-task
# noise logs at DEBUG and only surfaces with QUBX_DEBUG_AREAS=reconciler.
_log = area_logger("reconciler")

# Hist-deals fetch reaches slightly before the position watermark: the triggering trade can sit
# at/just-before the snapshot's position update ts, and fetch_my_trades(since=...) would exclude
# it. Kept small (seconds) so it only catches this episode's boundary trade, not old history —
# re-fetched deals are deduped by trade_id and realize-only-guarded anyway.
HIST_DEALS_LOOKBACK = np.timedelta64(2, "s")

# A venue refusing our cancel/update says nothing about whether the order is still live — it
# often means the opposite (HL answers a cancel for a filled order with "Order was never
# placed, already canceled, or filled"). So these two carry NO venue state: they neither
# resolve a task waiting on the order nor stand in for the accept AwaitOrderConfirm wants,
# and one of them arriving is itself a reason to go ask what the order's real status is.
REQUEST_REJECTIONS = (OrderCancelRejectedEvent, OrderUpdateRejectedEvent)


@dataclass(frozen=True)
class RequestStatus:
    # - fetch one order's true status from the venue (missing/uncertain order)
    cid: str
    venue_id: str | None
    instrument: Instrument


@dataclass(frozen=True)
class RequestSnapshot:
    # - pull a fresh account snapshot for this exchange. include_orders=True -> orders (regular +
    #   algo/trigger) + positions + balance (startup discovery + periodic sweep).
    #   include_orders=False -> positions + balance only (steady state): cheap, stays off the
    #   shared REST throttle so it can't delay order sends.
    exchange: str
    include_orders: bool = True


@dataclass(frozen=True)
class RequestHistDeals:
    # - fetch trades since `since` to recover deals missed behind a position diff
    instrument: Instrument
    since: np.datetime64


@dataclass(frozen=True)
class RequestCancel:
    # - cancel at the venue an order we hold terminal; `order` is the venue's view of it (the ids
    #   the venue answers to), local state is left as it is
    order: Order


@dataclass(frozen=True)
class RouteEvent:
    # - a synthesized event AM feeds to pm.process_event (reducer applies + strategy notified +
    #   later WS dup deduped). For decisions with no venue event of their own, e.g. give-up LOST.
    event: object


Action = RequestStatus | RequestSnapshot | RequestHistDeals | RequestCancel | RouteEvent | OrderPartiallyFilledEvent


class Tick:
    # - the periodic clock input that drives task timers
    __slots__ = ()


@dataclass(frozen=True)
class OrderIn:
    # - an order-lifecycle event routed to tasks (OrderCanceledEvent, OrderFilledEvent, ...)
    event: object


@dataclass(frozen=True)
class DealIn:
    # - a trade (DealEvent) routed to tasks
    deal: DealEvent


@dataclass(frozen=True)
class SnapshotIn:
    # - a snapshot arrival routed to tasks (e.g. order reappeared)
    snap: AccountSnapshot


def _td(v: str | np.timedelta64) -> np.timedelta64:
    return to_timedelta(v).asm8 if isinstance(v, str) else v


class Task(ABC):
    """A pure FSM step. Carries an opaque ``key`` the Reconciler dedups & routes by; mutates
    the in-memory ``state`` it is handed and returns the actions it wants performed (no I/O).
    """

    key: Hashable

    @abstractmethod
    def handles(self, inp: Any) -> bool: ...

    @abstractmethod
    def step(self, inp: Any, state: AccountState, now: np.datetime64) -> list[Action]: ...

    @abstractmethod
    def done(self) -> bool: ...


class ResolveMissingOrder(Task):
    """A local order absent from the snapshot. Wait, then fetch its status (≤ max_retries),
    until an event resolves it or the budget runs out → LOST. The arriving status is applied
    by the normal event path; this task only nudges the venue and counts retries.
    """

    def __init__(self, order: Order, now: np.datetime64, *, wait: np.timedelta64, max_retries: int):
        self.key = order.client_order_id
        self._cid = order.client_order_id
        self._venue_id = order.venue_order_id
        self._instrument = order.instrument
        self._wait = wait
        self._max_retries = max_retries
        self._retries = 0
        self._next_fetch_at = now + wait
        self._done = False

    def done(self) -> bool:
        return self._done

    def handles(self, inp: Any) -> bool:
        if isinstance(inp, (Tick, SnapshotIn)):
            return True
        if isinstance(inp, OrderIn):
            return not isinstance(inp.event, REQUEST_REJECTIONS) and self._matches(inp.event)
        return False

    def step(self, inp: Any, state: AccountState, now: np.datetime64) -> list[Action]:
        match inp:
            case OrderIn():
                self._done = True  # - any event for our id resolves it (normal path applies it)
                return []
            case SnapshotIn(snap=snap):
                # - reappeared open, or just applied terminal → no longer missing
                order = state.get_order(self._cid)
                self._done = (order is not None and order.status.is_terminal) or self._present_in(snap)
                return []
            case Tick():
                return self._on_tick(state, now)
            case _:
                return []

    def _on_tick(self, state: AccountState, now: np.datetime64) -> list[Action]:
        if now < self._next_fetch_at:
            return []
        if self._retries < self._max_retries:
            self._retries += 1
            self._next_fetch_at = now + self._wait
            return [RequestStatus(cid=self._cid, venue_id=self._venue_id, instrument=self._instrument)]
        # - budget exhausted → route LOST via the bus (never silent: a silent mutate is invisible
        #   and the later WS dup gets deduped, so the strategy would miss it)
        _log.warning(
            f"[{state.exchange}] reconcile give-up on order <g>{self._cid}</g> (vid=<blue>{self._venue_id}</blue>) "
            f"-> <r>LOST</r> after {self._retries} status fetches with no venue answer"
        )
        self._done = True
        return [
            RouteEvent(
                OrderLostEvent(
                    instrument=self._instrument,
                    client_order_id=self._cid,
                    venue_order_id=self._venue_id,
                    reason=f"reconcile give-up after {self._retries} status fetches",
                )
            )
        ]

    def _matches(self, event: object) -> bool:
        return getattr(event, "client_order_id", None) == self._cid or (
            self._venue_id is not None and getattr(event, "venue_order_id", None) == self._venue_id
        )

    def _present_in(self, snap: AccountSnapshot) -> bool:
        for o in snap.open_orders or []:
            if o.client_order_id == self._cid or (self._venue_id is not None and o.venue_order_id == self._venue_id):
                return True
        return False


class AwaitOrderConfirm(Task):
    """
    An order we sent that the venue hasn't confirmed. Wait, then fetch its status
    (≤ max_retries) until a venue event confirms/terminalizes it, or give up → LOST.
    Replaces the manager's inflight tick: time-driven, spawned on order-send.
    """

    def __init__(self, order: Order, now: np.datetime64, *, wait: np.timedelta64, max_retries: int):
        self.key = order.client_order_id
        self._cid = order.client_order_id
        self._venue_id = order.venue_order_id
        self._instrument = order.instrument
        self._wait = wait
        self._max_retries = max_retries
        self._retries = 0
        self._next_fetch_at = now + wait
        self._done = False

    def done(self) -> bool:
        return self._done

    def handles(self, inp: Any) -> bool:
        if isinstance(inp, Tick):
            return True

        if isinstance(inp, OrderIn):
            return not isinstance(inp.event, REQUEST_REJECTIONS) and self._matches(inp.event)

        return False

    def step(self, inp: Any, state: AccountState, now: np.datetime64) -> list[Action]:
        match inp:
            case OrderIn():
                self._done = True  # - a venue event for our id confirms/terminalizes it
                return []

            case Tick():
                return self._on_tick(state, now)

            case _:
                return []

    def _on_tick(self, state: AccountState, now: np.datetime64) -> list[Action]:
        order = state.get_order(self._cid)

        if order is None or not order.status.is_inflight:
            self._done = True  # - confirmed (ACCEPTED), terminal, or gone
            return []

        self._venue_id = order.venue_order_id or self._venue_id

        if now < self._next_fetch_at:
            return []

        if self._retries < self._max_retries:
            self._retries += 1
            self._next_fetch_at = now + self._wait
            return [RequestStatus(cid=self._cid, venue_id=self._venue_id, instrument=self._instrument)]

        # - budget exhausted → route LOST via the bus (same as ResolveMissingOrder give-up)
        _log.warning(
            f"[{state.exchange}] reconcile give-up on unconfirmed order <g>{self._cid}</g> "
            f"(vid=<blue>{self._venue_id}</blue>) -> <r>LOST</r> after {self._retries} status fetches"
        )

        self._done = True

        return [
            RouteEvent(
                OrderLostEvent(
                    instrument=self._instrument,
                    client_order_id=self._cid,
                    venue_order_id=self._venue_id,
                    reason=f"send not confirmed after {self._retries} status fetches",
                )
            )
        ]

    def _matches(self, event: object) -> bool:
        return getattr(event, "client_order_id", None) == self._cid or (
            self._venue_id is not None and getattr(event, "venue_order_id", None) == self._venue_id
        )


class ConfirmPositionBySnapshot(Task):
    """Recover the deals behind a position-size diff (snapshot already fixed the size).

    Wait the window for late WS deals, crediting each against the missed delta. Fully covered →
    drop, no fetch. Window elapses with any remainder → one RequestHistDeals, then drop.
    """

    def __init__(
        self,
        instrument: Instrument,
        since: np.datetime64,
        now: np.datetime64,
        *,
        wait: np.timedelta64,
        expected_delta: float,
    ):
        self.key = str(instrument)
        self._instrument = instrument
        self._since = since
        self._deadline = now + wait
        self._remaining = expected_delta  # - signed size still to recover (snapshot - prior)
        self._eps = instrument.lot_size * 0.5  # - half-lot, matches the Differ
        self._done = False

    def done(self) -> bool:
        return self._done

    def handles(self, inp: Any) -> bool:
        if isinstance(inp, Tick):
            return True
        if isinstance(inp, DealIn):
            return getattr(inp.deal, "instrument", None) == self._instrument
        return False

    def step(self, inp: Any, state: AccountState, now: np.datetime64) -> list[Action]:
        if isinstance(inp, DealIn):
            # - signed credit, so an opposite-side trade doesn't falsely cover
            self._remaining -= inp.deal.deal.amount
            self._done = abs(self._remaining) <= self._eps
            return []
        if isinstance(inp, Tick) and now >= self._deadline:
            self._done = True  # - hard deadline: exactly one fetch then drop
            # - reach a hair before the watermark so a trade exactly at it isn't excluded; the
            #   watermark itself (realize-only guard) is unchanged, so booking stays correct
            return [RequestHistDeals(instrument=self._instrument, since=self._since - HIST_DEALS_LOOKBACK)]
        return []


class Reconciler:
    _differ: Differ
    _snapshot_interval: np.timedelta64  # - reconciler owns the due-timer
    _full_snapshot_interval: np.timedelta64  # - how often a due snapshot is FULL (else light)
    _missing_wait: np.timedelta64  # - knobs handed to ResolveMissingOrder tasks
    _missing_max_retries: int
    _position_confirm_wait: np.timedelta64  # - ConfirmPositionBySnapshot window
    _order_confirm_wait: np.timedelta64  # - AwaitOrderConfirm window
    _order_confirm_max_retries: int
    _read_only: bool  # - never write to the venue (no RequestCancel)
    _tasks: dict[Hashable, Task]  # - opaque key -> task, one per key
    _last_snapshot: dict[str, np.datetime64]  # - per-exchange last snapshot time
    _last_full_snapshot: dict[str, np.datetime64]  # - per-exchange last FULL snapshot request time

    def __init__(
        self,
        differ: Differ,
        *,
        snapshot_interval: str | np.timedelta64 = "30s",
        full_snapshot_interval: str | np.timedelta64 = "5m",
        missing_wait: str | np.timedelta64 = "2s",
        missing_max_retries: int = 3,
        position_confirm_wait: str | np.timedelta64 = "2s",
        order_confirm_wait: str | np.timedelta64 = "5s",
        order_confirm_max_retries: int = 5,
        read_only: bool = False,
    ):
        self._differ = differ
        self._read_only = read_only
        self._snapshot_interval = _td(snapshot_interval)
        self._full_snapshot_interval = _td(full_snapshot_interval)
        self._missing_wait = _td(missing_wait)
        self._missing_max_retries = missing_max_retries
        self._position_confirm_wait = _td(position_confirm_wait)
        self._order_confirm_wait = _td(order_confirm_wait)
        self._order_confirm_max_retries = order_confirm_max_retries
        self._tasks = {}
        self._last_snapshot = {}
        self._last_full_snapshot = {}

    def active_keys(self) -> set[Hashable]:
        return set(self._tasks)

    def on_order_sent(self, state: AccountState, order: Order, now: np.datetime64) -> list[Action]:
        # - spawn an AwaitOrderConfirm for a freshly-sent order (idempotent per cid)
        self._spawn(
            AwaitOrderConfirm(order, now, wait=self._order_confirm_wait, max_retries=self._order_confirm_max_retries)
        )
        return []

    def on_tick(self, state: AccountState, now: np.datetime64) -> list[Action]:
        actions: list[Action] = []
        if self._snapshot_due(state.exchange, now):
            self._last_snapshot[state.exchange] = now
            full_sweep = self._full_snapshot_due(state.exchange, now)
            if full_sweep:
                self._last_full_snapshot[state.exchange] = now
            _log.debug(f"[{state.exchange}] reconcile: snapshot due -> RequestSnapshot(include_orders={full_sweep})")
            actions.append(RequestSnapshot(state.exchange, include_orders=full_sweep))
        return actions + self._dispatch(Tick(), state, now)

    def on_snapshot(
        self,
        state: AccountState,
        snap: AccountSnapshot,
        now: np.datetime64,
        *,
        changed_positions: list[Position] | None = None,
    ) -> list[Action]:
        # - applies are idempotent, so repeated field atoms for one order/position are safe.
        #   leaf arms precede their base arm (a leaf must win). unhandled atoms are deferred.
        #   changed_positions (opt-in) collects every reconciled position so the AM can fire
        #   on_position_change at snapshot time.
        self._last_snapshot[state.exchange] = now  # - reset the snapshot due-timer
        # - as_of ratchet: drop an out-of-order snapshot wholesale (at/before the last applied)
        last_as_of = state.get_last_snapshot_as_of()
        if last_as_of is not None and snap.as_of <= last_as_of:
            _log.debug(f"[{state.exchange}] reconcile: stale snapshot as_of={snap.as_of} <= {last_as_of} — dropped")
            return []
        # - FIRST reconcile after start (no prior snapshot applied, last_as_of is None): adopt the
        #   venue positions but skip hist-deals recovery. Adopting startup state is the position
        #   RESTORER's job; recovering trades on start would double-count against restored r_pnl.
        #   Restorers seed positions/balances, never the snapshot watermark, so last_as_of stays
        #   None across a restart. In-session snapshots (last_as_of set) recover missed deals.
        spawn_confirm = last_as_of is not None
        state.mark_snapshot_applied(snap.as_of)
        changed = changed_positions if changed_positions is not None else []
        actions: list[Action] = []
        differences = self._differ.diff(state, snap)
        # - a snapshot requested before a deal was booked cannot contain that deal, so letting it
        #   write the position rewinds a real fill. The decision is per instrument, not per diff:
        #   a size change always brings a margin change, and PositionFieldMismatch routes through
        #   reconcile_position_from_snapshot, which is authoritative for size and avg-price too.
        #   Measured LIGHTER 2026-08-28 (ENAUSDC 272.6 -> 181.8, 84ms after the deal booked) and
        #   BINANCE.UM (TRXUSDT 146 -> 127 against a snapshot 1.58s stale); on ALGOUSDT the
        #   executor sized its next clip off the rewound number and overshot by 16.9%.
        #   A balance-backed spot position is its base asset's balance, so the guard covers that leg.
        spot = state.get_spot_bindings() if snap.balances is not None else {}
        stale_for = {
            instr
            for instr in {self._position_instrument(d) for d in differences} | set(spot.values())
            if instr is not None
            and (booked := state.get_position_deal_booked_at(instr)) is not None
            and booked > snap.as_of
        }
        # - venue time of each base asset's holding, read before the apply restamps it
        holding_since = {b.currency: b.last_update_time for b in snap.balances or () if b.currency in spot}
        for instr in stale_for:
            _log.info(
                f"[{state.exchange}] reconcile: <y>{instr}</y> snapshot as_of={snap.as_of} predates a deal "
                f"booked at {state.get_position_deal_booked_at(instr)} — keeping the local position"
            )
        for difference in differences:
            _log.debug(difference.describe())
            if self._position_instrument(difference) in stale_for:
                continue
            if (balance := self._balance_currency(difference)) in spot and spot[balance] in stale_for:
                continue
            # - each atom is applied in isolation: a handler that raises (e.g. a venue/state
            #   surprise) must not sink the rest of the snapshot reconcile (balances/figures/
            #   other positions). Log and move on; the next snapshot re-derives the diff.
            try:
                match difference:
                    case LocalOrderMissing(order=order):
                        self._spawn(
                            ResolveMissingOrder(
                                order, now, wait=self._missing_wait, max_retries=self._missing_max_retries
                            )
                        )

                    # - venue has an order we don't track -> recover it (RECOVERED / EXTERNAL)
                    case OriginalOrderMissing(order=snap_order):
                        self._recover_order(state, snap_order, snap.as_of)

                    case OrderFieldMismatch(origin=snap_order):
                        if (ev := self._reconcile_order(state, snap_order, now)) is not None:
                            actions.append(RouteEvent(ev))

                    # - venue still lists an order we hold terminal -> cancel it (our verdict wins)
                    case TerminalOrderOpen(local=local, origin=snap_order):
                        if (cancel := self._cancel_terminal_open(state, local, snap_order)) is not None:
                            actions.append(cancel)

                    # - size diff = missed deals
                    case PositionSizeMismatch(origin=snap_pos) | OriginalPositionMissing(position=snap_pos):
                        changed.append(self._reconcile_missed_position(state, snap, now, snap_pos, spawn_confirm))

                    # - avg/margin only = figure refresh, no missed deals
                    case PositionFieldMismatch(origin=snap_pos):
                        if state.reconcile_position_from_snapshot(snap_pos):
                            changed.append(state.get_position(snap_pos.instrument))

                    # - local holds it, venue flat = missed the close
                    case LocalPositionMissing(position=local_pos):
                        changed.append(
                            self._flatten_missed_close(state, snap, now, local_pos.instrument, spawn_confirm)
                        )

                    case BalanceMismatch(origin=snap_bal) | OriginalBalanceMissing(balance=snap_bal):
                        # - push-wins: a WS push at/after the snapshot's as_of supersedes it (venue event
                        #   time vs local fetch clock) — skip the whole currency, not just the stamp
                        push_as_of = state.get_balance_push_as_of(snap_bal.currency)
                        if push_as_of is None or push_as_of < snap.as_of:
                            state.apply_balance_snapshot(snap_bal, snap.as_of)

                    # - the venue holds none of a base asset: its spot position goes to zero
                    case LocalBalanceMissing(balance=local_bal) if local_bal.currency in spot:
                        push_as_of = state.get_balance_push_as_of(local_bal.currency)
                        if push_as_of is None or push_as_of < snap.as_of:
                            state.apply_balance_snapshot(Balance(state.exchange, local_bal.currency), snap.as_of)
            except Exception:
                _log.exception(f"[{state.exchange}] reconcile: diff atom failed, skipping -> {difference.describe()}")

        for asset, instr in spot.items():
            if instr in stale_for:
                continue
            try:
                if (
                    pos := self._sync_spot(state, snap, now, asset, holding_since.get(asset), spawn_confirm)
                ) is not None:
                    changed.append(pos)
            except Exception:
                _log.exception(f"[{state.exchange}] reconcile: spot sync of {asset} failed, skipping")

        # - venue settings are size-independent and the differ emits no atom for them, so they
        #   refresh off every snapshot; never a `changed`
        for snap_pos in snap.positions or ():
            state.apply_position_settings(snap_pos)

        # - wallet split/debt move without total/free/locked (collect, interest) so the differ
        #   can't see them; same unconditional refresh as the settings. A held currency absent
        #   from an observed list (zero-total rows are dropped) has no breakdown left.
        if snap.balances is not None:
            for snap_bal in snap.balances:
                state.apply_balance_breakdown(snap_bal)
            observed = {b.currency for b in snap.balances}
            for held in state.get_balances():
                if held.currency not in observed:
                    state.clear_balance_breakdown(held.currency)

        # - venue-reported figures (equity/margins): prefer-venue-else-derive per metric in
        #   AccountState. Absence = "not observed" -> keep the previous capture, never clear.
        if any(
            v is not None
            for v in (
                snap.equity,
                snap.available_margin,
                snap.margin_ratio,
                snap.withdrawable,
                snap.total_maint_margin,
                snap.total_initial_margin,
                snap.collateral_equity,
            )
        ):
            state.set_venue_figures(
                VenueAccountFigures(
                    as_of=snap.as_of,
                    equity=snap.equity,
                    available_margin=snap.available_margin,
                    margin_ratio=snap.margin_ratio,
                    withdrawable=snap.withdrawable,
                    total_maint_margin=snap.total_maint_margin,
                    total_initial_margin=snap.total_initial_margin,
                    collateral_equity=snap.collateral_equity,
                )
            )
        # - diagnostic only, changes no value: a venue claiming zero maintenance margin on a
        #   live book is the false-safe signature (Binance UM single-asset mode reports
        #   USDT-only totals, so a non-USDT-margined position reads as zero). The reported
        #   0.0 is still used as-is — it is a value, not "unreported".
        if snap.total_maint_margin == 0.0 and snap.positions:
            open_count = sum(1 for p in snap.positions if p.is_open())
            if open_count:
                _log.warning(
                    f"[{state.exchange}] reconcile: venue reports total_maint_margin=0.0 with {open_count} open "
                    "position(s) — check the margin asset/mode of those positions"
                )

        return actions + self._dispatch(SnapshotIn(snap), state, now)

    @staticmethod
    def _position_instrument(difference: Diff) -> Instrument | None:
        """
        The instrument a position diff is about, or None for the order and balance diffs.
        """
        match difference:
            case PositionFieldMismatch(origin=pos):
                return pos.instrument
            case OriginalPositionMissing(position=pos) | LocalPositionMissing(position=pos):
                return pos.instrument
        return None

    @staticmethod
    def _balance_currency(difference: Diff) -> str | None:
        match difference:
            case BalanceMismatch(origin=bal) | OriginalBalanceMissing(balance=bal) | LocalBalanceMissing(balance=bal):
                return bal.currency
        return None

    def _sync_spot(
        self,
        state: AccountState,
        snap: AccountSnapshot,
        now: np.datetime64,
        asset: str,
        holding_since: np.datetime64 | None,
        spawn_confirm: bool,
    ) -> Position | None:
        """Snap a balance-backed spot position to the holding the snapshot just applied. In session, a
        move of at least one tradeable lot is missed deals (confirm-task them, as a position size diff
        would); a dust move (interest, a dust conversion, a base-asset fee) snaps silently, and a short
        growing by one is borrow interest, booked to commissions at the mark."""
        instrument = state.spot_instrument_of(asset)
        pos = state.get_position(instrument) if instrument is not None else None
        if pos is None:
            return None
        prior = pos.quantity
        since = holding_since if holding_since is not None else snap.as_of
        if (delta := state.sync_spot(asset, since)) == 0:
            return None
        state.mark_position_reconcile(instrument, since)
        mark = pos.last_update_price
        if not instrument.is_dust(delta, mark):
            if spawn_confirm:
                _log.info(
                    f"[{state.exchange}] reconcile: <y>{instrument}</y> holding {prior} -> {pos.quantity} "
                    f"from snapshot; confirming the missed deals"
                )
                self._spawn(
                    ConfirmPositionBySnapshot(
                        instrument, since, now, wait=self._position_confirm_wait, expected_delta=delta
                    )
                )
            else:
                _log.info(
                    f"[{state.exchange}] first reconcile: adopted venue holding <y>{instrument}</y> "
                    f"size={pos.quantity} (was {prior}) without hist-deals"
                )
            return pos
        if prior < 0 and delta < 0 and np.isfinite(mark):
            pos.commissions += -delta * instrument.quantity_multiplier * mark / state.conversion_rate(instrument)
        _log.debug(f"[{state.exchange}] reconcile: {instrument} dust holding move {prior} -> {pos.quantity}")
        return pos

    @staticmethod
    def _recover_order(state: AccountState, snap_order: Order, as_of: np.datetime64) -> Order:
        # - venue order absent locally: trust the producer-assigned origin (only the connector
        #   knows its cid prefix). EXTERNAL keeps/derives an ext: cid; anything else is a
        #   framework order seen back -> RECOVERED. No deficit: the position watermark guards
        #   any replayed fills (situation II).
        if snap_order.origin is OrderOrigin.EXTERNAL:
            origin = OrderOrigin.EXTERNAL
            # - keep the client id the venue reported (external_client_id); it is what a cancel
            #   addresses on venues that take one. A cid already held locally never reaches here:
            #   the differ counts such a snapshot order as matched (diffs.py:331).
            cid = external_client_id(snap_order.client_order_id, snap_order.venue_order_id)
        else:
            origin = OrderOrigin.RECOVERED
            cid = snap_order.client_order_id

        # - recovered order
        state.add_order(
            order := Order(
                client_order_id=cid,
                venue_order_id=snap_order.venue_order_id,
                origin=origin,
                type=snap_order.type,
                instrument=snap_order.instrument,
                submitted_at=snap_order.submitted_at,
                quantity=snap_order.quantity,
                price=snap_order.price,
                side=snap_order.side,
                status=snap_order.status,
                time_in_force=snap_order.time_in_force,
                reduce_only=snap_order.reduce_only,
                post_only=snap_order.post_only,
                filled_quantity=snap_order.filled_quantity,
                avg_fill_price=snap_order.avg_fill_price,
                last_update_time=snap_order.last_update_time if snap_order.last_update_time is not None else as_of,
            )
        )
        _log.info(
            f"[{state.exchange}] reconcile: '{origin.value}' order <y>{cid}</y> recovered from snapshot (status={order.status})"
        )
        return order

    def _reconcile_missed_position(
        self, state: AccountState, snap: AccountSnapshot, now: np.datetime64, snap_pos: Position, spawn_confirm: bool
    ) -> Position:
        # - apply the snapshot size, watermark it (reducer won't re-book deals it already covers),
        #   then confirm-task the missed delta (snapshot - prior, captured before the apply).
        #   Returns the reconciled live position (for on_position_change). On the first reconcile
        #   after start (spawn_confirm=False) the confirm task / hist-deals request is skipped —
        #   the restorer owns startup state; only in-session drift recovers missed deals.
        prior = state.get_position(snap_pos.instrument)
        prior_qty = prior.quantity if prior is not None else 0.0
        delta = snap_pos.quantity - prior_qty
        # - flip: the missed deals crossed zero, so realize_only attributes the close leg against the
        #   already-flipped avg → recovered r_pnl is partial (size/avg stay venue-authoritative)
        if prior_qty != 0.0 and snap_pos.quantity != 0.0 and np.sign(prior_qty) != np.sign(snap_pos.quantity):
            _log.warning(
                f"[{state.exchange}] reconcile: <y>{snap_pos.instrument}</y> flipped "
                f"{prior_qty} -> {snap_pos.quantity}; recovered-deal r_pnl may be incomplete"
            )
        state.reconcile_position_from_snapshot(snap_pos)
        since = snap_pos.last_update_time if snap_pos.last_update_time is not None else snap.as_of
        state.mark_position_reconcile(snap_pos.instrument, since)
        if spawn_confirm:
            self._spawn(
                ConfirmPositionBySnapshot(
                    snap_pos.instrument, since, now, wait=self._position_confirm_wait, expected_delta=delta
                )
            )
        else:
            _log.info(
                f"[{state.exchange}] first reconcile: adopted venue position <y>{snap_pos.instrument}</y> "
                f"size={snap_pos.quantity} without hist-deals (restorer owns startup state)"
            )
        return state.get_position(snap_pos.instrument)

    def _flatten_missed_close(
        self,
        state: AccountState,
        snap: AccountSnapshot,
        now: np.datetime64,
        instrument: Instrument,
        spawn_confirm: bool,
    ) -> Position:
        # - flatten (keeps r_pnl/commissions/funding); missed delta is the whole prior size.
        #   no venue position ts (absent from snapshot) → as_of is the watermark / hist `since`.
        #   Returns the now-flat live position (for on_position_change). First reconcile after start
        #   (spawn_confirm=False) adopts the venue-flat state without a hist-deals request.
        prior = state.get_position(instrument)
        delta = -(prior.quantity if prior is not None else 0.0)
        state.settle_position(instrument)
        state.mark_position_reconcile(instrument, snap.as_of)
        if spawn_confirm:
            self._spawn(
                ConfirmPositionBySnapshot(
                    instrument, snap.as_of, now, wait=self._position_confirm_wait, expected_delta=delta
                )
            )
        return state.get_position(instrument)

    def _cancel_terminal_open(self, state: AccountState, local: Order, snap_order: Order) -> RequestCancel | None:
        # - an order this instance placed and gave up on (a reject or LOST the venue contradicts) must
        #   not keep trading unseen; its fills still book as late deals. A recovered or external order
        #   may be another instance's, and its terminal status a missed modify: never cancelled.
        if local.origin is not OrderOrigin.FRAMEWORK:
            return None
        if self._read_only:
            _log.warning(
                f"[{state.exchange}] reconcile: <y>{local.client_order_id}</y> is {local.status.value} locally "
                f"but open at the venue (vid={snap_order.venue_order_id}); read-only, not cancelling it"
            )
            return None
        _log.warning(
            f"[{state.exchange}] reconcile: <y>{local.client_order_id}</y> is {local.status.value} locally "
            f"but open at the venue (vid={snap_order.venue_order_id}) -> cancelling it"
        )
        return RequestCancel(snap_order)

    def _reconcile_order(self, state: AccountState, snap_order: Order, now: np.datetime64) -> Action | None:
        """Apply a snapshot order's status/filled to local state; return the fill event to route.

        Snapshot is authoritative for the order's own state. Skipped when the order is locally
        terminal, and while a pending marker is still inside the confirm window — see
        _pending_expired. For anything else the snapshot has to be venue-newer.
        """
        local = state.get_active_order(snap_order.client_order_id)
        if local is None or local.status.is_terminal:
            return None
        if local.status.is_pending:
            # - a pending marker carries the local clock while the snapshot carries the venue's, so
            #   _venue_newer cannot judge it: the confirm window decides instead
            if not snap_order.status.is_terminal and not self._pending_expired(state, local, now):
                return None
        elif not self._venue_newer(snap_order, local):
            return None
        self._apply_order_snapshot(state, local, snap_order)
        return self._fill_event(local)

    def _pending_expired(self, state: AccountState, local: Order, now: np.datetime64) -> bool:
        """
        True once a pending marker has outlived the confirm window with the venue still holding the
        order live — the cancel or update never reached it, so the snapshot has to win.

        Inside the window the marker is defended: a snapshot fetched before the cancel landed shows
        the order alive, and reverting then would undo a correct PENDING_CANCEL. Measured cancel
        confirm on LIGHTER is 568 ms median, so the window is ~9x headroom. The marker's age is its
        own local-clock stamp (``pending_since``) against local ``now`` — never the order's venue
        clock, which a locally driven transition leaves alone. An order added already pending
        (restored state) carries no stamp and reads its age off ``last_update_time`` as before.
        """
        since = state.get_pending_since(local.client_order_id)
        if since is None:
            since = local.last_update_time
        return since is not None and (now - since) >= self._order_confirm_wait  # type: ignore

    @staticmethod
    def _venue_newer(snap: Order, local: Order) -> bool:
        # - venue-vs-venue only (the connector stamps last_update_time on snapshot orders); no
        #   local-clock as_of fallback — that would reintroduce the cross-clock skew
        ts = snap.last_update_time
        return ts is not None and (local.last_update_time is None or ts > local.last_update_time)  # type: ignore

    @staticmethod
    def _apply_order_snapshot(state: AccountState, local: Order, snap: Order) -> None:
        # - capture the venue id for an unacked order matched by cid (lost create-ack): the
        #   snapshot carries the id the venue assigned; without this, later cancel/status-by-vid break
        if snap.venue_order_id is not None and local.venue_order_id != snap.venue_order_id:
            state.set_venue_id(local.client_order_id, snap.venue_order_id)
        # - go through transition_order (sole index/audit writer); venue wins, so force illegal
        #   transitions but warn
        if snap.status != local.status:
            if not can_transition(local.status, snap.status):
                _log.warning(
                    f"[{state.exchange}] reconcile: forcing {local.client_order_id} "
                    f"{local.status} -> {snap.status} (snapshot authoritative)"
                )
            state.transition_order(local.client_order_id, snap.status, snap.last_update_time)
        else:
            local.last_update_time = snap.last_update_time
        # - monotonic adoption only (mirrors Order.record_fill's contract): replacement-dialect
        #   venues (e.g. HL modify) restart fills at 0 under the same cid — a LOWER snapshot
        #   figure is the replacement's counter, not a rollback, and must not clobber real fills.
        if snap.filled_quantity > local.filled_quantity:
            local.filled_quantity = snap.filled_quantity
            local.avg_fill_price = snap.avg_fill_price

    @staticmethod
    def _fill_event(order: Order) -> Action | None:
        # - open_orders only lists live orders, so the only progress here is a partial fill
        #   (fill=None — no deal); FILLED arrives via the missing→RequestStatus reply
        if order.status == OrderStatus.PARTIALLY_FILLED:
            return OrderPartiallyFilledEvent(
                instrument=order.instrument,
                client_order_id=order.client_order_id,
                venue_order_id=order.venue_order_id,
                fill=None,
            )
        return None

    def on_event(self, state: AccountState, event: object, now: np.datetime64) -> list[Action]:
        inp = DealIn(event) if isinstance(event, DealEvent) else OrderIn(event)
        actions = self._dispatch(inp, state, now, only=self._keys_of(event))
        if isinstance(event, REQUEST_REJECTIONS):
            self._spawn_rejection_probe(state, event, now)
        return actions

    def _spawn_rejection_probe(
        self, state: AccountState, event: OrderCancelRejectedEvent | OrderUpdateRejectedEvent, now: np.datetime64
    ) -> None:
        """A refused cancel/update is a reason to ask the venue what the order really is.

        Left unasked it wedges: the strategy re-issues the cancel every tick, the venue keeps
        refusing, and the order sits ACCEPTED forever (prod 2026-09-19, HYPERLIQUID.F 0GUSDC —
        a filled order whose terminal event was lost, cancelled once every 5s for 20 hours).
        ResolveMissingOrder is exactly the right shape: it waits, fetches the status on a
        budget, and routes LOST if the venue never answers. Spawning dedups by cid, so the
        repeat rejections that follow cost nothing.

        RATE_LIMITED is the one refusal that is not a question: our own gate declined to
        send, the venue never saw the request, and the order is by definition unchanged. A
        probe there would only add a read at the moment we are shedding load.
        """
        if event.cause is RejectCause.RATE_LIMITED:
            return
        order = state.get_active_order(event.client_order_id)
        if order is None and event.venue_order_id is not None:
            order = state.get_order_by_venue_id(event.venue_order_id)
        if order is None or order.status.is_terminal:
            return
        self._spawn(ResolveMissingOrder(order, now, wait=self._missing_wait, max_retries=self._missing_max_retries))

    def _spawn(self, task: Task) -> None:
        if task.key in self._tasks:  # one task per key — duplicate ignored
            return
        self._tasks[task.key] = task
        _log.debug(f"[{task.__class__.__name__}] reconcile spawn task <g>{task.key}</g>")

    def _dispatch(
        self, inp: Any, state: AccountState, now: np.datetime64, only: set[Hashable] | None = None
    ) -> list[Action]:
        out: list[Action] = []
        for key, task in list(self._tasks.items()):
            if only is not None and key not in only:
                continue

            if not task.handles(inp):
                continue

            acts = task.step(inp, state, now)
            if acts:
                _log.debug(
                    f"[{state.exchange}] reconcile step on task <g>{key}</g>(<y>{type(inp).__name__}</y>) ==> <r>{acts}</r>"
                )

            out += acts
            if task.done():
                # - "resolved" = finished with no action (all deals arrived / order event seen) -> DEBUG noise;
                #   "completed" = dropped after a terminal action (hist-deals fetch / LOST) -> INFO (important)
                if acts:
                    _log.info(f"[{state.exchange}] reconcile {type(task).__name__} <g>{key}</g> completed -> dropped")
                else:
                    _log.debug(f"[{state.exchange}] reconcile {type(task).__name__} <g>{key}</g> resolved -> dropped")
                del self._tasks[key]
        return out

    def _snapshot_due(self, exchange: str, now: np.datetime64) -> bool:
        last = self._last_snapshot.get(exchange)
        return last is None or ((now - last) >= self._snapshot_interval)  # type: ignore

    def _full_snapshot_due(self, exchange: str, now: np.datetime64) -> bool:
        # - first request ever (no local order state yet -> must discover all/algo orders) or the
        #   periodic full sweep is due. Driven by request time, not arrival, so a light snapshot
        #   landing never resets the sweep timer.
        last = self._last_full_snapshot.get(exchange)
        return last is None or ((now - last) >= self._full_snapshot_interval)  # type: ignore

    @staticmethod
    def _keys_of(event: object) -> set:
        keys: set = set()
        for attr in ("client_order_id", "venue_order_id"):
            if (v := getattr(event, attr, None)) is not None:
                keys.add(v)
        if (instrument := getattr(event, "instrument", None)) is not None:
            keys.add(str(instrument))
        return keys
