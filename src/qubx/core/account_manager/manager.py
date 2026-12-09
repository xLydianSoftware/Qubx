"""Central account-state owner: per-exchange AccountStates + the event apply path.

Routes a typed AccountMessage to the right exchange's state, applies it via the reducer
(on the AM clock), and exposes the cross-exchange read facade + aggregated metrics.
Periodic ticks (reconcile, sweep, liveness) call the reconcile.py decision helpers and
fire the connector requests — connector calls stay manager-only, as does PM wiring.
"""

from collections.abc import Iterable, Sequence
from typing import Callable, Literal

import numpy as np
import pandas as pd

from qubx import area_logger
from qubx.core.account_manager import reducer
from qubx.core.account_manager.config import AccountManagerConfig
from qubx.core.account_manager.diffs import Differ
from qubx.core.account_manager.reconciler import (
    Reconciler,
    RequestCancel,
    RequestHistDeals,
    RequestSnapshot,
    RequestStatus,
    RouteEvent,
)
from qubx.core.account_manager.reducer import ApplyResult
from qubx.core.account_manager.state import AccountState
from qubx.core.basics import (
    ZERO_COSTS,
    Balance,
    FundingPayment,
    Instrument,
    ITimeProvider,
    MarketType,
    Order,
    OrderOrigin,
    OrderStatus,
    Position,
    TransactionCostsCalculator,
    VenueSettingsUpdate,
)
from qubx.core.connector import IConnector
from qubx.core.events import (
    AccountMessage,
    AccountSnapshotEvent,
    BalanceUpdateEvent,
    FundingPaymentEvent,
    OrderEvent,
)
from qubx.core.interfaces import IAccountConfigurator, IAccountViewer, IProcessingManager
from qubx.utils.time import timedelta_to_crontab

# Module logger bound to the "account_manager" area (see reducer.py for the contract).
logger = area_logger("account_manager")


def liveness_overdue(unready_since: np.datetime64, now: np.datetime64, threshold: np.timedelta64) -> bool:
    return (now - unready_since) >= threshold  # type: ignore


# - market types that carry leverage.
_LEVERAGED_MARKET_TYPES = (
    MarketType.SWAP,
    MarketType.FUTURE,
    MarketType.MARGIN,
    MarketType.FOREX,
    MarketType.STOCK,
    MarketType.CFD,
)


class AccountManager(IAccountViewer, IAccountConfigurator):
    account_id: str

    _pm: IProcessingManager | None
    _connectors: dict[str, IConnector]
    _time: ITimeProvider
    _cfg: AccountManagerConfig
    _tcc: dict[str, TransactionCostsCalculator]
    _states: dict[str, AccountState]
    _snapshot_grace: np.timedelta64
    _snapshot_interval: np.timedelta64
    _liveness_threshold: np.timedelta64
    _terminal_retention: np.timedelta64
    _liveness_unready_since: dict[str, np.datetime64]
    _last_eviction_sweep: np.datetime64
    _reconcilers: dict[str, Reconciler]
    # - None leaves every venue's own leverage alone; seeded from the config via the context
    _default_instrument_leverage: float | None
    # - instruments an explicit set_instrument_leverage claimed, which the default apply skips
    _pinned_leverage: dict[Instrument, float]
    # - market -> the account it trades in, for a market that is not an account itself: one venue
    #   account trading several markets (BINANCE spot on a BINANCE.PM account, whose id is its main
    #   market BINANCE.UM). Such a market may keep its own connector for execution (simulation);
    #   else its account's connector serves it
    _market_account: dict[str, str]

    def __init__(
        self,
        *,
        pm: IProcessingManager | None = None,
        connectors: dict[str, IConnector],
        base_currencies: dict[str, str],
        time: ITimeProvider,
        cfg: AccountManagerConfig | None = None,
        account_id: str = "AccountManager",
        tcc: dict[str, TransactionCostsCalculator] | None = None,
        default_instrument_leverage: float | None = None,
        account_markets: dict[str, Sequence[str]] | None = None,
        ignore_assets: dict[str, Sequence[str]] | None = None,
        read_only: bool = False,
    ):
        self._pm = pm
        self._pinned_leverage = {}
        self._init_state(
            connectors=connectors,
            base_currencies=base_currencies,
            time=time,
            cfg=cfg,
            account_id=account_id,
            tcc=tcc,
            default_instrument_leverage=default_instrument_leverage,
            account_markets=account_markets,
            ignore_assets=ignore_assets,
            read_only=read_only,
        )
        # Live passes pm=None and registers the ticks later — see set_processing_manager.
        if self._pm is not None:
            self._register_ticks()

    def set_processing_manager(self, pm: IProcessingManager) -> None:
        """Late wiring hook, called by StrategyContext once its ProcessingManager exists.

        Live: the AM is built before the ProcessingManager (the AM↔pm cycle — the PM lives
        inside StrategyContext, which takes the AM), so pm is None at construction and the
        periodic ticks register HERE. Idempotent: a second call is a no-op.
        """
        if self._pm is None:
            self._pm = pm
            self._register_ticks()

    def _init_state(
        self,
        *,
        connectors: dict[str, IConnector],
        base_currencies: dict[str, str],
        time: ITimeProvider,
        cfg: AccountManagerConfig | None,
        account_id: str,
        tcc: dict[str, TransactionCostsCalculator] | None,
        default_instrument_leverage: float | None,
        account_markets: dict[str, Sequence[str]] | None = None,
        ignore_assets: dict[str, Sequence[str]] | None = None,
        read_only: bool = False,
    ) -> None:
        # Shared field init for both the live and simulation managers, so the
        # subclass can't silently drift from the parent's field set.
        self._connectors = connectors
        # - account -> the markets it trades (its own included); an account not listed trades only its own
        self._market_account = {}
        for account, markets in (account_markets or {}).items():
            for market in markets:
                if market == account:
                    continue
                if market in self._market_account:
                    raise ValueError(f"market {market} is listed under two accounts")
                self._market_account[market] = account
        managed = [ex for ex in connectors if ex not in self._market_account]
        for market, account in self._market_account.items():
            if account not in managed:
                raise ValueError(f"market {market} -> account {account}: the account must be a managed exchange")
        self._default_instrument_leverage = default_instrument_leverage
        self._time = time
        self._cfg = cfg or AccountManagerConfig()
        self.account_id = account_id
        # Per-exchange fee schedules, keyed like connectors/base_currencies.
        self._tcc = tcc or {}
        # Derived timedeltas (config is fixed for the AM's lifetime) — computed once
        # here rather than rebuilt on every tick/snapshot.
        self._snapshot_grace = np.timedelta64(self._cfg.snapshot_grace_ms, "ms")
        self._snapshot_interval = np.timedelta64(self._cfg.snapshot_interval_ms, "ms")
        self._liveness_threshold = np.timedelta64(self._cfg.liveness_check_threshold_ms, "ms")
        self._terminal_retention = np.timedelta64(self._cfg.terminal_order_retention_ms, "ms")
        # base_currency is explicit, per exchange — resolved from config at the runner
        # boundary, never inferred from balances inside the AM.
        self._states = {
            ex: AccountState(
                exchange=ex,
                base_currency=base_currencies[ex],
                terminal_history_size=self._cfg.terminal_order_history_size,
                maint_margin_rate=self._cfg.maint_margin_rate,
                ignore_assets=tuple((ignore_assets or {}).get(ex, ())),
            )
            for ex in managed
        }
        self._liveness_unready_since = {}
        self._last_eviction_sweep = time.time()
        # Stage-2 Reconciler per exchange. Wired into on_event now (no-op until on_snapshot
        # spawns tasks); on_snapshot/on_tick wiring + the old-path sweep land in a later step.
        self._reconcilers = {
            ex: Reconciler(
                Differ(grace=self._snapshot_grace),
                snapshot_interval=self._snapshot_interval,
                full_snapshot_interval=np.timedelta64(self._cfg.full_snapshot_interval_ms, "ms"),
                missing_wait=np.timedelta64(self._cfg.missing_order_wait_ms, "ms"),
                missing_max_retries=self._cfg.missing_order_retries,
                position_confirm_wait=np.timedelta64(self._cfg.position_confirm_wait_ms, "ms"),
                order_confirm_wait=np.timedelta64(self._cfg.order_confirm_wait_ms, "ms"),
                order_confirm_max_retries=self._cfg.order_confirm_retries,
                read_only=read_only,
            )
            for ex in managed
        }

    def _register_ticks(self) -> None:
        cfg = self._cfg
        assert self._pm is not None

        # One reconcile heartbeat drives the Reconciler: its on_tick gates the snapshot request
        # (snapshot_interval) AND nudges the order/position tasks. Replaces the old inflight +
        # snapshot ticks. Fires at the (fast) inflight interval so task timers stay responsive.
        if cfg.reconcile_tick_interval_ms > 0:
            self._pm.schedule(
                timedelta_to_crontab(pd.Timedelta(cfg.reconcile_tick_interval_ms, "ms")), self._on_reconcile_tick
            )
        if cfg.liveness_check_interval_ms > 0:
            self._pm.schedule(
                timedelta_to_crontab(pd.Timedelta(cfg.liveness_check_interval_ms, "ms")), self._on_liveness_tick
            )

    def _connector_for(self, exchange: str) -> IConnector | None:
        if (connector := self._connectors.get(exchange)) is not None:
            return connector
        return self._connectors.get(self.account_of(exchange))

    def get_account_markets(self) -> dict[str, tuple[str, ...]]:
        return {
            account: (account, *(m for m, a in self._market_account.items() if a == account))
            for account in self._states
        }

    def account_of(self, exchange: str) -> str:
        return self._market_account.get(exchange, exchange)

    def add_order(self, order: Order) -> None:
        exchange = order.instrument.exchange
        state = self._states[self.account_of(exchange)]
        state.add_order(order)

        # - spawn AwaitOrderConfirm for the freshly-sent order (no immediate I/O)
        self._reconcilers[self.account_of(exchange)].on_order_sent(state, order, self._time.time())

    def transition_order(self, exchange: str, cid: str, new_status: OrderStatus) -> None:
        # The trading mixin arming PENDING_*: our own intent, not venue state.
        reducer.transition(
            self._states[self.account_of(exchange)], cid, new_status, self._time.time(), venue_state=False
        )

    def remove_order(self, exchange: str, cid: str) -> None:
        self._states[self.account_of(exchange)].remove_order(cid)

    # ---- state seeding & cash adjustments (runner/transfer boundary) ------ #
    # The only sanctioned out-of-AM mutation paths: AccountState mutators stay
    # AM-internal, callers go through these.

    def seed_balance(self, exchange: str, balance: Balance) -> bool:
        """
        Seed a startup balance (restored state, initial paper/backtest capital).
        Returns False when this AM doesn't manage the exchange (record skipped).
        """
        if (state := self._states.get(self.account_of(exchange))) is None:
            return False
        state.update_balance(balance.currency, balance)
        return True

    def seed_position(self, position: Position) -> bool:
        """
        Seed a restored position (exchange derived from the instrument).
        Returns False when this AM doesn't manage the exchange (record skipped).
        """
        if (state := self._states.get(self.account_of(position.instrument.exchange))) is None:
            return False
        state.set_position(position.instrument, position)
        return True

    def adjust_balance(self, exchange: str, currency: str, delta: float) -> None:
        """
        Apply a cash delta (e.g. a simulated transfer leg) to an exchange balance,
        creating the Balance if missing.
        """
        self._states[self.account_of(exchange)].adjust_balance(currency, delta)

    def settle_position(self, instrument: Instrument) -> None:
        """
        Flatten a delisted/gone position in place (no trade): the venue already
        cash-settled it, so the universe manager reconciles the in-memory position to
        flat. Routed per-exchange via the instrument; no-op if the exchange is unmanaged
        or the position isn't held.
        """
        if (state := self._states.get(self.account_of(instrument.exchange))) is not None:
            state.settle_position(instrument)

    def is_synced(self) -> bool:
        """True once every managed exchange has applied its initial account snapshot.

        The startup readiness gate waits on this so on_start / on_fit / state-resolution see
        real capital + venue positions instead of the pre-sync zero state (a venue snapshot
        marks the state's last_as_of; None means no snapshot applied yet on that exchange).
        """
        return all(s.get_last_snapshot_as_of() is not None for s in self._states.values())

    def apply(self, event: AccountMessage) -> ApplyResult:
        if (state := self._state_for_event(event)) is None:
            return ApplyResult()
        now = self._time.time()
        result = self._apply_to_state(state, event, now)
        self._maybe_sweep_evictions(now)
        return result

    def _apply_to_state(self, state: AccountState, event: AccountMessage, now: np.datetime64) -> ApplyResult:
        rec = self._reconcilers[state.exchange]
        # Snapshots are owned by the Reconciler (diff + apply + tasks + venue figures); it
        # collects the reconciled positions so the PM still fires on_position_change.
        if isinstance(event, AccountSnapshotEvent):
            changed: list[Position] = []
            self._execute(state, rec.on_snapshot(state, event.snapshot, now, changed_positions=changed))
            return ApplyResult(positions=changed)

        # Everything else goes through the reducer; order/deal events additionally drive the
        # Reconciler's tasks (coverage, resolve-by-event).
        result = reducer.apply(state, event, now)
        if isinstance(event, OrderEvent):
            self._execute(state, rec.on_event(state, event, now))

        return result

    def _maybe_sweep_evictions(self, now: np.datetime64) -> None:
        # Opportunistic terminal eviction: SimulatedAccountManager (paper + backtest) registers
        # no periodic ticks, so without this sweep terminal orders and their side-table entries
        # would grow unbounded there (and in live when reconcile_tick_interval_ms=0). One
        # timestamp comparison per apply; the sweep runs at most once per retention window. Live
        # additionally sweeps from the reconcile tick so eviction stays prompt during event silence.
        if now - self._last_eviction_sweep >= self._terminal_retention:
            self._sweep_terminal_evictions()

    def _execute(self, state: AccountState, actions: list) -> None:
        # - perform the I/O the Reconciler asked for (connector calls / event routing). Connector
        #   calls stay manager-only; one bad action must not abort the rest.
        connector = self._connectors.get(state.exchange)
        for action in actions:
            try:
                match action:
                    case RequestStatus(cid=cid):
                        order = state.get_order(cid)
                        if order is not None and connector is not None:
                            connector.request_order_status(order)

                    case RequestSnapshot(include_orders=include_orders):
                        if connector is not None:
                            connector.request_snapshot(include_orders=include_orders)

                    case RequestCancel(order=order):
                        if connector is not None:
                            connector.cancel_order(order)

                    case RouteEvent(event=routed):
                        # - HACK, do NOT copy: process_event is SYNCHRONOUS, and _execute runs
                        #   inside apply() — so this re-enters apply() recursively (same thread,
                        #   bounded, so it works). The clean form is to enqueue on the channel and
                        #   let the next drain apply it
                        if self._pm is not None:
                            self._pm.process_event(routed)

                    case RequestHistDeals(instrument=instrument, since=since):
                        if connector is not None:
                            logger.debug(
                                f"[{state.exchange}] reconcile: RequestHistDeals "
                                f"<y>{instrument.symbol}</y> since {since} -> connector.request_hist_deals"
                            )
                            connector.request_hist_deals(instrument, since)

                    case _:
                        logger.warning(f"[{state.exchange}] unknown reconcile action: {action!r}")
            except Exception:
                logger.exception(f"[{state.exchange}] reconcile action failed: {action!r}")

    def _state_for_event(self, event: AccountMessage) -> AccountState | None:
        # - route by the most specific locator the event carries
        match event:
            case AccountSnapshotEvent():
                # - a market's own connector (simulation) sees only its slice of the shared account;
                #   the account's snapshot is the truth
                if event.snapshot.exchange in self._market_account:
                    return None
                return self._states.get(event.snapshot.exchange)

            case BalanceUpdateEvent():
                # balance pushes carry no instrument — route strictly by the balance's exchange
                # (the sole-state fallback would misroute a push for an unmanaged exchange)
                return self._states.get(self.account_of(event.balance.exchange))

            case _ if event.instrument is not None:
                return self._states.get(self.account_of(event.instrument.exchange))

        # no instrument: an order event (e.g. a reject emitted without one) routes by its own
        # ids; otherwise the sole managed state, else give up.
        state = self._state_holding_order(event) if isinstance(event, OrderEvent) else None
        if state is None and len(self._states) == 1:
            state = next(iter(self._states.values()))
        if state is None:
            logger.warning(f"cannot route {type(event).__name__} with no instrument/identifiers — dropped")
        return state

    def _state_holding_order(self, event: OrderEvent) -> AccountState | None:
        # - the state already tracking this order — by cid (primary id) first, then venue id
        states = self._states.values()
        by_cid = next((s for s in states if s.get_order(event.client_order_id) is not None), None)
        if by_cid is not None or event.venue_order_id is None:
            return by_cid
        return next((s for s in states if s.get_order_by_venue_id(event.venue_order_id) is not None), None)

    def on_market_quote(self, instrument, quote) -> None:
        if (state := self._states.get(self.account_of(instrument.exchange))) is None:
            return

        # only mark positions we hold; never create one per quote
        if (pos := state.get_position(instrument)) is None:
            return

        if pos.position_avg_price == 0 and pos.quantity != 0 and state.is_balance_backed(instrument):
            # - a holding adopted from a snapshot before its first mark is averaged at that mark
            pos.position_avg_price = pos.position_avg_price_funds = quote.mid_price()
        pos.update_market_price(
            self._time.time(), quote.mid_price(), state.conversion_rate(instrument), stamp_update_time=False
        )

    def process_market_funding(self, instrument: Instrument, payment: FundingPayment) -> FundingPaymentEvent | None:
        # live: the account's funding arrives via the connector's typed events, never from market data
        return None

    def get_state(self, exchange: str) -> AccountState:
        return self._states[self.account_of(exchange)]

    def get_orders(
        self,
        instrument: Instrument | None = None,
        exchange: str | None = None,
        origin: OrderOrigin | None = None,
    ) -> dict[str, Order]:
        if exchange is not None:
            orders = self._states[self.account_of(exchange)].get_orders()
            # - orders and positions are per market; capital, balances and margin are per account
            if self._market_account:
                orders = {cid: o for cid, o in orders.items() if o.instrument.exchange == exchange}
        else:
            orders = {cid: o for s in self._states.values() for cid, o in s.get_orders().items()}

        # Public "open orders" view: terminal orders are retained in active_orders
        # during the grace window for late-event resolution, but callers reading
        # get_orders() want only live orders.
        orders = {cid: o for cid, o in orders.items() if not o.status.is_terminal}

        if instrument is not None:
            orders = {cid: o for cid, o in orders.items() if o.instrument == instrument}

        if origin is not None:
            orders = {cid: o for cid, o in orders.items() if o.origin == origin}

        return orders

    def get_order(self, client_order_id: str, exchange: str | None = None) -> Order | None:
        if exchange is not None:
            return self._states[self.account_of(exchange)].get_order(client_order_id)

        if len(self._states) == 1:
            return next(iter(self._states.values())).get_order(client_order_id)

        # multi-exchange, caller didn't say which: framework cids are globally unique
        for state in self._states.values():
            if (order := state.get_order(client_order_id)) is not None:
                return order

        return None

    def get_position(self, instrument):
        if (state := self._states.get(self.account_of(instrument.exchange))) is None:
            return None

        if (pos := state.get_position(instrument)) is None:
            # Consumers (gatherers, trackers, sizers, ctx.positions[instrument]) expect
            # a Position object for any known instrument, not None. Materialize an empty
            # one so a never-traded instrument reads as flat rather than KeyError-ing.
            pos = Position(instrument=instrument)
            state.set_position(instrument, pos)

        return pos

    def get_positions(self, exchange: str | None = None) -> dict[Instrument, Position]:
        if exchange is not None:
            positions = self._states[self.account_of(exchange)].get_positions()
            if self._market_account:
                positions = {i: p for i, p in positions.items() if i.exchange == exchange}
            return positions
        return {ins: pos for s in self._states.values() for ins, pos in s.get_positions().items()}

    @property
    def positions(self) -> dict[Instrument, Position]:
        return self.get_positions()

    def get_balance(self, currency: str, exchange: str | None = None) -> Balance:
        # IAccountViewer contract: never None — a currency the account never held reads
        # as a detached zero Balance (mirrors get_position's materialize-flat rule,
        # without storing it). Currency codes are uppercase throughout (venue payloads,
        # base_currency normalization) — normalize the lookup so 'usdt' cannot silently
        # read as an empty wallet.
        currency = currency.upper()
        if exchange is not None:
            return self._states[self.account_of(exchange)].get_balance(currency) or Balance(exchange, currency)

        for state in self._states.values():
            if (b := state.get_balance(currency)) is not None:
                return b

        return Balance(next(iter(self._states)), currency)

    def get_balances(self, exchange: str | None = None) -> list[Balance]:
        if exchange is not None:
            return self._states[self.account_of(exchange)].get_balances()
        return [b for s in self._states.values() for b in s.get_balances()]

    def get_fees_calculator(self, exchange: str | None = None) -> TransactionCostsCalculator:
        # No exchange => the first configured one (single-exchange callers omit it).
        # No TCC configured for the exchange => zero-fee calculator (rather than raising),
        # so callers that only need fee arithmetic still work in fee-agnostic setups.
        if exchange is None:
            exchange = next(iter(self._states))
        # - a market keeps its own fee schedule (spot vs futures), else its account's
        if (tcc := self._tcc.get(exchange)) is not None:
            return tcc
        return self._tcc.get(self.account_of(exchange), ZERO_COSTS)

    def find_order_by_id(self, order_id: str) -> Order | None:
        # - evicted terminals too, as find_order_by_client_id (a late deal's order is evicted), but
        #   only after every exchange's active orders: venue ids are not unique across exchanges
        for find in (AccountState.get_order_by_venue_id, AccountState.get_evicted_order_by_venue_id):
            for state in self._states.values():
                if (o := find(state, order_id)) is not None:
                    return o
        return None

    def find_order_by_client_id(self, client_id: str) -> Order | None:
        return self.get_order(client_id)

    def get_metrics(self) -> dict[str, dict[str, int]]:
        """Per-exchange audit counters: exchange -> {order-status: transitions into it}.
        Operator/debug surface — not wired to emitters; never reset within a session."""
        return {exchange: state.get_transition_counts() for exchange, state in self._states.items()}

    def position_report(self, exchange: str | None = None) -> dict:
        report = {}
        for pos in self.get_positions(exchange).values():
            report[pos.instrument.symbol] = {
                "Qty": pos.quantity,
                "Price": pos.position_avg_price_funds,
                "PnL": pos.pnl,
                "MktValue": pos.market_value_funds,
                "Leverage": self.get_leverage(pos.instrument),
            }
        return report

    # ---- metrics (aggregated) -------------------------------------------- #
    # Per-exchange math lives on AccountState; the manager only aggregates
    # across exchanges.

    def _sum(self, metric: Callable[[AccountState], float], exchange: str | None) -> float:
        if exchange is not None:
            return metric(self._states[self.account_of(exchange)])
        return sum(metric(s) for s in self._states.values())

    def _states_for(self, exchange: str | None) -> list[AccountState]:
        return [self._states[self.account_of(exchange)]] if exchange is not None else list(self._states.values())

    def get_total_capital(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.total_capital, exchange)

    def get_collateral_equity(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.collateral_equity, exchange)

    def get_available_margin(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.available_margin, exchange)

    def get_withdrawable_balance(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.withdrawable_balance, exchange)

    def get_total_initial_margin(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.total_initial_margin, exchange)

    def get_total_maint_margin(self, exchange: str | None = None) -> float:
        return self._sum(AccountState.total_maint_margin, exchange)

    def get_margin_ratio(self, exchange: str | None = None) -> float:
        states = self._states_for(exchange)
        if len(states) == 1:
            # single state: state.margin_ratio() so the venue-reported ratio is preferred
            return states[0].margin_ratio()
        # cross-exchange: no venue reports a combined ratio — derive from the sums;
        # maintenance margin is measured against haircut (collateral) equity, not NAV
        maint = sum(s.total_maint_margin() for s in states)
        if maint == 0:
            return 100.0
        return min(100.0, sum(s.collateral_equity() for s in states) / maint)

    def get_base_currency(self, exchange: str | None = None) -> str:
        state = self._states[self.account_of(exchange)] if exchange is not None else next(iter(self._states.values()))
        return state.base_currency

    def get_leverage(self, instrument: Instrument) -> float:
        state = self._states.get(self.account_of(instrument.exchange))
        return state.leverage(instrument) if state is not None else 0.0

    def get_net_leverage(self, exchange: str | None = None) -> float:
        return self._aggregate_leverage(exchange, AccountState.net_leverage)

    def get_gross_leverage(self, exchange: str | None = None) -> float:
        return self._aggregate_leverage(exchange, AccountState.gross_leverage)

    def _aggregate_leverage(self, exchange: str | None, per_state: Callable[[AccountState], float]) -> float:
        # capital-weighted: leverage is notional/capital, so recover Σnotional = Σ(lev * capital)
        states = self._states_for(exchange)
        total_capital = sum(s.total_capital() for s in states)
        if total_capital <= 0:
            return 0.0
        return sum(per_state(s) * s.total_capital() for s in states) / total_capital

    def get_leverages(self, exchange: str | None = None) -> dict[Instrument, float]:
        return {ins: self.get_leverage(ins) for ins in self.get_positions(exchange)}

    # Per-instrument exchange-side settings
    def get_instrument_leverage(self, instrument: Instrument) -> float | None:
        """Snapshot first, connector second.

        The snapshot only carries leverage for instruments the account holds a position in
        — and on Binance not even then, since v3 positionRisk omits the field. So for the
        common case of asking about an instrument you are flat in, this used to return None
        while the connector had the answer cached for the whole universe.
        """
        leverage = self.get_position(instrument).leverage
        if leverage is not None:
            return leverage
        connector = self._connector_for(instrument.exchange)
        return connector.get_instrument_leverage(instrument) if connector is not None else None

    def get_max_instrument_leverage(self, instrument: Instrument) -> float | None:
        # - the venue cap, not a setting: the snapshot carries no such field, so it comes
        #   from the connector's cache of the venue's published maximum
        connector = self._connector_for(instrument.exchange)
        return connector.get_max_instrument_leverage(instrument) if connector is not None else None

    def get_max_instrument_notional(self, instrument: Instrument) -> float:
        """Snapshot first, connector second.

        The snapshot only carries a cap for instruments the account holds a position in — the
        venue reports no row for the rest — so asking about an instrument you are flat in used
        to read ``inf`` while the connector had the answer for the whole universe.

        Every connector answers this without touching the venue, which it must: the 5s state
        snapshot asks once per universe instrument on the ProcessorThread. ccxt reads its
        poller cache, OKX its tier cache and last quote, Lighter its market metadata, and
        Hyperliquid and the backtester return ``inf`` outright.
        """
        notional = self.get_position(instrument).max_notional
        if notional is not None:
            return notional
        connector = self._connector_for(instrument.exchange)
        return connector.get_max_instrument_notional(instrument) if connector is not None else float("inf")

    def get_margin_mode(self, instrument: Instrument) -> Literal["cross", "isolated"] | None:
        # snapshot first, connector second — as for leverage: a snapshot only carries the mode
        # for instruments the account holds a position in
        mode = self.get_position(instrument).margin_mode
        if mode is not None:
            return mode
        connector = self._connector_for(instrument.exchange)
        return connector.get_margin_mode(instrument) if connector is not None else None

    def get_adl_level(self, instrument: Instrument) -> int | None:
        return self.get_position(instrument).adl_level

    def apply_venue_settings(self, update: VenueSettingsUpdate) -> None:
        """Apply what a connector just learned about one instrument's venue settings.

        The write path is fire-and-forget, and ``Position.leverage`` is otherwise written only
        by the snapshot reconcile — so without this an operator's 5x->3x showed 5x to every
        reader of the position (the 5s state snapshot, ``get_state``) until a snapshot happened
        to carry it. Idempotent: applying the value the position already holds changes nothing.

        A leverage change invalidates ``max_notional``: on tiered venues the cap moves with the
        leverage. The update carries the new bracket's cap when the connector could read it, and
        otherwise the old one is cleared — a stale cap is worse than none, and the next sweep or
        snapshot refills it. ``inf`` is stored as None, the same "not known here" the read path
        falls through to the connector on.

        ``update.instrument.exchange`` must be the key the connector is registered under — the
        venue alias the AM holds its state by — or the update is warned about and dropped.

        Applied only to an instrument this manager already tracks, and it never materializes
        one. A sweep reads whatever the venue reports, which is the whole venue; growing a
        position out of an observation would put an instrument this bot does not trade into
        ``ctx.positions`` and the 5s snapshot. Tracked means "has a position entry", flat
        included — the universe seeds one for every instrument it adds
        (``UniverseManager._create_and_update_positions``), so our own writes always land.
        """
        state = self._states.get(self.account_of(update.instrument.exchange))
        if state is None:
            logger.warning(f"[{update.instrument.exchange}] no account state; dropping {update}")
            return
        position = state.get_position(update.instrument)
        if position is None:
            logger.debug(f"[{update.instrument.exchange}] {update.instrument.symbol} not tracked; dropping {update}")
            return
        if update.leverage is not None and update.leverage != position.leverage:
            logger.info(
                f"[{update.instrument.exchange}] {update.instrument.symbol}: leverage "
                f"{position.leverage} -> {update.leverage}"
            )
            position.leverage = update.leverage
            position.max_notional = None
        if update.max_notional is not None:
            position.max_notional = update.max_notional if np.isfinite(update.max_notional) else None
        if update.margin_mode is not None:
            position.margin_mode = update.margin_mode

    # Per-instrument venue-setting writes
    def set_instrument_leverage(self, instrument: Instrument, leverage: float) -> None:
        """Request the CONFIGURED leverage for one instrument. Returns nothing: the
        connector sends the venue call off-thread and reports a refusal as a
        VenueOperationError to the strategy's on_error, so there is no outcome to hand back here.

        An explicit set PINS the instrument for the life of the process: the default-leverage
        apply that runs on every universe rotation leaves pinned instruments alone, so an
        operator's edit survives one. A later explicit set replaces the pin. The pin set is
        bounded by the universe over the process life, and there is no unpin — a restart
        clears them.
        """
        # Recorded before the send: the send is fire-and-forget, so a venue refusal arrives on
        # the channel rather than here and cannot be waited on to decide whether to pin.
        self._pinned_leverage[instrument] = leverage
        self._send_instrument_leverage(instrument, leverage)

    def _send_instrument_leverage(self, instrument: Instrument, leverage: float) -> None:
        connector = self._connector_for(instrument.exchange)
        if connector is None:
            logger.warning(f"[{instrument.exchange}] no connector; cannot set instrument leverage")
            return
        connector.set_instrument_leverage(instrument, leverage)

    def set_default_instrument_leverage(self, leverage: float | None) -> None:
        """Set the leverage leveraged instruments should run at, and apply it to everything this
        manager knows about. None leaves each venue's own setting alone from here on.
        """
        self._default_instrument_leverage = leverage
        self.apply_default_instrument_leverage(self.positions)

    def apply_default_instrument_leverage(self, instruments: Iterable[Instrument]) -> None:
        """Set the current default leverage on the instruments no explicit set has pinned.

        Setting it again on an instrument that already has it costs nothing: connectors
        either skip it from cache (ccxt, lighter) or send it because reading the current value
        is dearer than writing (hyperliquid).

        Never raises — the universe calls this when instruments are added, and one venue
        refusing must not stop an instrument joining.
        """
        leverage = self._default_instrument_leverage
        if leverage is None:
            return
        leveraged = [i for i in instruments if i.market_type in _LEVERAGED_MARKET_TYPES]
        if not leveraged:
            return
        unpinned = [i for i in leveraged if i not in self._pinned_leverage]
        for instrument in unpinned:
            try:
                # never the public setter: the default must not pin what it touches
                self._send_instrument_leverage(instrument, leverage)
            except Exception as exc:  # noqa: BLE001 — one refusal must not block the rest
                logger.error(f"leverage {leverage}x for {instrument.symbol} failed: {exc}")
        pinned = len(leveraged) - len(unpinned)
        logger.info(
            f"set {leverage}x leverage on {len(unpinned)} instrument(s)"
            + (f", {pinned} pinned by explicit sets left alone" if pinned else "")
        )

    def get_default_instrument_leverage(self) -> float | None:
        return self._default_instrument_leverage

    def set_margin_mode(self, instrument: Instrument, mode: str) -> bool:
        connector = self._connector_for(instrument.exchange)
        if connector is None:
            logger.warning(f"[{instrument.exchange}] no connector; cannot set margin mode")
            return False
        return connector.set_margin_mode(instrument, mode)

    # ---- periodic ticks (thin: reconcile.py decides, the manager acts) ----- #

    def _sweep_terminal_evictions(self) -> None:
        now = self._time.time()
        self._last_eviction_sweep = now
        for state in self._states.values():
            state.prune_terminal_orders(now, self._terminal_retention)

    def _on_reconcile_tick(self, ctx) -> None:
        # The single reconcile heartbeat: drive each exchange's Reconciler (snapshot request +
        # task timers) and execute the I/O it asks for, then run the terminal-eviction sweep.
        now = self._time.time()
        for exchange, state in self._states.items():
            try:
                self._execute(state, self._reconcilers[exchange].on_tick(state, now))
            except Exception:
                logger.exception(f"[{exchange}] reconcile tick failed")
        self._sweep_terminal_evictions()

    def _on_liveness_tick(self, ctx) -> None:
        now = self._time.time()
        for exchange, connector in self._connectors.items():
            try:
                ws_ready = connector.is_ws_ready()
            except Exception:
                # Same isolation rule: a raising liveness check on one connector must not
                # abort the checks for the rest. The unready timer is left as-is.
                logger.exception(f"[{exchange}] liveness check failed")
                continue
            if ws_ready:
                self._liveness_unready_since.pop(exchange, None)
                continue
            since = self._liveness_unready_since.setdefault(exchange, now)
            if liveness_overdue(since, now, self._liveness_threshold):
                logger.warning(f"[{exchange}] WS unready past threshold; reconnecting")
                try:
                    reconnected = connector.reconnect()
                except Exception:
                    logger.exception(f"reconnect failed for {exchange}")
                    continue
                if reconnected:
                    # Clear only on success; on failure keep the timestamp so the next
                    # tick retries instead of restarting the full threshold.
                    self._liveness_unready_since.pop(exchange, None)
                else:
                    logger.warning(f"[{exchange}] reconnect failed; will retry on next liveness tick")


class SimulatedAccountManager(AccountManager):
    """Simulated-account variant (backtest + paper) — no asyncio, no WS, no periodic ticks."""

    # - the wallet lives only in this process: a restore rebuilds it from the logged balances
    simulated_wallet = True

    def __init__(
        self,
        *,
        connectors,
        base_currencies: dict[str, str],
        time,
        cfg: AccountManagerConfig | None = None,
        account_id: str = "SimulatedAccountManager",
        tcc: dict[str, TransactionCostsCalculator] | None = None,
        default_instrument_leverage: float | None = None,
        account_markets: dict[str, Sequence[str]] | None = None,
        ignore_assets: dict[str, Sequence[str]] | None = None,
        read_only: bool = False,
    ):
        super().__init__(
            connectors=connectors,
            base_currencies=base_currencies,
            time=time,
            cfg=cfg,
            account_id=account_id,
            tcc=tcc,
            default_instrument_leverage=default_instrument_leverage,
            account_markets=account_markets,
            ignore_assets=ignore_assets,
            read_only=read_only,
        )

    def set_processing_manager(self, pm: IProcessingManager) -> None:
        # Backtest is synchronous: NEVER register periodic ticks (no PM scheduler drives
        # them in simulation). Overrides the base, which would otherwise store pm and schedule.
        pass

    def process_market_funding(self, instrument: Instrument, payment: FundingPayment) -> FundingPaymentEvent | None:
        # The framework is the venue: the settlement cash is computed here from the market
        # funding tuple (−qty × multiplier × mark × rate) — the one non-connector
        # FundingPaymentEvent producer. Emits only while our position is open (account-scoped).
        state = self._states.get(self.account_of(instrument.exchange))
        pos = state.get_position(instrument) if state is not None else None
        if pos is None or not pos.is_open():
            return None
        settled_at = np.datetime64(int(payment.time), "ns")
        # - a live feed redelivers its last settlement on (re)subscribe: one from before this episode
        #   opened is not owed, one at or before the last booked one is already in the wallet
        if settled_at < pos.episode_start_time or settled_at <= pos.last_funding_time:
            return None
        mark = pos.last_update_price
        if np.isnan(mark):
            return None  # no mark yet — skip
        amount = -(pos.quantity * instrument.quantity_multiplier * mark * payment.funding_rate)
        # the sim venue debits the wallet here; live venues debit on-venue and we observe via
        # pushes/snapshots. Only an existing settle balance is adjusted — funding never creates one.
        if state.get_balance(instrument.settle) is not None:
            state.mark_cash_currency(instrument.settle)
            state.adjust_balance(instrument.settle, amount)
        return FundingPaymentEvent(instrument=instrument, time=settled_at, amount=amount)
