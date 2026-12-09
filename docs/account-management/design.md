# Account Manager — Design & Decisions

Redesign of order submission, lifecycle, and account-state ownership. Replaces the
`IBroker` / `IAccountProcessor` split with a central account-state owner, a typed-event
channel, and an explicit order state machine.

This document records the decisions and their rationale — it is the source of truth for
*why* the code is shaped the way it is. It started from PR #302's design doc and is
adapted to what this branch actually built; deliberate departures are collected in
[Divergences from PR #302](#divergences-from-pr-302).

## Components

```
ProcessingManager   — drains the channel, routes AccountMessages to AccountManager.apply,
                      fires strategy callbacks from the ApplyResult (error-isolated)
        │
AccountManager      — routes an event to the right per-exchange AccountState; applies order/
                      deal events via the reducer and drives the Reconciler (on_event); routes
                      snapshot events to the Reconciler (on_snapshot); owns the reconcile +
                      liveness ticks and the apply-path terminal-eviction sweep; executes the
                      Reconciler's actions — the only place connector calls / event routing happen.
                      SimulatedAccountManager = the same minus ticks (paper + backtest)
        │
reducer.apply()     — applies one (non-snapshot) event to one AccountState, drives the state
                      machine, returns ApplyResult (pure mutation; no callbacks/connectors/clock)
        │
Reconciler          — owns snapshots: Differ (stage 1) + diff→task engine (stage 2). Pure —
   (+ diffs.py)       returns list[Action], mutates in-mem state, no I/O. See reconciliation-
                      redesign.md.
        │
reconcile.py        — the shared validate+transition chokepoint, fill_qty_epsilon, liveness_overdue
        │
AccountState        — per-exchange data + indices + derived metrics (pure store)
state_machine       — legal order transitions (pure, I/O-free)
core/events.py      — typed ChannelMessage hierarchy (the AccountMessage side is live;
                      MarketDataMessage is reserved — market data rides tuples today)
```

**Single-mutator invariant:** all `AccountState` writes happen on the strategy's
event-processing thread (the PM drains the channel and calls `apply` there; the AM ticks
are PM-scheduled onto the same thread). The reducer never touches the strategy or
connectors; routing and callback-firing live outside it. To keep the invariant honest,
`on_fit` / `on_warmup_finished` run **inline on the processing thread** (the old
ThreadPool(2) is deleted): strategies call `ctx.trade()` / `get_position` from those
callbacks, and `get_position` is a mutating read. Trade-off, stated in the `IStrategy`
docstrings: a long fit blocks event processing.

Import rule: `reconcile.py` never imports the reducer or the manager (they import *it*).
The shared `transition()` (validate-then-apply, the single legality chokepoint) lives in
`reconcile.py` for exactly that reason.

## Order model

- Identity is **`client_order_id`** (primary) + **`venue_order_id`** (exchange id).
  No `id`/`time`/`cost`. Full names, not `client_id`/`venue_id`: both ids travel together
  through connectors, events and reconcile, where the short forms were ambiguous.
- **Statuses** (`OrderStatus`, `StrEnum`): `INITIALIZED, SUBMITTED, ACCEPTED,
  PARTIALLY_FILLED, PENDING_CANCEL, PENDING_UPDATE, FILLED, CANCELED, REJECTED, EXPIRED`.
- `OrderStatus.is_terminal` (FILLED/CANCELED/REJECTED/EXPIRED), `is_inflight`
  (SUBMITTED + PENDING_*), and `is_pending` (PENDING_* only — pure classification, used
  where "a modify is outstanding" is the question). The revert path never infers from
  these; it keys off the captured `pre_pending_status`.
- **`filled_quantity` is unsigned magnitude** (direction lives in `side`), matching
  `Order.quantity` and the OME's positive-amount rule. `Deal.amount` is signed, so fills
  accumulate `abs(amount)`.
- `OrderOrigin`: `FRAMEWORK / RECOVERED / EXTERNAL`, classified from the cid prefix by
  `classify_origin` in `basics` — the shared constants `FRAMEWORK_CID_PREFIX` (`qubx_`)
  and `EXTERNAL_CID_PREFIX` (`ext:`) live next to it; nothing else spells the prefixes.
- **Transition audit:** every status change appends an `OrderTransition` to
  `Order.transitions` and bumps a per-exchange per-status counter
  (`get_order_history(cid)` / `get_metrics()` read them; counters are operator/debug
  surface, never reset within a session).

## State machine

- **Venue-authoritative terminalization:** any live order may move straight to a terminal
  state, so the `TRANSITIONS` table lists only **non-terminal → non-terminal** edges;
  `into terminal` is allowed from any live state by rule, terminals have no outgoing edges.
- Single legality chokepoint: every status change goes through `validate_transition`
  (via `reconcile.transition`). One sanctioned exception: snapshot reconcile may **force**
  an illegal transition with a WARNING — the venue is authoritative, but it must still go
  through `transition_order` so the audit and indices stay consistent.

## AccountState

Pure per-exchange store: *data + indices + derived metrics*. Enforces no transition
legality, runs no reconcile rules, fires no callbacks, depends on no clock.

- Mutators are **public, unprefixed** methods (`add_order`, `transition_order`,
  `set_position`, …), framework-internal by contract (module docstring): the callers are
  sibling modules (reducer/reconcile/manager), so underscore-privates would be a lie.
  Strategies only ever see the read API.
- `add_order` **refuses a duplicate active cid** (raises): silent overwrite orphaned the
  caller's Order reference and left stale index entries behind.
- Indices (mutator-maintained): venue-id, in-flight, pending-evict, `seen_trade_ids`
  (fill dedup), terminal-history ring buffer, applied-funding buckets (bounded,
  oldest-evicted), per-instrument position-reconcile watermark (`_position_reconcile_as_of`,
  the realize-only guard for situation-II recovered deals).
- Side-table (maintained by `transition_order`): `pre_pending_status` (revert target),
  captured on first entry to a PENDING_* state so `PENDING_UPDATE → PENDING_CANCEL` keeps the
  original; cleared on leaving pending, dropped on eviction. Chosen over fields-on-`Order` to
  keep `Order` a clean record. (The old `retry_count` and snapshot-fill deficit/suppressed
  side-tables were deleted with the reconciler redesign — retries are now task-local in the
  Reconciler, and the deficit was replaced by the venue-clock watermark.)
- Snapshot ratchet: `get_last_snapshot_as_of` / `mark_snapshot_applied`. The stale-check
  itself is a reconcile *rule* → lives in the reconciler, not here.
- `prune_terminal_orders(now, retention)` — grace-window eviction into history.
- `base_currency` is **explicit, per exchange** (constructor arg). Never inferred from
  balances.
- **Derived metrics are methods on `AccountState`** (`total_capital`, `available_margin`,
  `margin_ratio`, `leverage`, `net_leverage`, `gross_leverage`, …). `AccountManager`
  aggregates across exchanges; leverage aggregation is capital-weighted.
- Identity-preserving writes: `set_position`/`update_balance` update the existing object
  in place (callers across the framework hold references), never swap it.

## Capital / margin

- `get_available_margin = total_capital − total_initial_margin` (old parity). The
  `get_capital` alias is **removed** (it only aliased available margin).
- `total_capital = venue.equity ?? base.total + Σ market_value_funds` (old formula).
  The derived branch counts **only base-currency cash** — non-base cash balances are
  excluded until the multi-currency conversion seam is filled; live is shielded because
  venue equity (e.g. Binance `totalMarginBalance`, which values all collateral assets in
  multi-asset mode) is preferred when reported.
- `get_reserved` is **removed** end-to-end (viewer interface, AM, rebalancer tracker);
  the reservation concept itself is gone.
- **Capital locking deferred.** The old limit-order lock only moved `base.free ↔
  base.locked`, which no capital query reads; it was inert. In live, `free`/`locked` come
  from the venue anyway. Reintroduce **sim-only** if a consumer ever appears.
- `conversion_rate = 1.0` — **single-base-currency limitation**: realized PnL, fees and
  funding are booked 1:1 into the settle/quote currency. Instruments not quoted/settled
  in the portfolio base currency (e.g. COIN-M) are out of scope until the multi-currency
  seam is filled.
- Per-exchange fee schedules: the AM holds `tcc: dict[exchange →
  TransactionCostsCalculator]` (ZERO_COSTS fallback), keyed like connectors.

### Venue-reported figures (option 2)

`AccountState` holds an optional `VenueAccountFigures{equity, available_margin,
margin_ratio, withdrawable, total_maint_margin, total_initial_margin,
collateral_equity, as_of}`. Each metric prefers its venue counterpart when present,
else derives. The figures ride **flat on `AccountSnapshot`** (optional fields next to
`as_of`/orders/positions/balances) and are set only by snapshot reconcile; the
connector extracts them via the `_extract_venue_figures` seam, which returns a named
`VenueFigures` with None for unreported fields (Binance, Bybit and OKX wired; Bitfinex
documented derive-only — `fetch_balance` carries no account figures; other venues
return None and always derive — as does sim).

- `equity` is the account's NAV: Binance fapi `totalMarginBalance`, PM `actualEquity`
  (no collateral haircut), OKX `totalEq`.
- `collateral_equity` is the haircut equity maintenance margin is measured against:
  PM `accountEquity`, OKX `adjEq`, Bybit `totalMarginBalance`. It falls back to
  `total_capital` when unreported, and the derived margin ratio (single state without a
  venue ratio, and the cross-exchange aggregate) is `Σ collateral_equity / Σ maint`.
- `withdrawable` maps Binance fapi `maxWithdrawAmount`; OKX exposes max-withdrawal only
  on a separate endpoint (outside the snapshot seam) so it stays None there. The derived
  fallback equals available margin (withdrawable ≤ available conceptually; equality is
  the documented sim/no-venue simplification).
- `total_maint_margin` / `total_initial_margin` map Binance fapi `totalMaintMargin` /
  `totalInitialMargin` (PM: `accountMaintMargin` / `accountInitialMargin`) and OKX
  `mmr` / `imr`. The venue total may be scoped differently from a position sum
  (cross-only on some venues, or including open-order margin): it is the venue's
  requirement, not a re-sum of our positions. In single-asset mode Binance UM's totals
  cover the USDT asset only, so a non-USDT-margined position reads as zero there; the
  reconciler logs a WARNING when a venue reports zero maintenance margin on a book with
  open positions (a signal only — the reported 0.0 is still used). The derived fallback
  sums the per-position margins. On PM `uniMMR` = `accountEquity / accountMaintMargin`
  is reported as the venue `margin_ratio` and used as-is; since `equity` is now NAV,
  `total_capital / total_maint_margin` no longer equals it (`collateral_equity /
  total_maint_margin` does — `accountEquity` spans um/cm/margin while the position sum
  is UM-only).

- **Freshness = WS liveness, not a TTL.** Venue figures arrive in lockstep with the
  events that would change them; the only staleness is a dead WS, which the liveness →
  reconnect → snapshot machinery repairs. We never time-out to derived.
- Cross-margin only for now (account-level figures; no per-instrument isolated equity).

## Event model (hybrid B)

Order **status** events drive the lifecycle; a **`DealEvent`** drives the ledger.

- Events live in **`core/events.py`**, not inside the `account_manager` package:
  connectors and the PM are producers/consumers too, and the package must stay
  importable without dragging the manager. `AccountMessage` is the marker base the PM
  routes on (`isinstance`) — market data cannot be misrouted into the state machine.
- `OrderEvent.client_order_id` is **`str | None`**: connectors pervasively see venue-id-
  only messages (deals/rejects before the cid index is seeded, external orders). The
  reducer resolves by cid then venue id, and materializes `ext:<venue_id>` orders only on
  **money-carrying** events (fill/partial/deal/updated) — never for bare rejects/cancels.
- `OrderFilledEvent` / `OrderPartiallyFilledEvent` carry an **optional** embedded `fill`;
  `DealEvent` carries a `deal`. Combined-stream venues (Binance) deliver status+deal
  together → the deal rides embedded. Split-stream venues (OKX/Bitfinex, via the
  two-stream connector base) deliver them separately → the deal arrives as a `DealEvent`.
- **Dedup by `trade_id`** makes deal application idempotent: whichever stream delivers a
  deal first applies it to `filled_quantity` *and* the ledger; the other is a no-op.
- Out-of-order delivery is absorbed by the reducer, not the connector: a FILLED arriving
  before its ACCEPTED leaves the late accept a benign no-op (venue id still captured),
  and an accept racing an outstanding cancel **never wipes `PENDING_CANCEL`** — the sweep
  keeps polling and a later cancel-rejected still reverts.
- A deal for a **terminal-but-retained** order (inside the eviction grace window) still
  books — the split-stream FILLED status can beat its final trade. A fill for an order
  already **evicted** books too, as a `DealEvent` or embedded in a fill report (a *late
  deal*, logged as a warning, no status change): the venue can fill an order we held
  terminal, e.g. one rejected by a status probe while it was live. An event resolves an
  evicted order by its cid, or by its venue id on the event's instrument. A fill on a
  terminal order leaves its `last_update_time` at the verdict, so the Differ's grace for
  `TerminalOrderOpen` runs from the verdict. The deal's venue id is adopted onto the
  evicted order, so `find_order_by_id(deal.order_id)` finds it (it searches evicted orders
  after every exchange's active ones).
- Every booking path dedups on the per-instrument **booked-trade table**, which outlives
  eviction: a re-delivered trade is a no-op, and a trade already booked under another order
  (a recovered deal that resolved by venue id alone to a materialized external order) still
  counts toward this order's fill but is not booked or reported again.
- `FundingPaymentEvent` is an AccountMessage: the reducer values the payment at the
  position's mark price and dedups per `(instrument, funding-interval bucket)` (bounded
  set), so venue + simulated re-deliveries apply once. No mark yet → skip *without*
  consuming the bucket, so a re-delivery can apply later.
- `BalanceUpdateEvent` is an **absolute venue push** (Binance UM `ACCOUNT_UPDATE`, riding
  the existing listenKey user-data WS — other venues stay snapshot-only via the
  `_account_streams()` seam), while the deal path books **deltas**. The venue's per-fill
  ordering of `ORDER_TRADE_UPDATE` vs `ACCOUNT_UPDATE` is not reliably documented, so
  application is **ordering-agnostic**:
  - **Position size is never written by a venue push.** There is no `watch_positions` loop:
    a venue position push can arrive before its own fill/deal events, so comparing it
    against local state yields spurious drift. Size is owned by the deal ledger on the
    event path; non-order-driven changes (liquidation/ADL, manual/external trades) surface
    at the next snapshot reconcile (≤30 s), which is the **sole** size-correction authority.
    Reconcile is surgical (size/avg-price/margin/mark only) — `r_pnl`, commissions and
    `cumulative_funding` always survive.
  - **Balance pushes apply absolutely** (`apply_balance_push`) under a per-currency
    `as_of` ratchet — strictly-older pushes drop; `as_of` is venue event time, the same
    clock domain as `Deal.time`. Futures pushes carry the wallet total only (free/locked
    = NaN by producer contract): `total` overwrites, `free` moves by the delta, `locked`
    survives; a real split (free AND locked non-NaN) overwrites all three.
  - **Covered-delta guard:** `_book_deal` and `_handle_funding_payment` skip *only their
    `adjust_balance` leg* when the currency's push `as_of` is at/after the deal/funding
    venue time — the absolute push already incorporated that cash change. Correct under
    both `[deal, push]` and `[push, deal]` orderings (the ordering-matrix tests pin
    convergence to identical qty/r_pnl/balances), and it fixes the funding double-count
    (our computed `FundingPaymentEvent` vs the venue's actual `FUNDING_FEE` debit).
    Position size, `r_pnl` and `cumulative_funding` always book.
  - Dispatch: balance pushes fire **no** strategy callback (see Strategy callbacks);
    position size changes reach `on_position_change` only via the deal path or the
    snapshot reconcile (`ApplyResult.positions`).

  Venue balance changes reach state at WS latency; position size relies on the deal ledger
  plus the ~30 s snapshot reconcile (and the on-connect / reconnect / liveness-timeout
  snapshots) for non-order-driven changes such as liquidation/ADL.

## Strategy callbacks

The PR #302 callback collapse is **adopted**: `on_order_update` / `on_account_update`
are hard-removed (a strategy defining either fails at construction with a migration
TypeError — no deprecation period, dual surfaces would double-fire), replaced by three
callbacks:

- `on_order(ctx, order, change: OrderChange)` — once per applied order-lifecycle change;
  `change` is the reducer's vocabulary (ACCEPTED / PARTIALLY_FILLED / FILLED / CANCELED /
  EXPIRED / REJECTED / UPDATED / CANCEL_REJECTED / UPDATE_REJECTED).
- `on_execution(ctx, instrument, deal)` — once per newly applied, deduplicated fill
  (`Deal` carries no instrument field, hence the explicit parameter).
- `on_position_change(ctx, position)` — position changed: every fill, funding payments,
  and each position corrected by a snapshot reconcile. High fire rate by design — keep it
  cheap.

There is deliberately **no balance callback**: balances are read via
`ctx.get_balances()` / `ctx.get_balance()`, and `BalanceUpdateEvent` applies to account
state silently — for applied pushes (`ApplyResult.balance` set) and suppressed ones
alike (both pinned in the dispatch tests).

The dead-callback class of bug (a stale-arity override dying in a swallowed TypeError on
every dispatch) is addressed at the root: a one-time **signature guard at strategy
construction** fails loudly on incompatible overrides and on the removed pre-collapse
names, and the `qubx init` templates ship the current signatures. Cancel/update reject
reasons stay PM-log-only (the STILL-ALIVE warnings), not stored on the order.
Framework-internal fill consumers (trackers, gatherers, logging, export) are fed off
`result.deal` — the deduped truth — independent of the strategy callback. A **historical
recovery deal** (`DealEvent.historical`, from `RequestHistDeals`) fires exactly as a live one:
trade-id dedup books it once, and a snapshot correction books no deal, so a strategy that
books from fills sees it only this way. A hist-deals fetch may also return another
instrument's fills, of orders the snapshot never covered.

## `apply` contract

```python
def apply(state, event, now) -> ApplyResult: ...   # AM.apply; reducer.apply for non-snapshot events

@dataclass
class ApplyResult:
    order: Order | None = None              # status changed -> on_order(order, change)
    order_change: OrderChange | None = None # paired with order
    deal: Deal | None = None                # new deal applied -> on_execution + downstream fill consumers
    position: Position | None = None        # position changed -> on_position_change
    positions: list[Position] = []          # snapshot-reconciled positions -> on_position_change per entry
    balance: Balance | None = None          # balance push applied -> internal visibility only, NO strategy callback
```

- The reducer **mutates state and returns the result**; it fires no callbacks (testable
  without a strategy; a raising callback stays away from state mutation). Snapshot events
  don't go through the reducer at all — `AccountManager.apply` routes them to
  `Reconciler.on_snapshot`, which collects the reconciled positions into `result.positions`.
- The **ProcessingManager** fires callbacks from the result, error-isolated.
- **None-as-suppress:** an empty result means the AM suppressed the event (late/
  duplicate/terminal/unknown/deduped funding/stale snapshot — already logged) and nothing
  fires. Each set field fires its callback: `order` + `order_change` → `on_order`,
  `deal` → `on_execution` (plus downstream fill consumers, historical recovery deals
  included), `position` / each of `positions` → `on_position_change`.
  `BalanceUpdateEvent` fires nothing strategy-side either way (see Strategy callbacks).

## Reconciler

Split along the logic-vs-orchestration line: the **`Reconciler`** (pure — `reconciler.py` +
`diffs.py`) owns snapshots end-to-end (diff + apply + tasks + venue figures) and returns a
`list[Action]`; the **`AccountManager`** drives the ticks, routes events into the Reconciler,
and executes its actions (every connector call). `reconcile.py` keeps only the shared
`transition` chokepoint + `fill_qty_epsilon` + `liveness_overdue`.

> Full detail — the Differ atoms, the task FSMs (`ResolveMissingOrder` / `AwaitOrderConfirm` /
> `ConfirmPositionBySnapshot`), and the Mermaid diagrams — lives in
> **`reconciliation-redesign.md`**. This section is the summary.

### Snapshot reconcile (Reconciler.on_snapshot)

1. **as_of ratchet** — a snapshot at/before the last applied one is dropped wholesale.
2. **Differ.diff(state, snapshot)** → a flat `list[Diff]`; each atom is applied in its own
   `try/except` (one bad atom can't abort the rest), then venue figures last.
3. **Orders** — `OriginalOrderMissing → _recover_order` (framework prefix → `RECOVERED` keeping
   the cid, else `ext:<venue_id>` → `EXTERNAL`); a since-completed order we hold terminal is
   *not* re-recovered. `LocalOrderMissing → ResolveMissingOrder` task (wait → fetch status ≤ n →
   resolve via the real event, or give up by routing `OrderLostEvent`). `OrderFieldMismatch →
   _reconcile_order` (fix status/filled in-mem, route `OrderPartiallyFilledEvent`).
   `TerminalOrderOpen` (an order we hold terminal, retained or evicted, that the venue lists
   open past the grace window) → `RequestCancel` with the venue's ids; our terminal status
   stands and the order's fills book as late deals. Only for a `FRAMEWORK` order (a recovered
   or external one may be another instance's), and never when the manager is read-only
   (`AccountManager(read_only=...)`, from `live.read_only`). Only full snapshots list orders.
4. **Positions — surgical** (`reconcile_position_from_snapshot`): snapshot is authoritative for
   size/avg-price/margin/mark **only**; `r_pnl`/commissions/funding always survive. A size diff
   spawns `ConfirmPositionBySnapshot` and stamps a per-instrument **venue-clock watermark**: a
   later deal at/under it books **realize-only** (r_pnl, no size/balance move) — this replaces the
   old covered-quantity *deficit*. Missed deals are recovered via `RequestHistDeals`
   (`since = watermark − 2s`), pushed back as `DealEvent(historical=True)` → booked once and fired
   like a live deal (`on_execution`, downstream consumers, `on_position_change`), materialized as a
   terminal audit order when unknown (never an `ACCEPTED` phantom). A local position absent from an observed snapshot →
   flatten (keeps accounting).
5. **Balances** — overwrite (identity-preserving) under a **1-cent absolute tolerance** (sub-cent
   margin/PnL drift doesn't reconcile), except a currency whose WS-push `as_of` ≥ the snapshot's
   `as_of` (push-wins tie-break). **Venue figures** — set when present; absence keeps the prior capture.

### Ticks & sweeps

`AccountManagerConfig` (defaults), tunable via the `live.account_manager` YAML block (1:1 onto the
dataclass): one **reconcile heartbeat** `reconcile_tick_interval_ms`=2000 drives
`Reconciler.on_tick` (the snapshot due-timer `snapshot_interval_ms`=30000 + the order/position task
nudges) **and** the terminal-eviction sweep — it replaces the old separate inflight + snapshot
ticks. `snapshot_grace_ms`=5000 (Differ grace); `missing_order_wait_ms`/`order_confirm_wait_ms`=5000
+ `_retries`=5; `position_confirm_wait_ms`=2000; liveness check every 5s (unready 30s → `reconnect()`);
terminal retention 30s, history ring 10k.

- Ticks register via `pm.schedule` in `set_processing_manager` (the AM↔PM cycle — late, idempotent),
  on the processing thread, preserving the single-mutator invariant.
- **Give-up = routed event.** A `ResolveMissingOrder`/`AwaitOrderConfirm` task that exhausts its
  fetches terminalizes to `LOST` by routing `OrderLostEvent` through `pm.process_event` (the same
  path venue events take); the AM never calls the strategy directly.
- **Terminal eviction is not tick-dependent:** `AccountManager.apply` runs an opportunistic sweep
  once `terminal_retention` elapses — paper/backtest (no ticks) and `reconcile_tick_interval_ms=0`
  still evict; live additionally sweeps from the reconcile tick.
- Liveness: a failed/raising `reconnect()` keeps the unready timestamp, so the next tick retries
  instead of restarting the full threshold.

## Connectors (IConnector)

One protocol (`core/connector.py`): `submit_order`, `cancel_order` / `update_order` /
`request_order_status` (addressed by **either id** — the connector picks the id the venue
accepts), `request_snapshot`, `is_ws_ready` / `reconnect` / `connect` / `disconnect`,
`make_client_id`, `set_instrument_leverage` / `set_margin_mode`, `convert_currency`. Live
connectors resolve via the `ConnectorRegistry` (`@connector("name")`) — a new venue is
one IConnector + a registry entry. The connector is a **pure adapter**: its only outbound
surface is `send(event)` on the channel; it holds no AM/PM reference. Connectors stay
dumb — the reducer correlates deals to orders, absorbing split-stream stitching.

### Cash conversion (`convert_currency`)

The one venue write that is **not** an order. It swaps currencies on the venue's own market
for the pair (`USDC/USDT`, bought or sold depending on which side the caller is spending) and
is never registered with the AccountManager: no order, no position, no deal — the change
reaches the framework only as the balances of the next snapshot, which the connector requests
itself once something fills. Modelling it as a trade would misfile it everywhere downstream:
`gross_leverage` sums every position's notional, the reconciler sees a local position the
venue's positionRisk never reports (`LocalPositionMissing` → a synthesized close), and a
strategy that closes unhedged positions would convert straight back.

**It does not block.** `convert_currency` returns a conversion id and fires the venue round
trip on the exchange loop, so the ProcessorThread keeps draining its queue — fills and quotes
never queue behind a cash swap. The outcome comes back as a `CurrencyConversionEvent`, which
`ProcessingManager.process_event` routes to `IStrategy.on_currency_conversion`. The event is
deliberately **not** an `AccountMessage`: that marker is what `AccountManager.apply()` accepts,
so staying off it is the structural guarantee that a conversion never becomes an order.

**Exactly one record per accepted call** — `FILLED` / `PARTIAL` / `UNFILLED` / `FAILED`, the
last carrying `failure_reason`. Failures ride the same callback rather than `on_error`: a
caller clearing a pending flag must not have to watch two paths, or a refusal leaves it
pending forever. Only argument mistakes (non-positive amount, a currency into itself) raise
synchronously; anything venue-dependent — an unlisted pair, a notional below the market's
floor, a venue refusal — arrives as a `FAILED` record, since resolving those needs the
markets loaded.

Exactly ONE IOC attempt, never retried: nothing rests on the book, so the record is the whole
outcome and there is nothing to cancel or reconcile, and only the caller knows how much it
still needs once the balances have moved. `limit_price` bounds the fill absolutely (the guard
that holds when a stablecoin depegs); `max_slippage_bps` only bounds it relative to a book a
depeg has already moved. The default in `ChannelEmitter` raises `NotImplementedError`, so a
venue with no cash market — simulation included — stays conformant without implementing it.

### Rejection boundary

Framework-side rejections (bad params, quote unavailable, below min-notional, read-only)
**raise synchronously** from submit/cancel/update so the caller sees them immediately.
Venue verdicts (insufficient funds, post-only crossing, rate-limit, auth, generic
exchange error) are **caught and emitted** as OrderRejected/Cancel/UpdateRejected events
on the channel — never raised — even when the venue returns them as a synchronous REST
error.

On the TradingManager side, a synchronous raise after the optimistic local transition is
rolled back, not stranded: `trade()` removes the phantom order and re-raises;
`cancel_order` / `update_order` route a synthetic Cancel/UpdateRejectedEvent through the
PM (same shape as the reconcile give-up — reverts PENDING_* via `pre_pending`, fires the
error-isolated STILL-ALIVE warning) and then re-raise to keep the synchronous-failure
contract.

### connect / reconnect contract

- **Case 1 — `connect()`:** start the WS account-event subscription and emit the initial
  snapshot, which seeds/reconciles AM state against venue truth at startup.
- **Case 2 — exchange recreation:** the old WS stream is dead; restart the subscription
  against the fresh exchange and pull a snapshot to resync the AM after the gap.

Read-only connectors keep the read surface alive (account events + snapshots flow);
write methods raise.

## Runtimes & wiring

- **Live:** runner builds connectors via the registry, the AM (with per-exchange base
  currencies + TCCs), then the context; `set_processing_manager` closes the AM↔PM cycle.
- **Paper + backtest:** `SimulatedAccountManager` — same apply path, no asyncio, no WS,
  no ticks (`set_processing_manager` is a no-op; the simulated connector feeds the OME
  through the `IMarketDataSink` protocol). Venue figures are never set → always derive.
- **Restoration/seeding:** the only sanctioned out-of-AM mutation paths are AM-level
  `seed_position` / `seed_balance` (restored state, initial paper capital; skip-unknown-
  exchange) and `adjust_balance` (simulated transfer legs). `AccountState` mutators are
  never called from outside the AM.
- **Unbounded channel:** `CtrlChannel` reverted to an unbounded queue — account events
  must never be dropped, and with no bound the typed-drop-protection question is moot.

## Divergences from PR #302

Sanctioned departures, detailed in the sections above:

1. `client_order_id` / `venue_order_id` naming (PR: `client_id`/`venue_id`).
2. `OrderStatus.is_pending` exists (classification only; revert still via `pre_pending`).
3. PENDING_CANCEL-on-accept guard (and snapshot-side pending guard).
4. Flat `AccountSnapshot` (`as_of` + flat venue figures on the event).
5. `get_position` materializes an empty Position for known instruments (consumers expect
   an object, not None) — a mutating read, which is what forced D3 (fit/warmup inline).
6. Terminal-but-retained and post-eviction (late) deal booking, deduped by the booked-trade table.
7. Unprefixed (public) `AccountState` mutators, framework-internal by contract.
8. Events in `core/events.py`, not in the `account_manager` package.
9. Snapshots owned by a pure `Reconciler` (Differ + task engine), not the reducer.
10. Funding payments as account events with bucketed dedup.
11. Per-order transition audit + per-status counters.
12. `AccountManagerConfig` + the single reconcile tick (+ liveness) + the apply-path eviction sweep.
13. `SimulatedAccountManager` for paper/backtest.
14. Restoration/seeding via AM-level `seed_*`/`adjust_balance`.
15. Unbounded channel instead of bounded-with-drop-protection.
16. Cancel/update synchronous-raise contract: synthetic reject through the PM + re-raise.
17. Order recovery via temporal tasks (`ResolveMissingOrder` → fetch → LOST give-up).
18. Surgical position reconcile (local accounting survives) + venue-clock realize-only watermark.

## Deferred / open

- **`on_reconcile_complete(ctx, ...)`**: snapshot order-corrections stay callback-silent
  beyond the per-position `on_position_change` fan-out (`ReconcileDiff` was deleted in the
  reconciler redesign). If a strategy-facing summary of a reconcile is wanted, the Reconciler
  would surface it (e.g. on `ApplyResult`) for the PM to fan out.
- **Venue figures beyond Binance/OKX**: Binance and OKX snapshot legs extract venue
  figures; Bitfinex is documented derive-only (figures absent from `fetch_balance`);
  other venues derive (sound fallback).
- **Real multi-currency `conversion_rate`**: currently 1.0 — see the single-base-currency
  limitation under Capital/margin (COIN-M and non-base-quoted instruments out of scope).
- **Cancel+recreate update fallback**: `_update_via_cancel_recreate` raises NotSupported
  (fail-safe: rejects before canceling); all current target venues have `editOrder`, so
  it is unreachable until a venue without it is onboarded.
- **Binance SPOT cid-only edits**: the empty-id scrub override covers the futures path
  (`edit_contract_order_request`); spot's `edit_spot_order_request` still sends
  `cancelOrderId=""` for cid-only edits — graceful venue reject; override when spot
  trading matters.
- **`set_instrument_leverage` / `set_margin_mode` delegation**: connector methods exist
  but are unwired from the strategy surface; the AM returns neutral per-instrument
  settings until venue-sourced leverage/margin-mode is held in `AccountState`.
- **Lighter plugin port**: the external Lighter connector plugin targets the removed
  `IBroker`/`IAccountProcessor` registry API and must be ported to
  IConnector + ConnectorRegistry before any Lighter deployment.
- **Binance `priceMatch` support**: regressed vs main in the IBroker→IConnector cutover.
  The generic submit path forwards the `priceMatch` option but keeps `price` set, which
  Binance rejects — restoring it needs main's rule that `priceMatch` orders are sent with
  the price cleared.
- **Hyperliquid broker port**: main's Hyperliquid-specific broker behavior —
  slippage-priced market orders and order-response enrichment — was dropped in the
  cutover; HL live trading regresses to the generic ccxt path until reimplemented as a
  `CcxtConnector` subclass.

## Order updates: total-quantity contract and amend dialects

`update_order(price=None, quantity=None, ...)` — at least one set, else `ValueError`.
`quantity` is unsigned and always the order's new **TOTAL, including everything already
filled**; the old signed-remaining convention is dropped (the order already knows its
side, so sign carried no information). `quantity <= order.filled_quantity` raises
`ValueError`: on Binance and Gate a shrink-to-or-below-filled is a **documented silent
cancel**, not a resize, so it must be requested as one (`quantity == filled` is
`cancel_order`, not an update). `quantity is None` leaves size untouched — `_adjust_size`
only runs when a quantity is given.

**Dialect table** — no venue-neutral amend exists; each connector owns translating the
framework's total to its wire dialect, in both directions:

| Venue | Native amend | Wire quantity means | Below-filled behavior |
|---|---|---|---|
| Binance UM (`PUT /fapi/v1/order`) | atomic modify, orderId kept | new **total**, `executedQty` preserved | silent cancel (documented) |
| Gate futures (`PUT /futures/{settle}/orders/{id}`) | atomic modify | new **total** "including filled part" (documented) | silent cancel (documented) |
| Hyperliquid (`modify` action) | cancel+replace at the matching engine, new oid, cloid kept | size of the **replacement** (= desired remaining; fills restart at 0) | not documented |

Exchanges declare their dialect via `AMEND_QUANTITY_DIALECT` on the ccxt subclass.
Binance/Gate default to total (passed through verbatim — ccxt already sends it
unmodified). HL-dialect subclasses get `venue_amount = total - order.filled_quantity` on
the way out; on the way back, `OrderUpdatedEvent.new_quantity` always echoes the
**requested total** (or `None`), never a venue-dialect figure — connectors never leak
their wire dialect into the event stream. The framework isn't traded through ccxt-HL
today, but the dialect map exists so the public path doesn't ship an oversize landmine.
On the ccxt-HL path specifically, an amend keeps addressing the OLD venue oid — there is
no re-key from the modify response — so ccxt-HL amend is size-correct but identity-stale;
order identity after amend is only handled by the exchanges-repo plugin.

After a successful `editOrder`, the connector inspects the response status: if the venue
reports CANCELED (the Binance/Gate response to an in-flight fill overtaking the new
total), it emits a truthful cancel event instead of `OrderUpdatedEvent` — the silent
cancel becomes a visible one.

**Reducer clamp invariant:** on update-ack, `quantity = new_quantity if new_quantity is
not None else unchanged`. If the result would be `< filled_quantity` (only reachable via
a race or a buggy connector), the reducer logs an error and clamps `quantity =
filled_quantity` (remaining 0) rather than propagating a negative remaining; the periodic
snapshot/status refetch reconciles afterward. This closes the 2026-08-05 ACE incident,
where an HL amend ack overwrote `Order.quantity` with a remaining-dialect figure while
`filled_quantity` stayed cumulative, driving `remaining = quantity - filled` negative.
`quantity >= filled` now holds unconditionally post-reduce, with a regression test.

**Accepted races** (documented, not defended against):

- **Total-dialect venues (Binance/Gate):** an in-flight fill shrinks the effective
  remaining below what the caller computed → venue under-works or (fill overtakes the
  total) silently cancels. Both outcomes are truthful: fills are fills, and the silent
  cancel is detected and reported as a cancel. No corrupted bookkeeping is possible.
- **Replacement-dialect venues (HL):** an in-flight fill between reading
  `filled_quantity` and the venue processing the modify oversizes the replacement by that
  δ. Bounded by one round trip; identical to today's live behavior; a downstream settle
  trim self-corrects the overshoot. Eliminating it needs a framework cancel+replace that
  reads the cancel-ack's final fill before sizing — the PR #367 orchestration this design
  rejects as not worth its complexity.
- **Pre-existing, now guarded:** after an HL modify the venue counts the replacement's
  fills from zero, so a snapshot that wins the venue-newer race used to clobber cumulative
  `filled_quantity` with that lower figure. Under total semantics an un-guarded clobber
  doesn't just lose history — it OVER-states `remaining` (`total − filled`), feeding an
  over-sized next amend. `_apply_order_snapshot` now adopts `filled_quantity`
  monotonically (never decreases it), closing that hole. The residual is cosmetic:
  `OrderQuantityMismatch` diff noise against the venue's own post-modify figures until
  venue-id-aware adoption (`filled_base` offset — separate snapshot-semantics design)
  lands; still deferred.
