# The life of an order

```text
decide ──▶ checked ──▶ on its way ──▶ exchange ──▶ fills or rests ──▶ answer ──▶ book, on_fill
              │         `latency`         │                          `latency`
              ▼                           ▼
        result.refused               result.refused
```

1. **Written.** `orders.market`, `limit`, `stop`, `target`, `quote`, `cancel`, `amend` or a function of `qx.tactics`. Positive buys.
2. **Checked at home.** Quantity and price are rounded to the instrument's grid. Below the lot or the smallest notional it is refused.
3. **On its way** for `latency`. Until the answer is back, `book.qty` does not know, and a replaced quote can still trade.
4. **Checked at the exchange.** No order opens anything while the account's equity is not above zero, or beyond `leverage`. What
   only reduces a position always passes.
5. **Filled, or it rests.** What fills is in `result.fills`, with what it paid over the price that was seen.
6. **Heard of.** `on_fill` gets fills. `on_order` hears the rest: it rests, it ended, or why it was refused.

Every refused order is in `result.refused` with its reason. So is a cancel or an amend of an order that is not there: some are normal, as
a fill can come first, and many mean a wrong id.

## What a callback has

`book` is what we know now. All of it is per instrument, `book.qty[i]`, but for the money.

| `book.` | |
|---|---|
| `qty`, `avg_price`, `opened` | the position, its price, and when it began (ns, 0 when flat) |
| `mark` | the last price |
| `bid`, `ask`, `bid_size`, `ask_size` | the best quotes, in runs on events |
| `resting` | how many of our orders are not done, **also those still on their way** |
| `funding`, `fees` | what they have added so far, so below zero when paid |
| `equity`, `deposits`, `arriving` | by account, in its currency: its money, what was paid or moved in, what is on its way from another |
| `orders_left`, `quotes_left` | how many messages an account may still send |
| `total()`, `now()` | the equity of all accounts together, as of the last decision or fill; the time in ns, as are `qx.HOUR` and `qx.DAY` |

`orders` takes what you want. Each call that makes an order returns its id, `quote` returns nothing.

| `orders.` | |
|---|---|
| `target(i, qty)` | trade to this position at the market. **What earlier market orders will still bring counts**, so the same target at each decision is sent once |
| `market(i, qty)` | trade this much |
| `limit(i, qty, price)` | rests at the price. `reduce=True`: never opens; `post=True`: never takes; `now=True`: what does not fill at once ends |
| `stop(i, qty, price)` | closes at the market once the price is reached |
| `quote(i, bid, bid_qty, ask, ask_qty)` | our whole standing quote |
| `amend(i, order, price)` | what is left goes to another price |
| `cancel(i, order)`, `cancel_tag(i, tag)`, `cancel_all(i)` | |
| `transfer(source, target, amount)` | money between two accounts |

A `tag`, a number or an `IntEnum`, says why an order was sent. `result.fills` shows it. A `fill` has `instrument`, `qty`, `price`, `tag` and
`order`. Bids and asks deeper than the best are `qx.orders.depth(book, i, side, price)`.

**Orders that only reduce** (`reduce=True`, and every stop) trade no more than the position. When it closes or turns, those that reduced it
end. One for the other side stays, so a stop can be sent together with its entry.

**An order on its way:** a limit does not count towards a target. Where that matters, ask `if book.resting[i] == 0` first.

## On bars

- **A market order fills at the next open** with `latency="0s"`, not at the price it was decided on. With `latency=None` it fills at once at
  the last price, which is kinder than any exchange.
- **A `latency` shorter than a third of a bar changes nothing for it:** it still gets that open. Finer `fills` show it for all.
- **What is decided inside a bar, or arrives there later than that, waits for the close:** an order, a cancel, a new price. Whether the
  low or the high came first says how the bar ends, so nothing may use it. What takes then gets the close. An answer to a fill
  (`on_fill`, `on_order`) is no such decision and counts at once. Prices finer than the decisions make this rare.
- **Limits and stops fill inside a bar.** A stop that the open has jumped over gets the open. A resting limit always gets its own price, also
  when the open is better: whoever moved the price through it had to trade with it first. Only an opening auction gives it the better price, on an
  `Instrument` with `auctions=True`, as stocks are. A rising bar goes open, low, high, close, a falling one open, high, low, close. The time of
  such a fill is made up, as nobody knows it: the low and the high stand at one and two thirds of the bar, so in a daily bar at 08:00 and 16:00.
- **Costs** are the fee, `spread_bps`, and an impact that grows with the square root of the size. An order whose spread or
  impact is unknown is refused.

## On events

What is loaded decides how orders are matched, and `result.fidelity` says it: `bars`, `quotes` or `book`.

- **An order that takes walks the levels it finds on arrival.** What it took is gone until the data renews the level. The rest is
  refused with "no liquidity".
- **A resting order joins the end of its level.** Trades at its price move it forward, then fill it. A trade beyond its price fills it
  up to the size traded. Cancels before it move it only with `queue=<power>`.
- **When the other side comes to its price,** it fills no more than what came, once, best price first. With quotes alone a
  better best price counts as all new.
- **`orders.quote`:** a side that does not change keeps its place in the queue and is not sent again.
- **`orders.amend`:** the order joins the end of the queue at its new price.
- **`limits`** says how many messages an account may send. Beyond that orders are refused and the old quote stands; cancels always go.
  `book.orders_left` and `book.quotes_left` say what is left.
- **`protection`** withdraws an account's quotes once they traded too much in a short time, as exchanges do for makers. We hear of it with the
  trade that caused it.
- **`latency`** may be one for each exchange, one there and one back, and may vary with time. Messages of one instrument never overtake
  each other.

## Money

- **It lives in accounts,** each in one currency. `capital={"A": 50_000, "B": 50_000}` gives each exchange its own. `orders.transfer`
  moves it between them; `Transfers` says how long that takes and what it costs.
- **A coin is worth its price.** An `Instrument` with a `multiplier` is worth `multiplier * price`, an inverse one `-multiplier / price`. P&L is the
  change of `qty * worth`.
- **An account kept in a coin** (`Market.rates`) counts at the mark of the instrument that prices the coin.
- **Too little margin closes an account.** For instruments with `tiers`, when its equity is below what the positions need, all its
  orders are cancelled and all positions closed at the last price, as fills with order id `qx.orders.LIQUIDATED`. Equity may end below zero.
- **What expires is settled** at the price in `Market.settlements`, as a fill with order id `qx.orders.SETTLED`. On bars, `load` settles what an exchange
  delists at its last close.
