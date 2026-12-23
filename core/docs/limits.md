# What it does not do

Know these before you believe a result.

## Prices and fills

- **Inside a bar the path is a guess:** open, low, high, close when it rose, open, high, low, close when it fell. A stop and a take inside one
  bar may come in the wrong order. Finer `fills` make this rare.
- **Our orders move nobody.** On events the exchange's data goes on as recorded; on bars the impact is a cost of each order alone, so
  an order cut into pieces looks cheaper than it is.
- **`impact=1` is only the usual order of magnitude.** For small coins it can decide whether a strategy earns at all. Fit it on your fills.
- **On bars, a `latency` within a bar is only roughly shown:** what arrives in its first third gets the open, later the close. A warning says so.
- **The place in the queue is estimated** from the data, which does not show whose orders are cancelled.
- **Orders that only reduce differ by exchange.** Here each may be as large as the position, whatever the others add up to. OKX and Bybit
  shrink or cancel those furthest from the price until all together fit it, and Bybit refuses one while there is no position. Hyperliquid
  cancels one that no longer reduces. Binance's pages do not say what becomes of one whose position turned.

## Accounts

- **A liquidation closes everything at once at the last price.** Exchanges may go step by step, at worse prices.
- **Margin tiers are the same for the whole run,** those you give the instruments.
- **What an exchange delists stays open in runs on events.** On bars it is settled at its last close, on paper too.
- **What was listed twice under one name** has the ticks, lots and fees of the listing at the run's end.
- **Missing funding is told only if there is none at all** for a perpetual that trades for a day or more. A gap in the middle, or a shorter
  run, says nothing.

## Strategies

- **Orders do not know pairs or baskets.** Each is for one instrument, and one leg may fill without the other. `qx.legs.unhedged` measures for
  how long and how much.
- **An order has no time of its own at which it ends.** Cancel it at a later decision.
- **`RUN.check()` tries the length of the history at the first decision only.**
- **It cannot see hindsight** in the list of instruments, or data that was corrected later.

## Live

- **No real orders.** See [live.md](live.md).
- **Paper trades where the machine has live data for,** which without any setting is Binance, prices only. On events it has one account.
- **No money moves between accounts live.** `orders.transfer` ends a paper run with an error.
- **A table of another exchange,** or one for all exchanges such as market caps, cannot be read live.
- **A column that nobody sends is told late,** when `signals` first reads it, unless `data()` names it.
- **A funding payment is known about a minute after its time.** A decision at that very moment does not see it in `book.funding` and in
  the equity; in a simulation it does.
- **What happens while a connection is lost, or a run is stopped, nobody sees.** On events, orders that take are refused with "no liquidity"
  until the books are back. Resting orders miss the trades of that time and get none of them later. In the first second after, events may
  come most of a second late.

## Machines

- **Written and tested on Linux.** The files that stand in for memory have not been tried on macOS.
- **The first run of a new strategy compiles,** from seconds to about a minute. The next ones read the machine code from disk.
