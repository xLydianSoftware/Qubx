# Live and paper

`RUN.paper("paper.db", "6h")` trades live prices of Binance with paper money. The strategy is the one of the simulation, unchanged.

## Two ways of paper

`fills` of the run chooses, as in a simulation.

| | On bars | On events: `fills=("quotes", "trades")` or `("orderbook_updates_l2", "trades")` |
|---|---|---|
| Orders meet | the live bars | live quotes, or the whole book, and wait in the queue |
| Called | `decide` | `decide`, `on_data`, `on_fill`, `on_order` |
| `latency` | not used | begins when we hear of an event, so give it the whole way to the exchange and back |
| What a stop of the run costs | nothing: the next run reads the bars it missed. Only decisions whose time has passed are left out | what happened in between nobody saw. Resting orders keep their place, the books begin unknown |

On events the engine of the simulation simply goes on, fed in pieces. On bars each coin has its own clock, since the bars of one may
come late while the others go on. Real orders will go that way too.

**A decision waits** until every instrument of every stream has its row, 20 seconds at most. After that, on bars, instruments
without their row get no new orders this time, and with `late() == "hold"` in the strategy nothing is decided at all. On events
such a decision is left out. There its orders leave when it is made, `at` in the journal: within a millisecond or so when there is no
row to wait for, where a simulation has no delay at all.

**The same again as a simulation:** `RUN.paper("paper.db", "6h", seen="seen")` keeps every event in the folder `seen`, about 100 MB an
hour for quotes and trades of a busy coin. On these a simulation does what paper did, order by order:

```python
from dataclasses import replace

import qx
from qx.events import kept

# what the signals look back on
market = qx.load(RUN.strategy.data(), RUN.universe, start, stop, fees=RUN.fees, sources=RUN.sources)
market = replace(market, prices=kept("seen"))
qx.simulate(RUN.strategy, market, start, stop, RUN.capital, latency=RUN.latency)
```

`start` and `stop` are the times of these two in the journal, and the lake must have the bars by then. Decisions that waited for a
row, and funding, which paper pays when it hears of it, are a little later on paper.

## The journal

One SQLite file holds everything about a run. What it did in one step, what it holds and what the strategy remembers are written
together or not at all, so a run may die at any moment. Started again with the same file, it goes on.

| Kind | Written |
|---|---|
| `start`, `stop`, `error` | when it begins, ends, breaks |
| `decision`, `hold` | at each decision, or when none was made |
| `order`, `fill`, `refused` | for each. `order` on bars only |
| `book` | the positions, when a decision finds others than the last one did. On bars only |
| `account`, `health` | once a minute: positions with their P&L; what is behind, and why |
| `shown`, `message` | what the strategy's `shows` and `says` give, after each decision. Also a `message`: orders that were too old to send |
| `action` | when somebody called one |

**Orders are on disk before they go out.** A start asks the venue about those that a stop left in between, and sends what never
arrived. An order older than five minutes is left out, with a `message`. A cancel is sent again however old it is, and ends only
orders older than itself. A strategy that says a target only when it changes stays without it until it says the next one, and
nothing but that message shows it: say targets at every decision.

With `read_only=True`, on bars, a run decides and writes its orders down, and sends none.

`Store("paper.db").journal("fill")` reads one kind. Amounts have the signs of a result: a fee is negative.

## What stands beside a run

Trading waits for none of these.

- **`copy="redis://..."`** keeps all of the run in Redis under its `name`. Without the file, on another machine, it goes on from there. A
  run ends when another one takes its name.
- **`sinks=[...]`** get every record: `QuestDB`, `Postgres`, `Streams` (Redis), `Csv` (files), `Slack`. One that is down gets the rest
  when it is back.
- **`control="8080"`** answers over HTTP: `/health`, `/ready`, `/actions`. Every run can be asked for its positions and orders, paused, and
  closed. `@qx.action` adds your own. **There is no password: who reaches the port can trade.**

## What paper leaves out

- **Spread and impact on bars.** Orders fill at the bar's price. A warning says so.
- **Settings of the run,** such as `limits`, `protection` and `leverage`. A warning names those that were given.
- **More than one account,** and other exchanges than Binance for events and bars.

## Real orders

Nothing sends them yet. `live/exchange.py` lists what an exchange has to offer, and `live/ledger.py` stands on it:

- each trade counts once, by its id;
- an order without an answer is asked for by an id that we chose, also by the next run;
- positions that the exchange reports never change ours. If they go on to differ, the run stops.

Its tests lose, double and delay every message, and end the process at every write and every request.
