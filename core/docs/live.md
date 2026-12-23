# Live and paper

`RUN.paper("paper.db", "6h")` trades live prices with paper money. The strategy is the one of the simulation, unchanged.

## Where the data come from

The strategy names tables and never says where they come from. The machine it runs on does, in `~/.qubx/config.json`, next to the lake:

```json
{"live_data": {"provider": "some_name", "stream": "wss://...", "token": "env:STREAM_TOKEN"}}
```

- **`provider`** is what an installed package calls its live data. The other keys are that package's, and it refuses those it does not
  know. Without `live_data` it is `binance`: the public endpoints of Binance, prices only, no account and no settings.
- **In the environment** the same is `QUBX_LIVE_DATA__PROVIDER`, `QUBX_LIVE_DATA__STREAM` and so on, which go before the file.
- **`env:NAME`** stands for what the variable `NAME` has, so that no secret is in the file.
- **History** comes from the lake, or from the provider if it has a fresher one under the same table names.
- **A simulation reads the lake only,** whatever is set here.

What the provider does not offer, an exchange, a table or a column that `data()` names, is refused by name before the run starts. No
other source takes over: while a connection is lost the run connects again and its data are late, and an error of the provider ends the
run. To write a provider, see [extend.md](extend.md).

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

**Any table, not only prices.** `qx.Stream("funding_1h", "1h", history="10D")` works live where the provider offers it, and a decision waits
for its rows as for those of the prices.

**Several exchanges.** On bars, `capital={"A": 50_000, "B": 50_000}` gives each its own account, as in a simulation: an order is refused
when its own account has no equity. A strategy with a leg on each should say `late() == "hold"`, or one leg trades alone when the
other exchange is late. A funding payment changes the equity when the run hears of it. Is that after the decision of the same hour, the
sizes of that decision differ a little from those of a simulation.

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
| `account`, `health` | once a minute: positions with their P&L, and of each account its equity, leverage and what prices, fees and funding made; what is behind, and why |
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
- **More than one account on events,** and money that moves between accounts.

## Real orders

Nothing sends them yet. `live/exchange.py` lists what an exchange has to offer, and `live/ledger.py` stands on it:

- each trade counts once, by its id;
- an order without an answer is asked for by an id that we chose, also by the next run;
- positions that the exchange reports never change ours. If they go on to differ, the run stops.

Its tests lose, double and delay every message, and end the process at every write and every request.
