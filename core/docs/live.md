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
other source takes over. While a connection is lost, or the exchange refuses a new one for now (403, 408, 418, 429 or 5xx), the run
goes on trying and its data are late. A refusal for good, such as 401 or 404, and any other error of the provider end the run. To write a provider, see [extend.md](extend.md).

## Two ways of paper

`fills` of the run chooses, as in a simulation.

| | On bars | On events: `fills=("quotes", "trades")` or `("orderbook_updates_l2", "trades")` |
|---|---|---|
| Orders meet | the live bars | live quotes, or the whole book, and wait in the queue |
| Called | `decide` | `decide`, `on_data`, `on_fill`, `on_order` |
| `latency` | not used | begins when we hear of an event, so give it the whole way to the exchange and back |
| What a stop of the run costs | nothing: the next run reads the bars it missed. Only decisions whose time has passed are left out | what happened in between nobody saw. Resting orders keep their place, the books begin unknown |

**Of Binance** a bar comes through the socket when it is over. One that did not come is asked for ten seconds after its end, since until
then the exchange goes on changing the answer, and never replaces one that came. An instrument of which the exchange has nothing is
not late.

On events the engine of the simulation simply goes on, fed in pieces. On bars each instrument has its own clock, since the bars of one may
come late while the others go on. Real orders will go that way too.

**A decision waits** until every instrument of every stream has its row, 20 seconds at most. After that, instruments without their
row get no orders from this decision and keep their state, and the others go on. With `late() == "hold"` in the strategy nothing is
decided at all, which is a `hold` in the journal. What has been late for an hour is still late, but nothing waits for it any more until
it is back. On events the orders of a decision leave when it is made, `at` in the journal: within a millisecond or so when there is no
row to wait for, where a simulation has no delay at all.

**A decision that is too late is left out.** Is its time to wait over for more than ten seconds, since the run was stopped or its machine
stood still, it is not made, and a `message` says which ones were left out.

**A listing that ends.** On bars a position in it is paid out at its last price when the listing ends, as in a simulation, and its open
orders are cancelled. The run looks for such ends at its start and every 15 minutes. An instrument without trades keeps its last price.

**A new listing.** With an exchange as `universe`, a run on bars also looks every 15 minutes for what is new there. It loads the market with
the new instruments beside the running one, waits until that is as far, and changes over between two decisions, in the way that a restart
goes on from the journal. It trades them from then on as a simulation would. The journal has a `universe` record. When it does not work,
the run stays as it is, says so in a `message`, and tries again. An instrument that has left keeps what it made in the account. On events the
instruments stay those of the start.

**Who is listened to.** Bars come for the whole universe. Quotes, trades and books come only for the instruments that `members(d)` names, for those
that are held and for those with an open order; without `members` for all. So a strategy may choose the 20 largest of an exchange each day and
gets 20 books. A decision first subscribes to its new members, and waits up to five seconds for their first prices. A member that has none by
then is late, as `["events", name]` in the journal, and the others go on. Who is not needed any more is given up after 15 minutes. For
everybody else `book.bid` and `book.ask` are NaN and `on_data` hears nothing, where a simulation has the events of the whole
universe: ask nothing of the book of an instrument that is no member. An action by hand on such a one is refused with "no price".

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
| `shown`, `message` | what the strategy's `shows` and `says` give, after each decision. Also a `message`: orders that were too old to send, decisions that were left out, a record that a sink could not take |
| `action` | when somebody called one |

**Orders are on disk before they go out.** A start asks the venue about those that a stop left in between, and sends what never
arrived. An order older than five minutes is left out, with a `message`. A cancel is sent again however old it is, and ends only
orders older than itself. A strategy that says a target only when it changes stays without it until it says the next one, and
nothing but that message shows it: say targets at every decision.

With `read_only=True`, on bars, a run decides and writes its orders down, and sends none.

**What ran** is in `start`: the strategy's class, its parameters and streams, the versions of the code, and the instruments. When the next
start finds other parameters, streams or versions, it says so in a `message` and goes on. Another strategy is refused. A journal knows
a strategy by the name of its class. One that was renamed or moved says that it is the same:

```python
def saved_as(self) -> str:
    return "Trend"  # the name the class had
```

A part of the `state` that the strategy has no more is told in a `message`, and one that is new begins as `state()` says.

**One run at a time** has a journal: a second one ends at its start. The lock is the file `paper.db.lock` beside it.

**What is kept.** `account` and `health` stay for a week, or until every sink and the copy have them. All other kinds stay for good.

`Store("paper.db").journal("fill")` reads one kind. Amounts have the signs of a result: a fee is negative.

## What stands beside a run

Trading waits for none of these. They share the file with it, so whoever writes to the journal holds the run up meanwhile, and ends it
after a minute.

- **`copy="redis://..."`** keeps all of the run in Redis under its `name`, which must be given. Without the file, on another machine, it goes on from there. A
  run ends when another one takes its name.
- **`sinks=[...]`** get every record: `QuestDB`, `Postgres`, `Streams` (Redis), `Csv` (files), `Slack`. One that is down gets the rest
  when it is back. A record that it can never take is left out, and a `message` says so.
- **`Slack`** tells of the start and the end, of an error, of late data, of refused orders other than those too small, of decisions that
  were left out, and of anything in `health` that is wrong for more than a minute. The same trouble is told once in ten minutes. When
  the disk is full it is told how the run ended all the same. **It cannot tell that the machine is gone:** watch from outside that
  `account` or `health` goes on coming.
- **`control="8080"`** answers over HTTP: `/health`, which fails when the run has stood still for five minutes, `/ready`,
  `/actions`. Every run can be asked for its positions and orders, paused, and
  closed. `@qx.action` adds your own. It takes `application/json`, and nothing that a page in a browser sends.
  **There is no password: every program that reaches the port can trade.**

## What paper leaves out

- **Spread and impact on bars.** Orders fill at the bar's price. A warning says so.
- **Settings of the run,** such as `limits`, `protection` and `leverage`. A warning names those that were given.
- **More than one account on events,** and money that moves between accounts.

## Real orders

Nothing sends them yet. `live/exchange.py` lists what an exchange has to offer, and `live/ledger.py` stands on it:

- each trade counts once, by its id;
- an order without an answer is asked for by an id that we chose, also by the next run;
- positions that the exchange reports never change ours. If one goes on to differ for a minute and a half, the run stops, whatever
  orders rest;
- amounts are counted in lots, so that the parts of an order add up.

Its tests lose, double and delay every message, and end the process at every write and every request.
