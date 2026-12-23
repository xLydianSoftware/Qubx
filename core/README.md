# qx: one idea, from data to paper trading

You write a strategy once, as a class. The same class is simulated, swept, compared and traded on live prices. This page
takes one idea all the way: follow the trend of three coins. How it works is in [docs](docs/README.md).

## Install

You need [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs). In this folder:

```bash
uv sync --extra lake --extra live
```

Prices come from an Iceberg lake and contract specifications from an instrument service. Set where they are, with
`QUBX_ICEBERG__R2__URI`, `..__WAREHOUSE`, `..__TOKEN`, `QUBX_INSTRUMENT_LOOKUP__URL` and `..__TOKEN`. What was read once
stays on your disk, up to 100 GB for all runs together (`QX_CACHE_GB`); what was used longest ago is deleted first.
Without a lake, start from [your own prices](#your-own-prices).

## Write the idea

Save this as `trend.py`:

```python
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import qx
from qx import bars, ta


class Seen(NamedTuple):
    """What `decide` reads."""

    side: qx.Floats


@dataclass(frozen=True)
class Trend(qx.Strategy[Seen]):
    """Long while the fast average is above the slow one, short while it is below."""

    fast: int = 24
    slow: int = 240
    size: float = 0.3  # of the equity, in each coin

    def data(self) -> dict[str, qx.Stream]:
        return {"px": bars("1h", history=f"{6 * self.slow}h")}

    def schedule(self) -> qx.Schedule:
        return qx.Every("1h")

    def signals(self, d: qx.Market) -> Seen:
        close = d.px.close
        return Seen(side=np.sign(ta.ema(close, self.fast) - ta.ema(close, self.slow)))

    def decide(self, x: Seen, book: qx.Book, orders: qx.Orders) -> None:
        for i in range(len(book.qty)):
            side = x.side[i]
            if side * book.qty[i] <= 0:
                orders.target(i, side * self.size * book.total() / book.mark[i])


COINS = ["BINANCE.UM:BTCUSDT", "BINANCE.UM:ETHUSDT", "BINANCE.UM:SOLUSDT"]
RUN = qx.Run(Trend(), COINS, capital=100_000, settings={"spread_bps": 1.0})
```

- **The fields** are the parameters. Everything else is a method that the engine calls.
- **`data`** says what the strategy reads: hourly bars, and enough of them before the first decision for the slow average.
- **`schedule`** says when it decides: every full hour.
- **`signals`** works on whole tables, a row per hour and a column per coin.
- **`decide`** turns the row of now into orders, so `x.side[i]` is one number. `book.qty` is what you hold,
  `book.total()` your equity, `book.mark` the last prices. It is compiled: of `self` it reads the parameters that are
  numbers, and it calls your other methods and functions with `@njit`.
- **The types** are for your editor and for a type checker such as `ty`: a misspelt `x.sied` or `book.qyt` shows before
  anything runs. A strategy that remembers something is a `StatefulStrategy[Seen, State]`: see
  [examples/cross_maker.py](examples/cross_maker.py).
- **`Run`** adds the coins, the money and the costs. Orders fill at the next bar's open. They pay the exchange's fees,
  the spread given here, and more the larger they are.

## Look at the data

```python
from trend import RUN

market = RUN.market("2024-01-01", "2024-01-03")
print(market.px.close.frame().tail())
```

Rows are stamped with the time a bar ended, so row 12:00 is what you knew at 12:00. The table begins 60 days before the
start, as the strategy asks for that much history. What `decide` will read, a row per decision:

```python
print(RUN.signals("2024-01-01", "2024-01-03").side.frame().tail())
```

## Check it, then simulate

```python
print(RUN.check())
result = RUN.simulate("2022-01-01", "2024-01-01")
print(result)
```

`check` runs five recent days and raises on what would spoil a long run: a stream without data, a signal that sees the
future, orders that are all refused. The simulation printed this:

```text
Trend(fast=24, slow=240, size=0.3)
terms        impact=1.0, latency=0s, spread_bps=1.0
period       2022-01-01 00:00:00 to 2024-01-01 00:00:00, filled on bars
equity       100,000 to 209,002, +109.0%
a year       +44.6%, Sharpe 0.96, max drawdown -31.4%
positions    0.85x the equity, 0.31x traded a day, 391 fills, 0 refused
trips        388 closed, 26.5% won, average win +4,378, average loss -1,274, half within 2 days 23:30:00
P&L          price +150,184, slippage -10,096, funding -14,731, fees -16,354
instruments  BINANCE.UM:SOLUSDT +115,592, BINANCE.UM:BTCUSDT +1,365, BINANCE.UM:ETHUSDT -7,954
```

Nearly all of it is SOL. Every amount in a result belongs to the time of its own row and is signed as it changes the
equity: fees are negative, and the parts of a row add up. So a sum over any rows is right, and a curve is a `cumsum`:

```python
parts = result.pnl()  # a row per day, a column per part
print(result.pnl(by="year"))  # or "month", "instrument", "account"
print(result.between("2023-01-01", "2024-01-01"))  # a part of a run is a result too
```

`result.trips()` has a row for each time a coin was held: from when to when, the most held, what it made after fees and
funding, and the tags of the first and last fill. `result.equity`, `result.positions()` and `result.fills` are tables,
`result.metrics` has the numbers above, `result.refused` says why an order was not taken, and `result.plot()` draws it
all (`uv sync --extra plot`).

## Try other parameters

Parameters that only `decide` reads cost least: the variants then share one set of signals.

```python
table = RUN.sweep({"fast": [12, 24, 48], "slow": [120, 240, 480]}, "2022-01-01", "2024-01-01")
print(table[["return_pa", "sharpe", "max_drawdown", "fills"]])
```

```text
           return_pa    sharpe  max_drawdown  fills
fast slow
12   120    0.383180  0.871423     -0.314335    751
     240    0.355115  0.830135     -0.325941    556
     480    0.857586  1.452928     -0.328770    328
24   120    0.327566  0.794350     -0.316411    563
     240    0.445692  0.961010     -0.314329    391
     480    0.738569  1.316211     -0.367541    241
48   120    0.316877  0.778702     -0.387807    411
     240    0.469102  0.992235     -0.353965    263
     480    0.500564  1.021435     -0.428525    179
```

The slower average did better, but the best of nine is partly luck. Judge it on years that did not choose it.

## Save and compare

```python
from dataclasses import replace

import qx

slower = replace(RUN, strategy=replace(RUN.strategy, slow=480))
RUN.simulate("2024-01-01", "2026-01-01").save("runs/slow-240")
slower.simulate("2024-01-01", "2026-01-01").save("runs/slow-480")
print(qx.compare("runs/slow-240", "runs/slow-480"))
```

A saved run is a folder: `about.yaml` with the settings, the versions of code and data and the metrics, and a parquet
file per table. `qx.Run.load("runs/slow-480")` gives the run back, to repeat or to vary. The comparison begins with what
was set differently, then what came of it:

```text
set differently:
                       a    b
run.parameters.slow  240  480

                       a           b      change
return_pa         0.0472      0.3325      0.2853
sharpe            0.3242      0.8684      0.5443
max_drawdown     -0.3223     -0.3218      0.0006
...
of 627 fills 3 have the same quantity in both, 3 also the same price
```

The slower one is ahead here too, and both did worse than in the years before. The coins themselves were picked in
hindsight. With `"BINANCE.UM"` instead of a list you get everything that was listed at the time.

## Trade it on paper

```python
RUN.paper("paper.db", duration="6h")
```

This connects to Binance's public feed, no account needed (or to what `live_data` in your settings names, see
[live.md](docs/live.md)), and decides every hour for six hours. Every decision, order
and fill goes into `paper.db`:

```python
import pandas as pd
from qx.live.store import Store

decisions = pd.DataFrame(Store("paper.db").journal("decision"))
print(decisions.assign(time=pd.to_datetime(decisions.time)))
```

A run that ended, by a crash or by you, goes on when it is started again with the same journal: it has its positions,
orders and memory. On bars it ends as if it had not stopped, save for the decisions whose time has passed.
A decision and its orders are on disk before an order goes out, so none is sent twice, and one that a crash held back goes
out at the next start. After five minutes it is too old: it is left out, and a `message` in the journal says so. With
`read_only=True` a run decides and writes its orders down, and sends none.

Paper orders meet the live bars as in a simulation and pay fees and funding, but no spread and no impact; a warning says
so at the start.
With `fills=("quotes", "trades")` or `("orderbook_updates_l2", "trades")` in the run, orders meet the live quotes or the
whole book instead, wait in the queue, and `on_data`, `on_fill` and `on_order` are called. Give `latency` the time to the
venue and back.
[examples/paper_reversal.py](examples/paper_reversal.py) trades another strategy and then compares its fills with a
simulation of the same hours.

## Live: watch it, talk to it, move it

A strategy says in `shows` what people should see of it, and marks with `@qx.action` what they may ask of it:

```python
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from trend import COINS, Seen, Trend


class Shown(NamedTuple):
    gross: float  # one value
    side: qx.Floats  # one per coin


@dataclass(frozen=True)
class Watched(Trend):
    def shows(self, x: Seen, book: qx.Book) -> Shown:
        return Shown(np.abs(book.qty * book.mark).sum(), x.side)

    @qx.action("Sell a part of every position")
    def reduce(self, book: qx.Book, orders: qx.Orders, share: float) -> str:
        for i in range(len(book.qty)):
            orders.target(i, book.qty[i] * (1 - share))
        return f"sold {share:.0%}"


run = qx.Run(Watched(), COINS)
result = run.simulate("2025-01-01", "2025-06-01")
print(result.shown.side.tail())
```

A simulation has all of it in `result.shown`, a row per decision. A live run writes it to its journal, and from there it
goes wherever people look:

```python
from qx.live.questdb import QuestDB
from qx.live.slack import Slack
from qx.live.streams import Streams

REDIS = "redis://localhost:6379"
run.paper(
    "watched.db",
    duration="6h",
    name="watched",
    copy=REDIS,
    sinks=[QuestDB("http://localhost:9000", {"bot_id": "watched", "strategy": "trend"}), Streams(REDIS, "watched")],
    control="8080",
)
```

- **`copy`** keeps the whole run in Redis. Started again under the same `name`, on any machine and without the file, it
  goes on with its positions, orders and memory. If another run takes the name, this one ends.
- **`sinks`** get every record: `QuestDB` for dashboards, `Streams` for followers, `Csv` for files, `Postgres`
  for logs, `Slack(token, "watched", "#channel")` for people. Your own is a class with `write(records)`. One that is
  down gets the rest when it is back; trading never waits for it.
- **`control`** answers over HTTP. There is no password, so think before you open it to other machines with
  `"0.0.0.0:8080"`.

```bash
curl localhost:8080/ready
curl localhost:8080/actions
curl localhost:8080/actions/reduce --json '{"params": {"share": 0.5}}'
```

Every run also has `get_state`, `get_positions`, `get_orders`, `close_position`, `close_positions`, `cancel_orders`,
`pause` and `resume`. An action happens between two decisions and is in the journal with its orders.
[examples/live_on_paper.py](examples/live_on_paper.py) is the whole of it in one file.

A model that takes long to fit is fitted by a program of its own, so that no decision waits for it. When it is done, it
adds a row with the time: `qx.Parquet("models", "end").add("fits", frame)`. The strategy reads it as any other table,
`"beta": "my:fits.beta"` with `sources={"my": qx.Parquet("models", "end")}` in the run: every decision sees the last one
there is, and a simulation the one there was.

## Other data

A strategy reads any table by its name: `"funding": "binance_perp.funding_1h.funding_rate"` in `data` makes `d.funding` a
panel, and without the column `d.funding.funding_rate` one of several. This lists the tables, and says of one what
columns it has, whose its rows are and what time it spans:

```python
import qx

print(qx.tables())
print(qx.tables()["binance_perp.candles_1h"])
```

Files and frames of your own have names too, and `qx.tables({"mine": ...})` lists them:

```python
import numpy as np
import pandas as pd
import qx
from trend import COINS, Seen, Trend


class Scored(Trend):
    """The same, but only on days whose score is above zero."""

    def data(self) -> dict[str, qx.Stream]:
        return super().data() | {"score": qx.Stream("mine:scores.score")}

    def signals(self, d: qx.Market) -> Seen:
        return Seen(side=super().signals(d).side * (d.score.at(d.px.end) > 0))


days = pd.date_range("2021-10-01", "2023-01-01", freq="1D")
scores = pd.DataFrame({"date": days.repeat(2), "asset": ["BTC", "ETH"] * len(days)})
scores["score"] = np.random.default_rng(0).normal(size=len(scores))
run = qx.Run(Scored(), COINS[:2], sources={"mine": qx.Frames({"scores": scores}, stamps="1D")})
print(run.simulate("2022-01-01", "2023-01-01"))
```

`stamps="1D"` says that a score is dated by the start of its day, so it is used from the next day on; `"end"` would mean
that it was known at that time. `RUN.check()` prints for every stream when a row is used. `qx.Parquet("folder", stamps)`
reads files, and `help(qx.data.Source)` says how to write a source for anything else. A table without `every` can also
come row by row, to `on_data`: see [examples/any_data.py](examples/any_data.py).

## Your own prices

Prices can be your own too, and then no lake is needed. Name their table in `data`, say in `fills` that this stream fills
the orders, and give each coin as an `Instrument` with its trading rules and fees:

```python
import numpy as np
import pandas as pd
import qx
from trend import Trend

hours = pd.date_range("2024-01-01", "2024-07-01", freq="1h")
prices = pd.DataFrame({"time": hours.repeat(2), "instrument": ["MINE:A", "MINE:B"] * len(hours)})
prices["open"] = 100 * np.exp(np.random.default_rng(0).normal(0, 0.01, (len(hours), 2)).cumsum(axis=0)).ravel()
prices["close"] = prices.groupby("instrument")["open"].shift(-1).fillna(prices["open"])
prices["high"], prices["low"] = prices[["open", "close"]].max(axis=1), prices[["open", "close"]].min(axis=1)
prices["volume"] = 10_000.0


class Mine(Trend):
    def data(self) -> dict[str, qx.Stream]:
        return {"px": qx.Stream("mine:prices", "1h")}


run = qx.Run(
    Mine(),
    universe=[qx.Instrument(name, tick=0.01, lot=0.001, maker=0.0002, taker=0.0005) for name in ("MINE:A", "MINE:B")],
    fills="px",
    sources={"mine": qx.Frames({"prices": prices}, stamps="1h")},  # a row is dated by the start of its hour
)
print(run.simulate("2024-02-01", "2024-07-01"))
```

`fills="mine:prices"` takes the rows of a table that is no stream, such as minutes under a strategy that reads hours. What
an order moves is measured on the `volume` of these prices; without that column say `impact=None`. A coin that a venue
lists goes by its name, also when the prices are yours.

## What `import qx` changes in your process

- **numba** runs on 16 threads at most: `numba.set_num_threads` sets another number.
- **`OMP_WAIT_POLICY`** is `passive` unless you have set it, so OpenMP threads that wait sleep. This holds for every library
  that loads OpenMP after it.
- **Freed memory** stays with the process and is used again, which makes reruns faster: `qx.memory.give_back()` returns it.

## Where to go next

- `help(qx.ta)`, `help(qx.ops.ts)`, `help(qx.ops.cs)`: indicators, statistics over time, and across coins.
- `help(qx.tactics)`: stops, ladders, rebalancing, for use in `decide`.
- `help(qx.chain)`: signals with stops, and books of weights, without writing a `decide`.
- `help(qx.compiled.kept)`: `numba.njit` for a loop of your own in `signals`, compiled once and not in every process.
- `help(qx.load)`: other data, and fills on quotes, trades and order books.
