# Data

## Names

A stream is `[source:]table[.column]`. With a column, `d.x` is its `Panel`; without one it is a `Table` with all of them.

| Written in `data()` | What it is |
|---|---|
| `qx.bars("1h", history="60D")` | open, high, low, close, volume, of each instrument's own exchange |
| `"some_perp.funding_1h.funding_rate"` | a column of the lake, by its full name |
| `Stream("open_interest", "1h", how="last")` | a table that each exchange has, on hourly bars, by the last value |
| `Stream("mine:scores.score", history="90D")` | a column of the source that the run calls `mine` |
| `Stream("prices", where={"symbol": "VIX"})` | one value for all instruments |
| `Stream("mine:mood", by={})` | the same, of a table that does not say whose its rows are |

- **`every`** makes bars of any table. It is a length or a schedule: `Session("XNYS")` gives bars from close to close. Without it you get the
  table's own rows.
- **How values add up:** a table says it for each of its columns (volume is a sum, close is the last one). `how` says it for a stream.
  If neither does, it is an error.
- **`history`** is what is read before the start of the run. `RUN.check()` tells when it is too short for the first decision.
- **Whose a row is:** a table's column `instrument`, `symbol`, `base`, `asset` or `coin`. `by` says it for a column with another name.
  Names that match no instrument are told in a warning, and if no instrument has a row it is an error.
- **Columns are read when they are first used.** `columns` reads some together at the start, which is faster.

- **Live, a table has to be offered** by the machine's live data, see [live.md](live.md). It must be one of the run's own exchanges.

`print(qx.tables())` lists the tables there are, and `qx.tables()["binance_perp.funding_1h"]` says what one holds, whose its rows are and
from when to when.

## Sources

| Source | For | `stamps` |
|---|---|---|
| the lake | everything without `name:` before it. A live run may read a fresher copy, see [live.md](live.md) | known by the table's name |
| `qx.Parquet(folder, stamps)` | a file or folder of parquet per table | `"1D"`: a row is dated by the start of its day; `"end"`: by when it was known |
| `qx.Frames({"scores": frame}, stamps)` | pandas frames | the same |
| your own | anything else | see [extend.md](extend.md) |

There is no default for `stamps`, as the wrong one shows a strategy the future.

**Live, a table of your own** without `every` is read again for every decision, and none waits for it. One with bars (an `every`, or a
length as its `stamps`) is refused, as nobody would go on with it.

**Funding is not a stream you have to name.** `load` reads the payments of every perpetual, from `funding_payment` of its exchange. One that
trades for a day or more and has no row there is told in a warning: the run goes on as if it paid nothing.

**What takes long is made outside:** a model is fitted by a program of its own, which calls `Parquet("models", "end").add("fits", frame)`.
The strategy reads that table like any other, live and in a simulation, and no decision waits.

## Instruments

Names are `EXCHANGE:SYMBOL`. An exchange alone as `universe` means everything it listed in the time of the run and its history. A
function `(strategy, start, stop) -> names` chooses, for example those that were members at any time. Ticks and lots come from the
instrument service, fees are those of an account without volume discounts, unless you give `fees=`. For prices of your own give
`qx.Instrument(name, tick=, lot=, maker=, taker=)` in the `universe`: nothing is assumed. What an exchange listed twice under one name
has the rules of the listing at the run's end.

**Pairs and baskets:** `close.log().baskets({"ETH/BTC": {eth: 1, btc: -1}})` is a panel with a column per group, a weighted sum of its
instruments. `d.places([eth, btc])` gives where they stand in the book, and `result.pnl(by=groups)` what each group made. Columns that
are no instruments go into a NamedTuple of their own inside the signals:

```python
class Pairs(NamedTuple):
    z: qx.Floats  # a value per pair


class Seen(NamedTuple):
    pairs: Pairs  # x.pairs.z[p]
    vol: qx.Floats  # a value per instrument: x.vol[i]
    first: qx.Ints  # where the first leg of each pair stands
```

**Quantities are coins,** in orders, positions, books, trades and results, whatever a venue calls a contract: `0.1 * book.total() / book.mark[i]`
is a tenth of the equity on each. `load` turns lots and the sizes of events into coins. So are the bars and what is computed from
trades and books, by the hour or the day. Three things stay in the venue's units:

- the raw tables `trades`, `quotes`, `orderbook_updates_l2` and `liquidations`, when `data` names them as streams. OKX, Gate and KuCoin count
  contracts there, on OKX 0.01 BTC each;
- inverse contracts, each worth `Instrument.multiplier` dollars;
- an instrument of your own with a `multiplier`: its quantities are what you say they are.

## What fills orders

`fills` of a run says it:

| `fills=` | |
|---|---|
| nothing | the finest price bars among the streams |
| `"1min"` | bars of that length, of each instrument's exchange |
| `"px"`, `"mine:prices"` | a stream of the strategy, or a table of your own |
| `("quotes", "trades")`, `("orderbook_updates_l2", "trades")` | events, see [orders.md](orders.md) |

Months of events come in pieces, a file per day, mapped from disk: only what a run reads is in memory.

## On disk

What was read once stays in the cache, up to 100 GB for all runs together (`QX_CACHE_GB`). What was used longest ago goes first. The
key contains the table's version, so other data never looks like the same. `Market.snapshots` has the versions, a saved result
writes them down, and `load(..., catalog=Catalog(snapshots=...))` reads exactly those again, as long as the source still has them.
