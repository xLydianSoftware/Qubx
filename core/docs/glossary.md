# Glossary

A draft. One word for each thing, in code, docs and messages. A new term is agreed here before it is used.

## What is traded

| Term | Meaning | Not |
|---|---|---|
| **instrument** | anything that can be traded: a stock, a perpetual, a future, an option, spot, a currency pair, a tokenized asset | coin, ticker, asset, contract |
| **kind** | which of these an instrument is | type |
| **name** | the full name of an instrument, `EXCHANGE:SYMBOL` | |
| **symbol** | the part of a name after the colon | ticker |
| **exchange** | where an instrument is listed, the part of a name before the colon: `NASDAQ` in `NASDAQ:AAPL` | |
| **venue** | whom we send orders to and who holds the account: an exchange, or a broker such as Interactive Brokers for many exchanges | connector, broker |
| **underlying** | what a derivative follows; instruments with the same one can hedge each other | base, coin |
| **quote currency** | what a price is in | |
| **universe** | the instruments that a run sees | |
| **member** | an instrument that the strategy may open now | active, tradable |
| **session** | the hours in which an exchange trades, with its holidays; perpetuals have none | |

## How much

| Term | Meaning | Not |
|---|---|---|
| **quantity**, `qty` | in units of what the price is for: shares, barrels, bitcoin. Positive buys, negative sells. Quantity times price is the notional | size, amount, coins |
| **contract** | only the unit in which a venue counts derivatives; its connector translates | as a word for an instrument |
| **lot**, **tick** | the smallest step of a quantity and of a price | |
| **notional** | what a quantity is worth at a price | value, volume |
| **weight** | a position's notional as a share of the equity | allocation, size |
| **mark** | the price at which a position is valued now | |

## Trading

| Term | Meaning | Not |
|---|---|---|
| **order** | what we send | |
| **fill** | a part of our order that was traded | trade, execution, deal |
| **trade** | what others traded, as an exchange publishes it | |
| **position** | what we hold of an instrument now; **long**, **short** or **flat** | holding |
| **trip** | a position from flat to flat | trade |
| **refused** | an order that did not trade, and why | rejected, skipped |
| **maker**, **taker** | an order that waited in the book, or one that met another there | |

## Money

| Term | Meaning | Not |
|---|---|---|
| **account** | money at a venue, in one currency, that its positions share | wallet |
| **capital** | what a run starts with | |
| **equity** | what an account is worth now, open positions included | balance, NAV |
| **fee**, **spread**, **impact** | paid to the venue; half the distance of bid and ask; how far our own order moves the price | slippage, for all of them |
| **cashflow** | what a position pays or gets while it is held: **funding** of perpetuals, **dividends** of stocks | |
| **settlement** | how an instrument that expires ends, with its last price | |

## Data and time

| Term | Meaning | Not |
|---|---|---|
| **source** | where history or live data come from | provider, storage |
| **table** | data as a source keeps them, a row per instrument and time | dataset |
| **stream** | what a strategy asks for: a table, the length of its bars, and how far back | subscription |
| **panel** | one column of numbers, a row per time and a column per instrument | frame, matrix |
| **bar** | open, high, low, close and volume of a time span; its time is when it **ended** | candle |
| **event** | a quote, a trade or a change of the order book, at its own time | tick |
| **late** | data that are not there when a decision is due | stale |

## A strategy

| Term | Meaning | Not |
|---|---|---|
| **strategy** | a class that says which data it reads and what it does | bot, model |
| **signal** | a number that a decision reads, for an instrument at a time | feature, factor |
| **decision** | the moment at which `decide` runs | rebalance, step |
| **run** | a strategy with its universe, capital and costs | |
| **simulation**, **paper**, **live** | on history; on live data with invented money; with real money | backtest, dry run |
| **bot** | a run that a platform keeps alive | |
| **journal** | what a paper or live run writes down, and starts again from | log |
