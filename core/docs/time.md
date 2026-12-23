# Time

## A row is stamped with its end

Row `t` of any panel was fully known once `t` had passed. The bar from 11:00 to 12:00 is row 12:00. Loading converts tables that
stamp the start, in one place, and every source has to say which of the two it does. So `d.px.close` at 12:00 may be used at 12:00.

- **Another grid:** `x.at(times)` gives the last row that was known at each time. `signals` may return panels on any grid; the engine
  aligns them to the decisions in the same way.
- **Data that arrives late:** a stream's `delay` says how long after its end a row could be read. Tables that say when a row was
  received use that.
- **The coarser bar so far:** `x.so_far("1D")` shows the day as it stood at each finer row. `qx.ta` then counts days:
  `ta.ema(x.so_far("1D"), 20)` is the average of 19 days and today. Functions that count rows refuse such a panel.

## At equal times

A bar's close comes first, then funding, then the settlement of what expires, then the decision, then the report, then the next bar's open.

- **Orders leave when a callback returns,** before time moves. Callbacks never interrupt each other.
- **An amount in a result is of its own row,** `(the row before, this one]`, signed as it changes the equity:
  `price + slippage + funding + fees + transfers + currency` is the change of the equity in every row. `price` is as if orders had
  filled at the price that was seen; `currency` is what a coin did to money kept in it.
- **The report comes before the open of the same time,** so `fills.row` says to which row a fill belongs.

## Two clocks on events

Every trade, quote or book update is used twice: when it happens at the exchange, where it moves queues and fills orders, and when
we see it, where it moves `book.bid` and `book.ask` and calls `on_data`. Between the two lies `latency`.

## Nothing from the future

Three things stand in the way of a look-ahead, and one cannot be caught:

1. `x` holds one row, that of now.
2. `shift` refuses negative rows.
3. `RUN.check()` cuts the data off at random decisions, asks for the signals again and compares. `qx.audit` does it for a market of your own.
4. **Not caught:** data that says it was known earlier than it was, and a universe chosen with hindsight. A whole exchange as
   `universe` gives everything that was listed at the time, also what is gone today.
