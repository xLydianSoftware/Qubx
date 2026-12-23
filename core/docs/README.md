# How it fits together

| Page | What it answers |
|---|---|
| this one | the parts, and what calls what |
| [architecture.md](architecture.md) | diagrams of all of it, and in which order to read the code |
| [glossary.md](glossary.md) | what each word means, in code and docs |
| [time.md](time.md) | what a row's time means, what happens first, how to be sure that nothing sees the future |
| [data.md](data.md) | how data is named, where it comes from, what is kept on disk |
| [orders.md](orders.md) | all that `book` and `orders` have; what becomes of an order, on bars and on events |
| [live.md](live.md) | paper trading, what survives a crash, how to watch a run |
| [extend.md](extend.md) | your own indicator, source, order pattern, sink, exchange |
| [limits.md](limits.md) | what it does not do |

To use it, begin with the [README](../README.md) one level up.

## The picture

```text
   lake · files · frames                                    exchange, live
            │                                                     │
            ▼ load                                                ▼ feed
        ┌────────────────────────── Market ──────────────────────────┐
        │  data: one Panel or Table per stream     prices · funding  │
        └───────┬─────────────────────────────────────────┬──────────┘
                ▼ signals(d), whole tables                │
          x: one array per name                           │
                │ the row of now                          ▼
                ▼                              ┌──── engine (Rust) ────┐
        decide(x, book, orders) ──── orders ──▶│ time · matching ·     │
        on_fill · on_data · on_order ◀─ news ──│ margin · money        │
                                               └──────────┬────────────┘
                                                          ▼
                                        Result (simulation) or journal (live)
```

1. **`load`** reads what the strategy names in `data()` and gives a `Market`. No code knows what a table means.
2. **`signals`** makes named arrays of it: in a simulation the whole history at once, live the recent window at each decision.
3. **`decide`** runs at every decision with the row of that moment, and writes orders. numba compiles it.
4. **The engine** owns the clock, the matching and the money. It knows no indicator, no strategy, no storage and no network.

`Run` is one description of all of this: the strategy, the instruments, the money and the costs. `simulate`, `sweep`, `check` and
`paper` use the same one, and a saved result has it in `about.yaml`.

## A strategy answers methods

The engine calls what a strategy defines and nothing else has a meaning. Its fields are its parameters.

| Method | Called | Gives |
|---|---|---|
| `data()` | before loading | streams by name |
| `schedule()` | at the start | when `decide` is called; None: only events call it |
| `signals(d)` | once in a simulation, at each decision live | a NamedTuple of arrays |
| `state(d)` | at the start, of a `StatefulStrategy` | its memory, a NamedTuple of arrays |
| `decide`, `on_fill`, `on_data`, `on_order` | while the run goes on | orders, written into `orders` |
| `members(d)`, `leaves()` | with the signals | who may be traded when, see [The universe](#the-universe) |
| `wakes(d)` | at the start, with `on_data` | which rows call it |
| `shows(x, book)` | after each decision | numbers to keep, as `result.shown` |
| `late()`, `says()`, `saved_as()`, `axes()`, `tags()` | mostly live | see their help texts |

- **Callbacks see one row.** The engine copies the row of a decision into the arrays of `x`. There is no other row to read by
  mistake, and a simulation reads what a live run would.
- **True and false stay so,** also after `shift`, `at` and `over`; before the first row they are false. Other panels are numbers, NaN
  for what is not known.
- **In compiled code `self` has the parameters that are numbers,** and those of your methods that the callbacks call. They are compiled
  too, once: the machine code is kept on disk, under a fingerprint of all the code it was made from.
- **`simulate(..., compile=False)`** runs the same as plain Python, for a debugger. It must give the same fills, and tests hold it to that.
- **A callback that reads outside an array raises.** That check costs 1 to 2% of a run, and about 20% of one whose small `on_data`
  is called for every quote.
- **`Chain`** writes the methods for you from a list of stages: universe, signal, size, entry, exits. It is a `Strategy` like any other.

## The universe

The `universe` of a run is what the strategy sees; `members` says who of those it may open at each time:

```python
def members(self, d):
    return universe.top(ts.mean(d.px.quote_volume, "30D"), 30)


def leaves(self):
    return "wait"
```

The history of an instrument that comes in is there already. For one that is no member, or no member any more, orders only reduce what is held,
and others are refused as "not in the universe". Entries that rest are cancelled; stops stay. The position itself:

| `leaves()` | It is closed | Orders of the strategy until then |
|---|---|---|
| `"close"`, the default | at the decision that finds it no member, with the tag `LEFT` | none |
| `"wait"` | when the strategy closes it | may reduce it, and one that would turn it closes it |
| `"change"` | when the strategy wants any other position | a market order or a target closes it whole |

It is one function, `membership.confine`, after every callback, in a simulation and live.

## Where the code is

| Folder | What is in it |
|---|---|
| `src/` | the engine. `lib.rs` is what Python sees and `input.rs` what it hands over; `engine.rs` is the clock, `engine/commands.rs` what becomes of an order that was written; `bars.rs` and `ticks.rs` match orders; `venue.rs` is the exchange's side, `book.rs` ours; `margin.rs` is the money at risk |
| `python/qx/` | what a strategy is written with: `strategy`, `panel`, `orders`, `ta`, `tactics`, `chain`; and what runs it: `runs`, `simulate`, `run`, `result` |
| `python/qx/ops/` | statistics over time (`ts`) and across instruments (`cs`) |
| `python/qx/data/` | everything from a table's name to panels |
| `python/qx/live/` | paper trading, the journal, and what stands beside a run |

The first line of every file says what it is for.

## Rules of the code

- **Small files, one idea each.** Names say what a thing is; a comment says only what the code cannot.
- **One way to do a thing, and no second one for when it fails.** A source that is not there raises.
- **Nothing is silent.** A refused order is in `result.refused` with the reason. A missing column is an error that lists those there are.
- **No filler.** An instrument that did not trade is NaN. Who wants a filled series says so.
- **Hot loops are Rust or numba,** parallel where it pays. A claim about speed comes with the command that measured it.
- **Every rule of the engine has a test with numbers checked by hand.**
- **Python 3.12,** `list` and `X | None`, `logging` with a logger per module, ruff at 120 columns.
- **This repo is public:** no names of strategies, bots, hosts, buckets or accounts in code, tests or commits.

## Memory

Arrays of 16 MB and more, numpy's and the engine's, take together at most half of the memory there is (`QX_MEMORY_GB` sets another
limit). The next ones are files without a name beside the cache, so they need free disk. Compiled loops go forward in time with all
instruments together, so such a file is read once and not once per instrument. A sweep measures its first variant and runs as
many threads as fit.
