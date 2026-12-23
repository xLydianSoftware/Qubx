# The architecture in pictures

Five pictures, from the whole to one order, and a way to read the code. The rules behind them are in [README.md](README.md).

## 1. The parts

Arrows say who uses whom. The engine and the strategy know nothing of storage and networks.

```mermaid
flowchart TB
    subgraph yours["You write"]
        S["Strategy<br/>data · schedule · signals · decide"]
        R["Run<br/>strategy + instruments + money + costs"]
    end
    subgraph data["qx.data"]
        C["catalog<br/>finds tables by name"]
        L["loader<br/>streams to a Market"]
        K[("cache on disk")]
        T["Tail<br/>the market up to now"]
    end
    subgraph core["The core"]
        P["Panel · Table · Market"]
        O["ta · ops<br/>indicators, statistics"]
        G["run.py<br/>engine and strategy take turns"]
        E["engine, Rust<br/>clock · matching · money"]
    end
    subgraph live["qx.live"]
        LO["loop · ticking<br/>wait, then decide"]
        J[("journal<br/>one SQLite file")]
        B["copy · sinks · control"]
    end
    RES["Result"]
    SRC["lake · files · frames"]
    FEED["live data"]

    R --> S
    S --> O --> P
    R -- simulate --> L --> C --> SRC
    L --> K
    L --> P
    R -- simulate --> G --> E
    G --> RES
    R -- paper --> LO --> T --> L
    FEED --> T
    LO --> E
    LO --> J --> B
```

## 2. A simulation

`signals` runs once, over the whole history. After that the engine has the clock, and calls the strategy only when there is something to
answer.

```mermaid
sequenceDiagram
    participant R as Run.simulate
    participant D as qx.data
    participant S as Strategy
    participant E as engine (Rust)
    R->>S: data()
    S-->>R: streams by name
    R->>D: load(streams, instruments, start, stop)
    D-->>R: Market
    R->>S: signals(market)
    S-->>R: arrays, a row per time
    loop until the end
        E->>E: next price, arrival, payment
        alt the schedule says so
            E->>S: decide(x, book, orders)
        else something was filled
            E->>S: on_fill(fill, x, book, orders)
        end
        S-->>E: orders
    end
    E-->>R: Result
```

## 3. A run on paper

The same `signals` and `decide`, on a window that moves. Trading waits for nothing on the right.

```mermaid
flowchart LR
    F["Feed<br/>bars, funding"] -- pushes --> T["Tail<br/>history + what came"]
    T --> G{"Gate<br/>is all there?"}
    G -- "yes, or 20 s are over" --> S["Session<br/>signals, then decide"]
    S -- "1. written down" --> J[("journal")]
    J -- "2. sent" --> O["Outbox"] --> V["Paper<br/>fills on live bars"]
    V -- fills --> J
    subgraph beside["Beside it, in threads of their own"]
        C["copy: Redis"]
        N["sinks: databases, Slack, files"]
        H["control: HTTP actions"]
    end
    J --> C
    J --> N
    H -. "asks, acts between decisions" .-> S
```

An order is on disk before it leaves, so after a crash the next run knows what may have been sent and asks. With `fills` of quotes or
trades, `ticking.py` takes the place of `loop.py`: it feeds what happens into the engine of a simulation, a piece at a time.

## 4. One order

```mermaid
stateDiagram-v2
    [*] --> Written: decide writes it
    Written --> Refused: below the lot, no price
    Written --> OnItsWay: rounded to tick and lot
    OnItsWay --> Refused: no margin, post-only would take
    OnItsWay --> Resting: its price is not reached
    OnItsWay --> Filled: it takes
    Resting --> Filled: the market comes to it
    Resting --> Ended: cancelled, or nothing left to reduce
    Filled --> [*]: book, then on_fill
    Refused --> [*]: result.refused says why
    Ended --> [*]
```

## 5. What happens first at equal times

```mermaid
flowchart LR
    A["orders arrive"] --> B["prices, up to a bar's close"] --> C["data rows<br/>on_data"] --> D["answers<br/>on_fill"] --> E["funding"] --> F["decide"] --> G["report"] --> H["the next bar opens"]
```

So a decision at 12:00 sees the bar that ended at 12:00, and its order meets the open that follows.

## Reading the code

Each step stands on the one before. The first line of every file says what it is for.

| Step | Read | You then know |
|---|---|---|
| 1 | `python/qx/strategy.py`, `orders.py` | all that a strategy can say, read and send |
| 2 | `python/qx/panel.py`, `market.py` | what `d.px.close` is |
| 3 | `python/qx/runs.py`, `simulate.py`, `run.py` | the way from `RUN.simulate` to the engine and back |
| 4 | `src/engine.rs`, then `src/bars.rs` | the clock, and how an order meets a bar |
| 5 | `python/qx/data/loader.py`, `catalog.py` | how a name becomes data |
| 6 | `python/qx/live/loop.py`, `session.py`, `outbox.py` | a decision on paper, and what a crash leaves |
| 7 | `src/venue.rs`, `ticks.rs`, `python/qx/live/ticking.py` | quotes, queues and order books |

**To watch it run,** give the run `settings={"compile": False}`, set a breakpoint in `decide` and call `RUN.simulate("2025-01-01", "2025-02-01")`:
that is plain Python, and the call stack shows steps 1 to 3. `tests/test_bars.py` has every rule of step 4 as a few lines with numbers checked by hand.
