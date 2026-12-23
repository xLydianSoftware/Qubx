"""Runs a strategy over a market."""

import logging
from collections.abc import Iterable
from dataclasses import replace
from inspect import get_annotations
from typing import Any

import numpy as np
import pandas as pd

from qx._kernel import Kernel
from qx.events import Events
from qx.market import Limits, Market, Protection, Transfers
from qx.membership import MEMBERS, rule
from qx.memory import roomy
from qx.panel import Panel, Rows, Table
from qx.result import Result
from qx.run import go_on, in_rows
from qx.schedule import Schedule, Time, in_order, moment, schedule
from qx.shown import Shown
from qx.strategy import AnyStrategy, Ints, callbacks, has, named, remembered

# since, value per instrument
type Known = tuple[np.ndarray, np.ndarray]
# start, end, open, high, low, close
type BarColumns = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# time, seen, by_seen, instrument, kind, side, price, size
type EventColumns = tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]

logger = logging.getLogger(__name__)

AT_ONCE = Transfers()
LONG_GAP = pd.Timedelta("5D")  # a market that has sessions may be closed for four days
# one way, as a time or as a Series of times; there or there and back; for all exchanges or by exchange
type Way = str | pd.Series
type Latency = Way | tuple[Way, Way] | dict[str, Way | tuple[Way, Way]]


def decision_times(strategy: AnyStrategy, start: Time, stop: Time) -> np.ndarray:
    when = strategy.schedule()
    return np.empty(0, np.int64) if when is None else when.times(moment(start), moment(stop))


@roomy()
def signals_at(strategy: AnyStrategy, market: Market, times: np.ndarray) -> dict[str, Any]:
    """What `decide` reads: the strategy's signals, their panels with a row per decision time."""

    def aligned(name: str, value: Any, names: tuple[str, ...] | None) -> Any:
        if isinstance(value, pd.DataFrame | pd.Series):
            raise TypeError(
                f"signal {name!r} is a pandas {type(value).__name__}: make it a Panel, with the rows of one that you "
                f"have: d.px.close.like({name}.to_numpy())"
            )
        if isinstance(value, tuple) and names:
            return value._replace(**{f: aligned(f"{name}.{f}", v, None) for f, v in value._asdict().items()})
        if isinstance(value, np.ndarray) and names:
            _check_fixed(name, value, market, times)
        if not isinstance(value, Panel):
            return value
        if strategy.schedule() is None:
            raise ValueError(
                f"signal {name!r} has a row per time, which only a decision reads: say in schedule() when it decides"
            )
        if names and value.shape[1] > 1 and not set(value.instruments) & set(names):
            raise ValueError(
                f"signal {name!r} has columns such as {value.instruments[0]!r}, and none is an instrument of the "
                "run. If they are pairs or groups, put it in a NamedTuple of its own inside the signals: x.pairs.z[p]"
            )
        rows = value.at(times)
        return _over(rows, names) if names else rows

    read = {}
    if has(strategy, "signals"):
        seen = strategy.signals(market)
        read = named(seen)
        _check_ints(seen)
    if has(strategy, "members"):
        read[MEMBERS] = _members(strategy, market)
    return {name: aligned(name, value, market.names) for name, value in read.items()}


def members_at(strategy: AnyStrategy, market: Market, times: np.ndarray) -> np.ndarray:
    """Who may be opened at each time."""
    return _over(_members(strategy, market).at(times), market.names).values


def _members(strategy: AnyStrategy, market: Market) -> Panel:
    members = strategy.members(market)
    if not isinstance(members, Panel) or members.values.dtype != bool:
        raise TypeError(f"{type(strategy).__name__}.members() returns a Panel of True and False")
    return members


def _check_ints(seen: Any, group: str = "") -> None:
    """A Panel arrives as floats, so a field that promises whole numbers cannot be one."""
    declared = get_annotations(type(seen))
    for name, value in named(seen).items():
        if isinstance(value, Panel) and declared.get(name) == Ints:
            raise TypeError(
                f"signal {group + name!r} is declared Ints and is a Panel, which is NaN where nothing is known, and no "
                f"whole number is NaN: declare it Floats, and write int(x.{group}{name}[i]) where you need one"
            )
        if hasattr(value, "_asdict"):
            _check_ints(value, f"{group}{name}.")


def _check_fixed(name: str, value: np.ndarray, market: Market, times: np.ndarray) -> None:
    """
    Refuses an array with a row per time that has lost its times, as from np.where. One value per instrument looks the
    same when there are as many times; live, at a single time, it was already told apart by the simulation.
    """
    n = len(market.names)
    if value.ndim == 2 and value.shape[1] == n or value.ndim == 1 and (len(value) != n or len(times) > 1):
        rows = {len(times), *(len(table.end) for table in market.data.values() if table.start is not None)} - {0, 1}
        if len(value) in rows:
            raise ValueError(
                f"signal {name!r} is an array with a row for each of {len(value)} times: make it a Panel, with "
                "a.where(condition, b) or d.px.close.like(array). If it is the same all run, put it in a NamedTuple"
            )


@roomy()
def simulate(
    strategy: AnyStrategy,
    market: Market,
    start: Time,
    stop: Time,
    capital: float | dict[str, float] = 100_000.0,
    latency: Latency | None = "0s",
    leverage: float | dict[str, float] | None = None,
    limits: Limits | dict[str, Limits] | None = None,
    protection: Protection | dict[str, Protection] | None = None,
    spread_bps: float | Panel = 0.0,
    impact_bps: Panel | None = None,
    transfers: Transfers = AT_ONCE,
    queue: float | None = None,
    report: str | Schedule = "1D",
    compile: bool = True,
    x: dict[str, Any] | None = None,
) -> Result:
    """
    `latency`: how long an order travels to the venue, where it meets the next price; None: it acts
    at once, at the last price. A pair adds how long the venue's answer takes to reach the book and `on_fill`.
    A dict gives one or the other per exchange. A delay that varies is a Series: from each time on, what is sent takes
    that long. Messages of one instrument keep their order also when the delay falls.
    Measured ones: `pd.Series(acknowledged - sent, index=sent)`, with rising times; sent and acknowledged by one clock
    this is there and back together, so halve it or give each way its own.
    `leverage`: how many times its equity an account's positions may be, of all or by account; None: not checked. An
    order that opens or enlarges a position beyond it is refused on arrival, and so is any while equity is not above
    zero, leverage or not. Resting orders count as if the worse side had traded, so send what reduces first.
    `limits`: how many messages each account may send, of all or by account; None: any number.
    `protection`: when the venue withdraws an account's quotes, of all or by account; only in runs on events.
    `spread_bps`: what a market order pays over the price. `impact_bps`: per sqrt of the order's notional, as
    `qx.impact.square_root` measures it. A fill pays what was last known of them. An order that takes where either is
    NaN is refused.
    `transfers`: how long money takes between accounts and what that costs.
    `queue`: in runs on events, how cancels before us move a resting order forward. None: they never do. A number is the
    power of the probabilistic model: the higher, the more of them stood behind us when little stands before us.
    `report`: how often positions and P&L are written; the end of the run always is.
    `compile`: False runs the strategy as plain Python, slowly, for a debugger or a print.
    `x`: the signals, where `signals_at` has already made them; such a run keeps nothing of what the strategy shows.
    """
    strategy.check()
    names = market.names
    first, last = in_order(start, stop)
    times = decision_times(strategy, first, last)
    if market.prices is None:
        raise ValueError(
            "nothing to fill orders on: name bars in data(), such as {'px': qx.bars('1h')}, or fills='1min'; prices of "
            "your own fill orders when fills names their stream or table: fills='px' or fills='mine:prices'"
        )
    _check_terms(market)
    if isinstance(market.prices, Table):
        _check_priced(market.bars, first, last)
    # a sweep makes the signals and keeps the metrics only
    shows = callbacks(strategy).shows if x is None else None
    if x is None:
        x = signals_at(strategy, market, times)
    kinds, rows = wakes(strategy, market)
    capital = {"main": float(capital)} if not isinstance(capital, dict) else capital
    accounts = {name: k for k, name in enumerate(capital)}
    if missing := {i.account for i in market.instruments} - accounts.keys():
        raise ValueError(
            f"no capital for the account {', '.join(sorted(missing))}; there is some for: {', '.join(capital)}"
        )
    costly = impact_bps is not None or isinstance(spread_bps, Panel) or spread_bps != 0.0
    bars, costs, events = None, None, None
    if not isinstance(market.prices, Table):
        if costly or latency is None:
            raise ValueError("a run on events pays the spread it sees: no spread_bps, impact_bps or latency=None")
        events = [columns_of(chunk) for chunk in market.events]
    else:
        if queue is not None:
            raise ValueError("bars have no queue: give the market events to match on")
        if protection is not None:
            raise ValueError("bars do not tell when quotes traded: a protection needs events to match on")
        if latency is not None:
            _check_latency(latency, market.bars)
        bars, costs = _bars(market.bars), _costs(spread_bps, impact_bps, names) if costly else None
    flows, ends = market.cashflows, market.settlements
    listens = first.value
    shown, signals = in_rows(x, [of for of, _ in rows.values()])
    if signals:
        listens = int(times[0]) + 1 if len(times) else last.value + 1  # before it the signals have no row
    _check_expiries(market, first, last)
    kernel = Kernel(
        instruments=market.instruments,
        accounts=[accounts[i.account] for i in market.instruments],
        capital=list(capital.values()),
        converter=[names.index(market.rates[a]) if a in market.rates else None for a in capital],
        bars=bars,
        costs=costs,
        instant=latency is None,
        events=events,
        queue=queue,
        wakes=kinds,
        rows=[(of.time, np.ascontiguousarray(of.instrument), whose) for of, whose in rows.values()],
        cashflows=(flows.time, flows.instrument, flows.rate),
        settlements=(ends.time, ends.instrument, ends.price),
        decisions=times,
        signals=signals,
        report_at=np.union1d(schedule(report).times(first, last), [first.value, last.value]),
        start=listens,
        stop=last.value,
        latency=None if latency is None else delays(latency, names),
        leverage=[np.inf if v is None else float(v) for v in _by_account(leverage, capital)],
        limits=[of and _limited(of) for of in _by_account(limits, capital)],
        protection=[of and _protected(of) for of in _by_account(protection, capital)],
        transfers=(pd.Timedelta(transfers.delay).value, transfers.fee_bps * 1e-4, transfers.fee),
        notify_fills=callbacks(strategy).on_fill is not None,
        notify_orders=callbacks(strategy).on_order is not None,
    )
    seen = Shown(shows, len(names), len(times)) if shows else None
    go_on(strategy, kernel, shown, remembered(strategy, market)[0], rule(strategy, market), compile, seen)
    result = Result.from_kernel(market, list(capital), kernel, strategy.tags())
    return replace(result, shown=seen.frames(times, names)) if seen else result


def _check_terms(market: Market) -> None:
    for x in market.instruments:
        said = {"tick": x.tick > 0, "lot": x.lot > 0, "maker": np.isfinite(x.maker), "taker": np.isfinite(x.taker)}
        if unsaid := [name for name, known in said.items() if not known]:
            raise ValueError(
                f"{x.name} has no {', '.join(unsaid)}: write Instrument({x.name!r}, tick=, lot=, maker=, taker=), with "
                "fees as shares of the notional, such as 0.0005"
            )


def _check_priced(px: Table, first: pd.Timestamp, last: pd.Timestamp) -> None:
    """Refuses a run without prices, which would look like a strategy that does not trade; warns if they end early."""
    low, high = np.searchsorted(px.end, (first.value, last.value), side="right")
    for end in range(high, low, -1000):  # from the last one back, as years of minutes may be in files
        known = np.flatnonzero(np.isfinite(px.close.values[max(low, end - 1000) : end]).any(axis=1))
        if len(known):
            until = pd.Timestamp(px.end[max(low, end - 1000) + known[-1]])
            if last - until > LONG_GAP:
                logger.warning("prices end at %s, long before the run does at %s", until, last)
            return
    raise ValueError(f"no prices of any instrument in {first} .. {last}")


def _check_latency(latency: Latency, px: Table) -> None:
    """Warns of a delay that bars cannot show."""
    ways = [
        way[0] if isinstance(way, tuple) else way
        for way in (latency.values() if isinstance(latency, dict) else [latency])
    ]
    longest = max(pd.to_timedelta(way).max() if isinstance(way, pd.Series) else pd.Timedelta(way) for way in ways)
    bar = pd.Timedelta(int(np.min(px.end[:1000] - px.starts[:1000]))) if len(px.end) else longest
    if pd.Timedelta(0) < longest <= bar:
        logger.warning(
            "a latency of %s is within a bar of %s, which cannot show it. What arrives in its first third "
            "gets the open, and later its close. Fill on finer ones, such as fills='1min'",
            longest,
            bar,
        )


def _check_expiries(market: Market, start: pd.Timestamp, stop: pd.Timestamp) -> None:
    settled = set(market.settlements.instrument.tolist())
    for i, instrument in enumerate(market.instruments):
        if instrument.expiry and start.value < instrument.expiry <= stop.value and i not in settled:
            raise ValueError(f"{instrument.name} expires during the run and the market has no settlement for it")


def delays(latency: Latency, names: tuple[str, ...]) -> tuple[tuple, tuple]:
    """There and back: which profile each instrument has, and per profile the times it changes at and the delays."""
    exchange = [name.split(":")[0] for name in names]
    exchanges = sorted(set(exchange))
    of = latency if isinstance(latency, dict) else dict.fromkeys(exchanges, latency)
    if missing := set(exchanges) - set(of):
        raise ValueError(f"no latency for {', '.join(sorted(missing))}")
    ways = [way if isinstance(way := of[e], tuple) else (way, "0s") for e in exchanges]
    place = [exchanges.index(e) for e in exchange]
    there, back = zip(*((_profile(there), _profile(back)) for there, back in ways), strict=True)
    return (place, list(there)), (place, list(back))


def _profile(way: Way) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(way, str):
        way = pd.Series(way, pd.DatetimeIndex([0]))
    since = way.index.to_numpy("M8[ns]").astype(np.int64)
    delay = pd.to_timedelta(way).to_numpy("m8[ns]").astype(np.int64)
    if not len(way) or (np.diff(since) <= 0).any() or (delay < 0).any():
        raise ValueError("a latency needs rising times, and delays that are known and not negative")
    return since, delay


def _by_account(setting: Any, accounts: Iterable[str]) -> list:
    """One for all or a dict by account; None where there is none."""
    of = setting if isinstance(setting, dict) else dict.fromkeys(accounts, setting)
    if unknown := set(of) - set(accounts):
        raise ValueError(f"a setting for {', '.join(sorted(unknown))}, which has no capital")
    return [of.get(a) for a in accounts]


def _limited(limits: Limits) -> tuple:
    rate = lambda at_once, a_second: (at_once, round(1e9 / a_second))
    return rate(*limits.orders), limits.quotes and (rate(*limits.quotes), limits.batch)


def _protected(rule: Protection) -> tuple[float, int, int]:
    return float(rule.quantity), pd.Timedelta(rule.within).value, pd.Timedelta(rule.frozen).value


def _bars(px: Table) -> BarColumns:
    open, high, low, close = (px.columns[c].floats() for c in ("open", "high", "low", "close"))
    return px.starts, px.end, open, high, low, close


def _costs(spread_bps: float | Panel, impact_bps: Panel | None, names: tuple[str, ...]) -> tuple[Known, Known]:
    """Of each, the times from which its rows hold, and the rows."""

    def known(value: float | Panel) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(value, Panel):
            return value.end, _over(value, names).floats()
        return np.zeros(1, np.int64), np.full((1, len(names)), float(value))

    return known(spread_bps), known(0.0 if impact_bps is None else impact_bps)


def columns_of(e: Events) -> EventColumns:
    return e.time, e.seen, e.by_seen, e.instrument, e.kind, e.side, e.price, e.size


def wakes(strategy: AnyStrategy, market: Market) -> tuple[list[int], dict[str, tuple[Rows, list[bool]]]]:
    """Per instrument, the kinds of events that call `on_data`, as bits; and the streams that do, with whose rows."""
    n = len(market.names)
    kinds, rows = np.zeros(n, np.uint32), {}
    for what, instruments in strategy.wakes(market).items() if has(strategy, "on_data") else ():
        at = np.arange(n) if instruments is None else np.asarray(instruments, int)
        if not isinstance(what, str):
            kinds[at] |= np.uint32(1 << what)
            continue
        if what not in market.data:
            raise LookupError(f"wakes() names a stream {what!r}; data has: {', '.join(market.data)}")
        table = market.data[what]
        # one value for all is nobody's in particular
        whose = np.isin(np.arange(n), at) if table.instruments == market.names else np.ones(1, bool)
        rows[what] = table.rows(), whose.tolist()
    return kinds.tolist(), rows


def _over(value: Panel, names: tuple[str, ...]) -> Panel:
    if value.shape[1] == 1 and value.instruments[0] not in names:
        # one for all, such as the market's return
        return Panel(np.repeat(value.values, len(names), axis=1), value.end, names)
    return value.over(names)
