"""Does a strategy see the future? Cut the data at a decision, ask for its signals again, and compare."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from qx.events import Events
from qx.market import Market
from qx.panel import Panel, Rows, Table
from qx.schedule import Every, moment
from qx.strategy import AnyStrategy, has, named


def audit(
    strategy: AnyStrategy,
    market: Market,
    start: str,
    stop: str,
    times: int = 10,
    seed: int = 0,
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """
    The signals that change once everything after a decision is removed: none, for an honest strategy.
    Checks `times` random decisions of `(start, stop]`, the last one always. `size` in a group `pairs` is `pairs.size`.

    It cannot see data that is stamped earlier than it was known: a stream's `delay` says that.
    """
    grid = (strategy.schedule() or Every("1D")).times(moment(start), moment(stop))
    some = np.random.default_rng(seed).choice(len(grid) - 1, min(times, len(grid)) - 1, replace=False)
    full = _parts(strategy, market)
    found = [_changes(full, _parts(strategy, until(market, time)), time, tolerance) for time in [*grid[some], grid[-1]]]
    return pd.concat(found, ignore_index=True).sort_values("time", kind="stable", ignore_index=True)


def unsettled(strategy: AnyStrategy, market: Market, longer: Market, time: int, tolerance: float = 1e-3) -> list[str]:
    """
    The signals that the decision at `time` reads otherwise, by more than a share `tolerance`, when it knows `longer`,
    the same market with more history; and for how many instruments. Live, every decision has only the shorter one.
    """
    (short, _), (long, _) = _parts(strategy, market), _parts(strategy, longer)
    found = []
    for name in short:
        now, then = _row(short[name], time).align(_row(long[name], time))
        usual = np.nan_to_num(then.abs().median())
        differ = ~np.isclose(now, then, rtol=tolerance, atol=tolerance * usual, equal_nan=True)
        if differ.any():
            found.append(f"{name} for {differ.sum()} of {len(differ)}")
    return found


def _parts(strategy: AnyStrategy, market: Market) -> tuple[dict[str, Any], dict[str, Any]]:
    """What `decide` reads: what has a row per time, and what is the same all run. Groups are taken apart."""
    parts = {"members": strategy.members(market)} if has(strategy, "members") else {}
    for name, value in named(strategy.signals(market)).items() if has(strategy, "signals") else ():
        parts |= {f"{name}.{f}": v for f, v in value._asdict().items()} if isinstance(value, tuple) else {name: value}
    in_time = {name: part for name, part in parts.items() if isinstance(part, Panel)}
    return in_time, {name: p for name, p in parts.items() if not isinstance(p, Panel | Rows)}


def _changes(full: tuple, cut: tuple, time: int, tolerance: float) -> pd.DataFrame:
    """What the decision at `time` reads otherwise when it is the last one."""
    pairs = {name: (_row(full[0][name], time), _row(cut[0][name], time)) for name in full[0]}
    pairs |= {name: (_cells(full[1][name]), _cells(cut[1][name])) for name in full[1]}
    found = []
    for name, (with_future, without) in pairs.items():
        # a cell that only one of them has is a change, unless it is unknown there
        with_future, without = with_future.align(without)
        same = np.isclose(with_future, without, rtol=tolerance, atol=tolerance, equal_nan=True)
        changed = pd.DataFrame({"with_future": with_future, "without": without})[~same]
        found.append(changed.rename_axis("instrument").reset_index().assign(signal=name))
    columns = ["time", "signal", "instrument", "with_future", "without"]
    return pd.concat(found).assign(time=pd.Timestamp(time))[columns] if found else pd.DataFrame(columns=columns)


def _row(value: Panel, time: int) -> pd.Series:
    return pd.Series(value.at(np.array([time])).floats()[0], index=list(value.instruments))


def _cells(value: object) -> pd.Series:
    return pd.Series(np.ravel(np.asarray(value, dtype=float)))


def until(market: Market, time: int) -> Market:
    """The market as it was known at `time`."""
    flows, ends = market.cashflows, market.settlements
    paid, ended = flows.time <= time, ends.time <= time
    return replace(
        market,
        instruments=tuple(replace(x, delisted=None) if (x.delisted or 0) > time else x for x in market.instruments),
        prices=None if market.prices is None else _until(market.prices, time),
        data={name: _until(table, time) for name, table in market.data.items()},
        cashflows=replace(flows, time=flows.time[paid], instrument=flows.instrument[paid], rate=flows.rate[paid]),
        settlements=replace(ends, time=ends.time[ended], instrument=ends.instrument[ended], price=ends.price[ended]),
    )


def _until(table: Table | Events | Sequence[Events], time: int) -> Table | Events | list[Events]:
    if isinstance(table, Events):
        return table.until(time)
    if not isinstance(table, Table):
        return [chunk.until(time) for chunk in table]
    known = _Known(table, time)
    return table.like(known, None if table.start is None else table.start[: len(known.end)])


class _Known(Mapping):
    """The rows of each column that had ended by `time`. A column is read when it is first used."""

    def __init__(self, table: Table, time: int):
        self._columns = table.columns
        self.end = table.end[: np.searchsorted(table.end, time, side="right")]
        self.instruments = table.instruments

    def __getitem__(self, name: str) -> Panel:
        return Panel(self._columns[name].values[: len(self.end)], self.end, self.instruments)

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)
