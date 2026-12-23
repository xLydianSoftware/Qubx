"""
Many variants of a strategy over one market. Variants that differ only in what `decide` reads share their signals. A few
threads make signals, as those take most of the memory; more run the engine and the compiled decisions, without the GIL.
The first variant runs alone: it compiles for all, and shows how many fit in memory at a time.
"""

import itertools
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Semaphore
from typing import Any

import numba
import pandas as pd

from qx import memory
from qx._kernel import big_arrays, most_in_arrays, room_for_arrays
from qx.market import Market, Stream
from qx.simulate import decision_times, signals_at, simulate
from qx.strategy import AnyStrategy, only_known, plain
from qx.watched import alike, watched

log = logging.getLogger(__name__)
MAKERS = 4


def sweep(
    strategy: AnyStrategy,
    market: Market,
    start: str,
    stop: str,
    grid: dict[str, list[Any]],
    threads: int = 8,
    **run: object,
) -> pd.DataFrame:
    """One row of metrics per combination of the grid's values. `run` goes to `simulate`."""
    strategies = variants(strategy, grid)
    if len(by_data(strategies)) > 1:
        raise ValueError("these variants ask for different data(), and a market has that of one: use Run.sweep")
    return metrics_of(strategies, list(grid), market, start, stop, threads, **run)


def metrics_of(
    strategies: list[AnyStrategy], names: list[str], market: Market, start: str, stop: str, threads: int, **run: Any
) -> pd.DataFrame:
    """A row per strategy, under its parameters of these names."""
    rows: dict[int, Future] = {}

    def signals(k: int) -> tuple[dict[str, Any], set[str]]:
        strategy, read = watched(strategies[k])
        return signals_at(strategy, market, decision_times(strategy, start, stop)), read

    def metrics(k: int, x: dict[str, Any]) -> dict[str, Any]:
        return asdict(simulate(strategies[k], market, start, stop, x=x, **run).metrics)

    def submit(ks: list[int], x: dict[str, Any]) -> None:
        for k in ks:
            free.acquire()
            rows[k] = runners.submit(metrics, k, x)
            rows[k].add_done_callback(lambda _: free.release())

    def make(ks: list[int]) -> None:
        x, read = signals(ks[0])
        same, *others = alike(strategies, ks, read)
        submit(same, x)
        for group in others:  # values of this variant led `signals` to read what the first one did not
            make(group)

    most_in_arrays()
    before = big_arrays()[1]
    x, read = signals(0)
    to_make, kept = most_in_arrays() - before, big_arrays()[1] - before
    one = metrics(0, x)
    to_run = most_in_arrays() - before - kept
    first, *others = alike(strategies, list(range(len(strategies))), read)
    memory.give_back()
    threads = _fitting(min(threads, len(strategies)), to_run + (kept if others else 0), "threads")
    makers_count = _fitting(min(MAKERS, len(others)), to_make, "threads for signals")
    free = Semaphore(threads)  # signals and results wait in memory for no more variants than run
    share = max(1, numba.get_num_threads() // MAKERS)  # the count is per Python thread
    with (
        ThreadPoolExecutor(threads, initializer=numba.set_num_threads, initargs=(1,)) as runners,
        ThreadPoolExecutor(makers_count, initializer=numba.set_num_threads, initargs=(share,)) as makers,
    ):
        submit(first[1:], x)
        list(makers.map(make, others))
    memory.give_back()
    index = pd.MultiIndex.from_frame(pd.DataFrame({name: [getattr(s, name) for s in strategies] for name in names}))
    return pd.DataFrame([one, *(rows[k].result() for k in range(1, len(strategies)))], index=index)


def variants(strategy: AnyStrategy, grid: dict[str, list[Any]]) -> list[AnyStrategy]:
    only_known(type(strategy), grid)
    choices = [[plain(value) for value in values] for values in grid.values()]
    return [replace(strategy, **dict(zip(grid, values, strict=True))) for values in itertools.product(*choices)]


def by_data(strategies: list[AnyStrategy]) -> list[list[int]]:
    """The places of those that ask for the same data."""
    groups: list[tuple[dict[str, Stream], list[int]]] = []
    for k, strategy in enumerate(strategies):
        data = strategy.data()
        for asked, places in groups:
            if asked == data:
                places.append(k)
                break
        else:
            groups.append((data, [k]))
    return [places for _, places in groups]


def _fitting(wanted: int, each: int, what: str) -> int:
    """As many of the `wanted` threads as there is memory for when each takes `each` bytes, but one at least."""
    room = room_for_arrays()
    fitting = max(1, min(wanted, room // each if each else wanted))
    if fitting < wanted:
        text = "%d %s instead of %d: each needs %.1f GB, and there is room for %.1f"
        log.warning(text, fitting, what, wanted, each / 1e9, room / 1e9)
    return fitting
