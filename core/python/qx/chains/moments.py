"""When a chain decides: at its entry times, a while after each of them, and at the end of bars."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qx.chains.grid import SECOND, Grid
from qx.chains.steps import at
from qx.chains.times import Spec, on_edges
from qx.schedule import DAY, Schedule, moment


@dataclass(frozen=True)
class Entries(Schedule):
    """`specs`: none for the end of each bar. `whole`: a time inside a bar means the end of that bar."""

    grid: Grid
    specs: tuple[Spec, ...] = ()
    whole: bool = False

    def __post_init__(self):
        first = moment("2024-01-01")
        self.times(first, moment(first.value + 8 * DAY))

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        if not self.specs:
            return self.grid.edges(start, stop)
        if self.grid.calendar:
            raise ValueError(f"stocks on the calendar of {self.grid.calendar} are decided after each session: no at()")
        bar = self.grid.length
        # a time may move to an edge just before it, or to the end of its bar
        first, last = moment(start.value - bar - SECOND), moment(stop.value + bar)
        times = on_edges(np.concatenate([spec.times(first, last) for spec in self.specs]), bar)
        if self.whole:
            times = -(-times // bar) * bar
        times = np.unique(times)
        times = times[(times > start.value) & (times <= stop.value)]
        if (inside := times[times % bar != 0]).size:
            raise ValueError(
                f"{pd.Timestamp(inside[0])} is inside a bar of {self.grid}, which is not known then: write "
                "at(..., after='close') to decide when it has ended, or give the set shorter bars"
            )
        return times


@dataclass(frozen=True)
class Moments(Schedule):
    """`age`: how long after an entry a position is closed. `each_bar`: exits are looked at when a bar ends."""

    entries: Entries
    age: int | None
    each_bar: bool
    # when a hedge is traded
    more: Entries | None = None

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        if self.each_bar or self.entries.grid.calendar:
            found = [self.entries.grid.edges(start, stop)]
        else:
            found = []
        found += [some.times(start, stop) for some in (self.entries, self.more) if some]
        if self.age and not self.entries.grid.calendar:
            found.append(self.entries.times(moment(start.value - self.age), moment(stop.value - self.age)) + self.age)
        return np.unique(np.concatenate(found))


def entries(step: at | None, grid: Grid) -> Entries:
    if step is None:
        return Entries(grid)
    return Entries(grid, tuple(Spec(text, step.tz) for text in step.times), step.after == "close")
