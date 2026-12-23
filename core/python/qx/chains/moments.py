"""When a chain decides: at its entry times, a while after each of them, and at the end of bars."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qx.chains import lengths
from qx.chains.steps import at
from qx.chains.times import SECOND, Spec, on_edges
from qx.schedule import DAY, Every, Schedule, moment


@dataclass(frozen=True)
class Entries(Schedule):
    """`specs`: none for the end of each bar. `whole`: a time inside a bar means the end of that bar."""

    bars: str
    specs: tuple[Spec, ...] = ()
    whole: bool = False

    def __post_init__(self):
        first = moment("2024-01-01")
        self.times(first, moment(first.value + 8 * DAY))

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        if not self.specs:
            return Every(self.bars).times(start, stop)
        bar = lengths.ns(self.bars)
        # a time may move to an edge just before it, or to the end of its bar
        first, last = moment(start.value - bar - SECOND), moment(stop.value + bar)
        times = on_edges(np.concatenate([spec.times(first, last) for spec in self.specs]), bar)
        if self.whole:
            times = -(-times // bar) * bar
        times = np.unique(times)
        times = times[(times > start.value) & (times <= stop.value)]
        if (inside := times[times % bar != 0]).size:
            raise ValueError(
                f"{pd.Timestamp(inside[0])} is inside a bar of {self.bars}, which is not known then: write "
                "at(..., after='close') to decide when it has ended, or give the set shorter bars"
            )
        return times


@dataclass(frozen=True)
class Moments(Schedule):
    """`age`: how long after an entry a position is closed. `each_bar`: exits are looked at when a bar ends."""

    entries: Entries
    age: int | None
    each_bar: bool

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        found = [self.entries.times(start, stop)]
        if self.age:
            found.append(self.entries.times(moment(start.value - self.age), moment(stop.value - self.age)) + self.age)
        if self.each_bar:
            found.append(Every(self.entries.bars).times(start, stop))
        return np.unique(np.concatenate(found))


def entries(step: at | None, bars: str) -> Entries:
    if step is None:
        return Entries(bars)
    return Entries(bars, tuple(Spec(text, step.tz) for text in step.times), step.after == "close")
