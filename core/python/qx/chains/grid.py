"""The bars of a set, and how lengths are counted on them: on a stock exchange's calendar a day is a session."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qx.chains import lengths
from qx.schedule import DAY, Every, Schedule, Session, moment

SECOND = 10**9


@dataclass(frozen=True)
class Sessions(Schedule):
    """The days on which an exchange is open, by its MIC code, each until midnight UTC as daily prices are dated."""

    calendar: str

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        closes = Session(self.calendar).times(moment(start.value - DAY), stop)
        times = (closes - 1) // DAY * DAY + DAY
        return times[(times > start.value) & (times <= stop.value)]

    def __str__(self) -> str:
        return f"session of {self.calendar}"


@dataclass(frozen=True)
class Grid:
    bars: str
    calendar: str | None = None

    def __post_init__(self):
        if self.calendar and self.length != DAY:
            raise ValueError(f"bars of sessions are days, '1d', not {self.bars!r}")

    @property
    def length(self) -> int:
        return lengths.ns(self.bars)

    @property
    def every(self) -> str | Sessions:
        return Sessions(self.calendar) if self.calendar else lengths.as_pandas(self.bars)

    def edges(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        """Where bars end, in `(start, stop]`."""
        every = self.every
        return (Every(every) if isinstance(every, str) else every).times(start, stop)

    def after(self, time: int) -> pd.Timestamp:
        """Some bars later."""
        return moment(time + (10 * DAY if self.calendar else 3 * self.length))

    def clock(self, times: np.ndarray) -> np.ndarray:
        """Seconds, of which a session has those of a day and the time between two sessions none."""
        if self.calendar is None:
            return times / SECOND
        return Session(self.calendar).number(times) * (DAY / SECOND)

    def past(self, back: int) -> int:
        """How long ago something is that is `back` ns away on this clock, at the most."""
        return back * 3 // 2 + 10 * DAY if self.calendar else back

    def __str__(self) -> str:
        return f"{self.bars}, sessions of {self.calendar}" if self.calendar else self.bars
