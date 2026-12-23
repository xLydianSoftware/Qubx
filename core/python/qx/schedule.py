"""When a strategy decides: on a grid, at a local time of day, or relative to a market session."""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Protocol, Self

import numpy as np
import pandas as pd
from pandas.api.typing import NaTType

# in ns, as the times that callbacks see
HOUR, DAY = pd.Timedelta("1h").value, pd.Timedelta("1D").value

# what pandas makes of a time is typed as one that may be missing; `moment` refuses such
type Time = str | int | pd.Timestamp | NaTType


class Schedule(Protocol):
    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        """Decision times in `(start, stop]`, UTC nanoseconds, increasing."""


@dataclass(frozen=True)
class Every:
    """`Every("1h")`, `Every("8h", offset="5min")`: multiples of the step since 1970 in UTC, moved by the offset."""

    step: str
    offset: str = "0s"

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        step, offset = pd.Timedelta(self.step).value, pd.Timedelta(self.offset).value
        before = (start.value - offset) // step
        # counted in integers: arange over nanoseconds rounds its length and can lose the last one
        return (before + 1 + np.arange((stop.value - offset) // step - before)) * step + offset


@dataclass(frozen=True)
class At:
    """`At("16:00", "America/New_York")`: a local time on each of `days` (Monday is 0), through clock changes."""

    time: str
    tz: str = "UTC"
    days: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        dates = pd.date_range(start - pd.Timedelta(days=2), stop + pd.Timedelta(days=2), freq="D").normalize()
        local = dates[dates.day_of_week.isin(self.days)] + pd.Timedelta(self.time + ":00")
        utc = (
            local.tz_localize(self.tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC").as_unit("ns").asi8
        )
        return _within(utc, start, stop)


@dataclass(frozen=True)
class Session:
    """
    Trading sessions of an exchange by its MIC code, with holidays and early closes. `Session("XNYS").close("-5min")` is
    a schedule; `is_open`, `first` and `number` tell where a time lies.
    """

    calendar: str
    edge: str = "close"
    offset: str = "0s"

    def open(self, offset: str = "0s") -> Self:
        return replace(self, edge="open", offset=offset)

    def close(self, offset: str = "0s") -> Self:
        return replace(self, edge="close", offset=offset)

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        opens, closes = _sessions(self.calendar)
        return _within((opens if self.edge == "open" else closes) + pd.Timedelta(self.offset).value, start, stop)

    def is_open(self, times: np.ndarray) -> np.ndarray:
        """Whether each time lies in `(open, close]` of a session: the ends of the bars traded in it."""
        opens, closes = _sessions(self.calendar)
        k = np.searchsorted(opens, times, side="left") - 1
        return (k >= 0) & (times <= closes[np.maximum(k, 0)])

    def first(self, times: np.ndarray) -> np.ndarray:
        """For each time the place of its session's first bar, as `number` counts them; 0 if `times` start later."""
        return np.searchsorted(times, _sessions(self.calendar)[0][self.number(times)], side="right")

    def number(self, times: np.ndarray) -> np.ndarray:
        """The session each time belongs to, counted from the calendar's first; between sessions, the one before."""
        return np.searchsorted(_sessions(self.calendar)[0], times, side="left") - 1


def moment(time: Time) -> pd.Timestamp:
    at = pd.Timestamp(time)
    if not isinstance(at, pd.Timestamp):
        raise ValueError(f"{time!r} is no time")
    return at


def in_order(start: Time, stop: Time) -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = moment(start), moment(stop)
    if first >= last:
        raise ValueError(f"the start, {first}, is not before the stop, {last}")
    return first, last


def schedule(spec: str | Schedule) -> Schedule:
    return Every(spec) if isinstance(spec, str) else spec


def after(every: Schedule, time: int) -> int:
    """The first time of a schedule after `time`."""
    start = moment(time)
    for days in (1, 40, 400):
        if len(times := every.times(start, moment(time + days * DAY))):
            return int(times[0])
    raise ValueError(f"{every} has no time in the 400 days after {start}")


@lru_cache
def _sessions(calendar: str) -> tuple[np.ndarray, np.ndarray]:
    import exchange_calendars

    table = exchange_calendars.get_calendar(calendar, start="2010-01-01").schedule
    opens, closes = (pd.DatetimeIndex(table[edge]).as_unit("ns").asi8 for edge in ("open", "close"))
    return opens, closes


def _within(times: np.ndarray, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
    return times[(times > start.value) & (times <= stop.value)]
