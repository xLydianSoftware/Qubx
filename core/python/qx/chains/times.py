"""
Times as a chain writes them: `"8h +1s"`, `"1h -1s"`, `"@23:59:59"`, `"SUN @ 00:00"`, `"1d at 00:00:30"`, or a cron
line with seconds last, `"30 9 * * 1 6"`.

A decision a moment before a bar ends or after it began is the decision between the two: the bar is known, and orders
meet the next open.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

import numpy as np
import pandas as pd

from qx.chains import lengths
from qx.chains.expression import Expr, Reads, inside
from qx.chains.grid import SECOND
from qx.chains.values import Value, over_time
from qx.ops import ts
from qx.schedule import DAY, Schedule, moment

WEEK = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")


class Clock(NamedTuple):
    """Times of the day in ns; days of the month, months and days of the week, Monday 0."""

    of_day: tuple[int, ...]
    days: tuple[int, ...] = tuple(range(1, 32))
    months: tuple[int, ...] = tuple(range(1, 13))
    week: tuple[int, ...] = tuple(range(7))


@dataclass(frozen=True)
class Spec(Schedule):
    """`tz`: whose clock shows these times; `"America/New_York+7h"` is one that is 7 hours ahead of New York's."""

    text: str
    tz: str | None = None

    def __post_init__(self):
        read(self.text)
        moment("2024-01-01").tz_localize(_zone(self.tz)[0])

    def times(self, start: pd.Timestamp, stop: pd.Timestamp) -> np.ndarray:
        clock, (zone, ahead) = read(self.text), _zone(self.tz)
        dates = pd.date_range(start - pd.Timedelta("2D"), stop + pd.Timedelta("2D"), freq="D").normalize()
        dates = dates[dates.day.isin(clock.days) & dates.month.isin(clock.months) & dates.day_of_week.isin(clock.week)]
        local = (dates.as_unit("ns").asi8[:, None] + np.array(clock.of_day)).ravel() - ahead
        if zone != "UTC":
            shown = pd.DatetimeIndex(local).tz_localize(zone, nonexistent="shift_forward", ambiguous=True)
            local = np.unique(shown.tz_convert("UTC").as_unit("ns").asi8)
        return local[(local > start.value) & (local <= stop.value)]

    @property
    def longest(self) -> int:
        """The longest time between two of them."""
        times = self.times(moment("2024-01-01"), moment("2026-01-01"))
        return int(np.diff(times).max()) if len(times) > 1 else 2 * 366 * DAY

    def __str__(self) -> str:
        return f"{self.text!r}{f' on the clock of {self.tz}' if self.tz else ''}"


@cache
def read(text: str) -> Clock:
    clock = _step(text) or _at(text) or _cron(text)
    if clock is None:
        raise ValueError(
            f"{text!r} is no schedule: write '8h +1s', '1h -1s', '@23:59:59', 'SUN @ 00:00' or a cron line"
        )
    return clock


def _step(text: str) -> Clock | None:
    """A length and what is added to it."""
    if not (found := re.fullmatch(r"(\d+ ?[A-Za-z]+)((?: *[+-] *\d+ ?[A-Za-z]+)*)", text.strip())):
        return None
    step, moved = lengths.ns(found[1]), 0
    for sign, length in re.findall(r"([+-]) *(\d+ ?[A-Za-z]+)", found[2]):
        moved += lengths.ns(length) * (1 if sign == "+" else -1)
    if not step or DAY % step:
        raise ValueError(f"{text!r}: {found[1]} is no part of a day; for some days write a cron line, '0 0 * * 1'")
    return Clock(tuple(sorted((k * step + moved) % DAY for k in range(DAY // step))))


def _at(text: str) -> Clock | None:
    """A time of the day, on every day or on some of the week."""
    found = re.fullmatch(r"(?:1d at |([A-Za-z, ]+?)? *@ *)?(\d\d?):(\d\d)(?::(\d\d))?", text.strip())
    if not found:
        return None
    names = [name for name in re.split(r"[, ]+", (found[1] or "").upper()) if name]
    if unknown := [name for name in names if name not in WEEK]:
        raise ValueError(f"{text!r}: {unknown[0]} is no day; days are {', '.join(WEEK)}")
    hour, minute, second = int(found[2]), int(found[3]), int(found[4] or 0)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"{text!r} is no time of the day")
    of_day = (((hour * 60 + minute) * 60 + second) * SECOND,)
    return Clock(of_day, week=tuple(WEEK.index(name) for name in names) or tuple(range(7)))


def _cron(text: str) -> Clock | None:
    """Minute, hour, day, month, day of the week (0 and 7 are Sunday), and the second, if there is one."""
    parts = text.split()
    if len(parts) not in (5, 6):
        return None
    ranges = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7), (0, 59))
    found = [some for part, within in zip(parts, ranges, strict=False) if (some := _field(part, *within))]
    if len(found) < len(parts):
        return None
    minutes, hours, days, months, week, *seconds = found
    if parts[2] != "*" and parts[4] != "*":
        raise ValueError(f"{text!r} names days of the month and of the week, which cron adds up: write one of them")
    of_day = ((h * 60 + m) * 60 + s for h in hours for m in minutes for s in (seconds[0] if seconds else (0,)))
    return Clock(tuple(t * SECOND for t in of_day), days, months, tuple(sorted({(d - 1) % 7 for d in week})))


def _field(part: str, low: int, high: int) -> tuple[int, ...] | None:
    out: set[int] = set()
    for one in part.split(","):
        if not (found := re.fullmatch(r"(?:\*|(\d+)(?:-(\d+))?)(?:/(\d+))?", one)):
            return None
        first = int(found[1]) if found[1] else low
        last = int(found[2]) if found[2] else (first if found[1] and not found[3] else high)
        if first < low or last > high or found[3] == "0":
            return None
        out |= set(range(first, last + 1, int(found[3] or 1)))
    return tuple(sorted(out))


def _zone(tz: str | None) -> tuple[str, int]:
    found = re.fullmatch(r"(.+?)([+-]\d+)h", tz or "UTC")
    return (found[1], int(found[2]) * 3600 * SECOND) if found else (tz or "UTC", 0)


def on_edges(times: np.ndarray, bar: int) -> np.ndarray:
    """
    Times next to the edge of a bar are that edge: up to a second before it, and after it 5 seconds or a 288th of the
    bar, which is 5 minutes of a day. The others stay.
    """
    edge = (times + SECOND) // bar * bar
    return np.where(times - edge <= min(max(5 * SECOND, bar // 288), bar // 3), edge, times)


@dataclass(frozen=True, eq=False, repr=False)
class Held(Expr):
    """The values that `of` has at some times, each until the next."""

    of: Expr
    text: str
    tz: str | None = None

    def __post_init__(self):
        Spec(self.text, self.tz)

    def back(self) -> int:
        return Spec(self.text, self.tz).longest

    def parts(self) -> tuple[Expr, ...]:
        return (self.of,)

    def worth(self, r: Reads) -> Value:
        x = over_time(r(self.of), "at")
        if len(x.end) < 2:
            return x
        times = Spec(self.text, self.tz).times(moment(x.end[0] - 2 * SECOND), moment(x.end[-1] + 2 * SECOND))
        taken = x.at(np.unique(on_edges(times, lengths.bar(x))))
        return (taken if taken.values.dtype == bool else ts.ffill(taken)).at(x.end)

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.at({self.text!r}{f', tz={self.tz!r}' if self.tz else ''})"
