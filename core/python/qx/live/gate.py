"""When is a decision's data complete? Once every instrument of every stream is settled for its time."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

GONE = 3600 * 10**9  # what is late for so long delays no decision any more


@dataclass
class Gate:
    """
    A series is settled for `t` when its feed marked the row ending at `t` closed, or has moved past `t` (then nothing
    traded and there is no row). After `wait`, what is still open is late: reported, not guessed. What stays late is
    not waited for each time, until it moves on. `ends`: when the listings of instruments end, after which none of their
    rows is missing.
    """

    series: frozenset[tuple[str, str]]  # (stream, instrument)
    wait: str = "20s"
    ends: Mapping[str, int] = field(default_factory=dict)
    _settled: dict[tuple[str, str], int] = field(default_factory=dict)
    _missed: dict[tuple[str, str], int] = field(default_factory=dict)  # the first time that was waited for in vain

    def closed(self, stream: str, instrument: str, end: int) -> None:
        """The row ending at `end` is final."""
        self._advance((stream, instrument), end)

    def moved_on(self, stream: str, instrument: str, time: int) -> None:
        """The feed delivered something from `time`; it will not send anything older."""
        self._advance((stream, instrument), time)

    def open(self, t: int) -> frozenset[tuple[str, str]]:
        """What is not settled for `t` yet."""
        return frozenset(s for s in self.series if self._settled.get(s, -1) < t and t <= self.ends.get(s[1], t))

    def late(self, now: int) -> list[str]:
        """The streams with something that should be here, whether a decision waits for it or not."""
        return sorted({stream for stream, _ in self.open(now - pd.Timedelta(self.wait).value)})

    def ready(self, t: int, now: int) -> bool:
        if now < t:
            return False
        if now < self.deadline(t):
            return all(t - self._missed.get(s, t) > GONE for s in self.open(t))
        for series in self.open(t):
            self._missed.setdefault(series, t)
        return True

    def deadline(self, t: int) -> int:
        return t + pd.Timedelta(self.wait).value

    def _advance(self, series: tuple[str, str], time: int) -> None:
        if time > self._settled.get(series, -1):
            self._settled[series] = time
            self._missed.pop(series, None)
