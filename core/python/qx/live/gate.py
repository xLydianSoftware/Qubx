"""When is a decision's data complete? Once every instrument of every stream is settled for its time."""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Gate:
    """
    A series is settled for `t` when its feed marked the row ending at `t` closed, or has moved past `t` (then nothing
    traded and there is no row). After `wait`, what is still open is late: reported, not guessed.
    """

    series: frozenset[tuple[str, str]]  # (stream, instrument)
    wait: str = "20s"
    _settled: dict[tuple[str, str], int] = field(default_factory=dict)

    def closed(self, stream: str, instrument: str, end: int) -> None:
        """The row ending at `end` is final."""
        self._advance((stream, instrument), end)

    def moved_on(self, stream: str, instrument: str, time: int) -> None:
        """The feed delivered something from `time`; it will not send anything older."""
        self._advance((stream, instrument), time)

    def open(self, t: int) -> frozenset[tuple[str, str]]:
        """What is not settled for `t` yet."""
        return frozenset(s for s in self.series if self._settled.get(s, -1) < t)

    def late(self, now: int) -> list[str]:
        """The streams with something that should be here, whether a decision waits for it or not."""
        return sorted({stream for stream, _ in self.open(now - pd.Timedelta(self.wait).value)})

    def ready(self, t: int, now: int) -> bool:
        return now >= t and (not self.open(t) or now >= self.deadline(t))

    def deadline(self, t: int) -> int:
        return t + pd.Timedelta(self.wait).value

    def _advance(self, series: tuple[str, str], time: int) -> None:
        self._settled[series] = max(self._settled.get(series, -1), time)
