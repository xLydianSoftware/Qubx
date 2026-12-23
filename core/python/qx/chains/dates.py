"""Days that are known ahead, such as those of token unlocks or earnings: `U.days_until(events, on="day")`."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qx.chains.expression import Expr, Reads, inside
from qx.chains.fields import Field
from qx.chains.values import Value, over_time
from qx.market import Stream
from qx.schedule import DAY


@dataclass(frozen=True, eq=False, repr=False)
class DaysUntil(Field):
    """
    Days from the day of a bar to the next one in `frame[on]`, 0 on it; unknown after the last. `by`: the column of the
    frame that says whose a row is, and what of an instrument it holds.
    """

    frame: pd.DataFrame
    on: str
    by: str

    def __post_init__(self):
        if missing := [name for name in (self.on, self.by) if name not in self.frame]:
            raise LookupError(f"the frame has no column {missing[0]!r}; it has: {', '.join(map(str, self.frame))}")
        if self.by not in ("symbol", "base"):
            raise ValueError(f"by={self.by!r}: it can be 'symbol' or 'base'")

    @property
    def stream(self) -> Stream:
        return self.home.stream

    def worth(self, r: Reads) -> Value:
        close = over_time(r(self.of.close), "days_until")
        days = (
            pd.DatetimeIndex(pd.to_datetime(self.frame[self.on], utc=True)).tz_localize(None).as_unit("ns").asi8 // DAY
        )
        whose = self.frame[self.by].astype(str).to_numpy()
        today = (close.end - 1) // DAY
        out = np.full(close.shape, np.nan)
        for i, name in enumerate(close.instruments):
            x = r.market.instruments[r.market.names.index(name)]
            own = np.unique(days[whose == (x.base if self.by == "base" else name.partition(":")[2])])
            k = np.searchsorted(own, today)
            found = k < len(own)
            out[found, i] = own[k[found]] - today[found]
        return r.within(close.like(out), (self.of,))

    def told(self, say: Callable[[Expr], str]) -> str:
        return f"{inside(self.of, say)}.days_until({len(self.frame)} dates, on={self.on!r}, by={self.by!r})"
