"""Lengths of time as a chain writes them, `"24h"`, and what they are on a panel."""

import re

import numpy as np
import pandas as pd

from qx.ops import ts
from qx.panel import Panel
from qx.schedule import DAY


def as_pandas(length: str) -> str:
    """With "D" for days, as pandas and the lake write them; a chain may say "1d"."""
    return re.sub(r"(?<=\d)d(?![a-z])", "D", length)


def ns(length: str) -> int:
    try:
        value = pd.Timedelta(as_pandas(length)).value if isinstance(length, str) else -1
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"{length!r} is no length of time: write '1min', '24h', '6d23h'")
    return value


def rows(x: Panel, length: str) -> int:
    """How many rows it is. Of days with gaps, which are sessions, each row is one."""
    value, steps = ns(length), np.diff(x.end)
    if len(steps) and (steps != steps[0]).any() and not (steps % DAY).any():
        if value % DAY:
            raise ValueError(f"{length!r}: on sessions write lengths in days, '2d'")
        return value // DAY
    return ts.rows(x, as_pandas(length))


def bar(x: Panel) -> int:
    """How long a row of a panel is, in ns."""
    return int(np.diff(x.end).min()) if len(x.end) > 1 else 0
