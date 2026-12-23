"""Lengths of time as a chain writes them, `"24h"`, and what they are on a panel."""

import numpy as np
import pandas as pd

from qx.ops import ts
from qx.panel import Panel


def ns(length: str) -> int:
    try:
        value = pd.Timedelta(length).value
    except ValueError:
        value = -1
    if not isinstance(length, str) or value < 0:
        raise ValueError(f"{length!r} is no length of time: write '1min', '24h', '6d23h'")
    return value


def rows(x: Panel, length: str) -> int:
    ns(length)
    return ts.rows(x, length)


def bar(x: Panel) -> int:
    """How long a row of a panel is, in ns."""
    return int(np.diff(x.end[:2])[0]) if len(x.end) > 1 else 0
