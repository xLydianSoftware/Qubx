"""What an order of some size costs beyond the spread, for `simulate(..., impact_bps=)`."""

import numpy as np
import pandas as pd

from qx.ops import ts
from qx.panel import Panel, Table
from qx.schedule import DAY


def square_root(px: Table, coefficient: float = 1.0, window: str = "30D") -> Panel:
    """
    The square-root law: an order pays `coefficient` times a day's volatility times the root of its share of a day's
    volume. Both are measured over `window` on bars that ended. NaN, which refuses orders, until half of it is known.

    Each order is judged alone and moves no later price, so an order cut in n pieces pays 1/sqrt(n) as much. Fit the
    coefficient on orders of the size you send; 1 is only the usual order of magnitude.
    """
    # a session has no bars at night: the first window says how many there are, so that later bars change no cost
    span = min(pd.Timedelta(window).value, px.end[-1] - px.starts[0])
    a_day = DAY * np.searchsorted(px.end, px.starts[0] + span, side="right") / span
    rows = max(2, round(pd.Timedelta(window).value / DAY * a_day))
    volatility = ts.std(ts.growth(px.close), rows) * np.sqrt(a_day)
    volume = ts.mean(px.close * px.volume, rows) * a_day
    return coefficient * 1e4 * volatility / np.sqrt(volume.where(volume > 0))
