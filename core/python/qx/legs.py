"""How long and how much a book in several legs, such as a quote on one venue and its hedge on another, stood open."""

from collections.abc import Mapping

import pandas as pd

from qx.result import Result


def unhedged(result: Result, coins: Mapping[str, float], tolerance: float = 0.0) -> pd.DataFrame:
    """
    One row per stretch of time in which the legs did not offset each other, as it was at the venues, not as we knew it.

    `coins`: the instruments of one book, and how much of the common underlying one unit of each holds.
    `tolerance`: coins that count as hedged. Give the smallest order the hedge's venue takes, or leftovers that wait for
    more look like open legs.
    `largest`: the most that stood open, with its sign. `coin_seconds`: size times time, summed over the stretch.
    """
    fills = result.fills[result.fills.instrument.isin(list(coins))]
    traded = fills.qty * fills.instrument.map(dict(coins)).astype(float)
    net = traded.groupby(fills.time).sum().cumsum()
    seconds = net.index.to_series(index=net.index).shift(-1, fill_value=result.equity.index[-1])
    seconds = (seconds - net.index).dt.total_seconds()
    is_open = net.abs() > tolerance
    stretch = (is_open != is_open.shift(fill_value=False)).cumsum()[is_open]
    rows = pd.DataFrame({"start": net.index, "seconds": seconds, "net": net}, index=net.index)[is_open]
    rows["coin_seconds"] = rows.net.abs() * rows.seconds
    by = rows.groupby(stretch.to_numpy())
    return pd.DataFrame(
        {
            "start": by.start.first(),
            "seconds": by.seconds.sum(),
            "largest": by.net.agg(lambda open_: open_.loc[open_.abs().idxmax()]),
            "coin_seconds": by.coin_seconds.sum(),
        }
    ).reset_index(drop=True)
