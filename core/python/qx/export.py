"""A result as the two tables of a service that computes its own metrics."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from qx.result import OF_ACCOUNTS, Result

POSITIONS = {"time": "ts", "qty": "quantity", "mark": "mark_price", "price": "pnl_price"} | {
    "slippage": "pnl_impact", "funding": "pnl_funding", "fees": "pnl_fees"
}  # fmt: skip


def frames(result: Result) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Positions and fills: rows stamped with their end in UTC, amounts signed as in the result, and what belongs to no
    instrument in rows without one.
    """
    held, f = result.positions(), result.fills.dropna(subset="row")
    traded = f.groupby(["row", "instrument"]).notional.sum()
    ours = pd.MultiIndex.from_arrays([held.time, held.instrument.astype(object)])
    positions = held.rename(columns=POSITIONS).drop(columns="instrument")
    positions = positions.assign(**_venue(held.instrument), traded=traded.reindex(ours, fill_value=0.0).to_numpy())
    rest = sum(getattr(result, name).sum(axis=1) for name in OF_ACCOUNTS)
    if (rest := rest[rest != 0]).size:
        others = {"ts": rest.index, "pnl_price": rest.to_numpy(), "notional": 0.0, "traded": 0.0}
        positions = pd.concat([positions, pd.DataFrame(others)], ignore_index=True)
    times = result.equities.index.insert(0, result.start)
    # a fill at the open after a row belongs to the next
    after = times[times.searchsorted(f.row) - 1] + pd.Timedelta("1us")
    fills = f[["price", "notional", "fee"]].assign(
        ts=np.maximum(f.time, after),
        quantity=f.qty,
        **_venue(f.instrument),
        liquidity=np.where(f.maker, "maker", "taker"),
        tag=f.tag.astype(str),
    )
    return _in_utc(positions), _in_utc(fills)


def _venue(names: Iterable[str]) -> dict[str, list[str]]:
    pairs = [name.split(":", 1) for name in names]
    return {"venue": [venue for venue, _ in pairs], "symbol": [symbol for _, symbol in pairs]}


def _in_utc(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(ts=table.ts.dt.tz_localize("UTC"))
