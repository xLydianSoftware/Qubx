"""The round trips of a result: from flat to flat, or to the other side."""

import numpy as np
import pandas as pd

PARTS = ("price", "slippage", "funding", "fees")


def trips(cells, fills: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    names, rows = cells.qty.columns, cells.qty.index
    made = np.cumsum(sum(getattr(cells, part).to_numpy() for part in PARTS), axis=0)
    f = _with_the_start(cells, fills.dropna(subset="row"), start)
    place, held, time, tag = (f[name].to_numpy() for name in ("place", "held", "time", "tag"))

    before = np.where(np.diff(place, prepend=-1) != 0, 0.0, np.roll(held, 1))
    turned = before * held < 0
    first = np.flatnonzero((before == 0) | turned)
    following = np.append(first, len(f))[1:]
    # a fill that turns the position is the last of one trip and the first of the next, and each pays a part of the fee
    turns = np.append(turned, False)[following]
    last = following - 1 + turns
    closed = turns | (held[last] == 0)
    ended = np.where(closed, time[last], rows[-1].to_datetime64())

    row, place = rows.get_indexer(f.row), place[first]
    total = np.where(row > 0, made[row - 1, f.place], 0.0) + f.made - np.where(turned, f.fee * held / f.qty, 0.0)
    final = ~pd.Series(place).duplicated(keep="last")
    total = pd.Series(np.where(final, made[-1, place], total.to_numpy()[last]))
    out = {
        "instrument": names[place],
        "side": np.where(held[first] > 0, "long", "short"),
        "opened": time[first],
        "closed": np.where(closed, ended, np.datetime64("NaT", "ns")),
        "lasted": ended - time[first],
        "most": np.maximum.reduceat(np.abs(held), first),
        "pnl": total - total.groupby(place).shift(fill_value=0.0),
        "entry": tag[first],
        "exit": tag[last],
    }
    return pd.DataFrame(out).sort_values("opened", kind="stable", ignore_index=True)


def _with_the_start(cells, fills: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """By instrument; what was held at the start, as in a part of a run, is a fill then."""
    f = fills.assign(place=cells.qty.columns.get_indexer(fills.instrument), tag=fills.tag.astype(object))
    first = f.drop_duplicates("place").set_index("place")
    at_first = (first.held - first.qty).where(lambda q: q.abs() > 1e-9 * first.qty.abs(), 0.0)
    owned = pd.Series(cells.qty.iloc[0].to_numpy()).rename("held")
    owned.update(at_first)
    owned = owned[owned != 0].rename_axis("place").reset_index()
    owned = owned.assign(time=start, qty=owned.held, row=cells.qty.index[0], made=0.0, fee=0.0, tag="")
    both = [t for t in (owned, f) if len(t)]
    return pd.concat(both).sort_values("place", kind="stable", ignore_index=True) if both else f
