"""Two runs side by side: what differed in how they were made, and in what came out."""

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qx.result import Result


@dataclass(frozen=True)
class Comparison:
    # what was set differently: parameters, costs, code and data
    settings: pd.DataFrame
    metrics: pd.DataFrame
    # by instrument, the largest difference first
    pnl: pd.DataFrame
    # of both runs in time; `same` where quantity and price agree
    fills: pd.DataFrame

    def __repr__(self) -> str:
        fills, other = self.fills, self.fills[~self.fills.same]
        parts = [
            f"set differently:\n{self.settings.to_string(max_colwidth=50)}" if len(self.settings) else "set the same",
            self.metrics.to_string(float_format="{:,.4f}".format),
            f"of {len(fills)} fills {np.isclose(fills.qty_a, fills.qty_b).sum()} have the same quantity in both, "
            f"{fills.same.sum()} also the same price",
        ]
        if len(other):
            parts.append(f"the first that differ:\n{other.head(5).to_string(index=False)}")
            parts.append(f"P&L by instrument:\n{self.pnl.head(5).to_string(float_format='{:,.2f}'.format)}")
        return "\n\n".join(parts)


def compare(a: Result | str | Path, b: Result | str | Path) -> Comparison:
    """Of two results, or the folders they were saved in."""
    a, b = (r if isinstance(r, Result) else Result.load(r) for r in (a, b))
    pnl = _beside(*map(_pnl, (a, b))).fillna(0.0)
    pnl["change"] = pnl.b - pnl.a
    metrics = _beside(*(pd.Series(asdict(r.metrics), dtype=float) for r in (a, b)))
    metrics["change"] = metrics.b - metrics.a
    settings = _beside(*(pd.Series(dict(_flat(r.about or {})), dtype=object) for r in (a, b)))
    differs = [_text(x) != _text(y) for x, y in zip(settings.a, settings.b, strict=True)]
    order = pnl.change.abs().sort_values(ascending=False, kind="stable").index
    return Comparison(settings[differs], metrics, pnl.loc[order], same_fills(a.fills, b.fills))


def same_fills(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """The fills of both, matched by time and instrument, in time; `same` where quantity and price agree."""
    key = ["time", "instrument", "nth"]
    # an instrument can fill more than once at a time
    a, b = (f.assign(nth=f.groupby(["time", "instrument"]).cumcount())[[*key, "qty", "price"]] for f in (a, b))
    both = a.merge(b, on=key, how="outer", suffixes=("_a", "_b")).drop(columns="nth")
    return both.assign(same=np.isclose(both.qty_a, both.qty_b) & np.isclose(both.price_a, both.price_b))


def _pnl(result: Result) -> pd.Series:
    return result.pnl("instrument").sum(axis=1)


def _beside(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    names = list(dict.fromkeys([*a.index, *b.index]))
    return pd.DataFrame({"a": a.reindex(names), "b": b.reindex(names)})


def _flat(about: Mapping[str, Any], before: str = "") -> Iterator[tuple[str, Any]]:
    for name, value in about.items():
        if isinstance(value, Mapping):
            yield from _flat(value, f"{before}{name}.")
        else:
            yield before + name, value


def _text(value: object) -> str:
    return "" if value is None or value is np.nan else str(value)
