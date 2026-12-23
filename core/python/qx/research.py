"""Judging signals and weights before they are a strategy. Plain functions over the panels that `signals` works with.

    members = d.px.quote_volume > 1e7
    research.screen({"carry": carry, "trend": trend}, d.px.close, {"all": members, "large": members & large})

`later` reads the future, to judge a signal by what followed it. Nothing a strategy trades on may use it.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from qx.ops import cs, ts
from qx.panel import Panel

YEAR = pd.Timedelta("365D").value


def later(close: Panel, rows: int) -> Panel:
    """The return of the `rows` rows after each one. It looks ahead by design."""
    price = close.floats()
    out = np.full(close.shape, np.nan)
    out[:-rows] = price[rows:] / price[:-rows] - 1
    return close.like(out)


def rank_corr(x: Panel, y: Panel) -> Panel:
    """Each row's Spearman correlation, over the instruments known in both."""
    both = ~np.isnan(x) & ~np.isnan(y)
    return cs.corr(cs.rank(x.where(both)), cs.rank(y.where(both)))


def ic(signal: Panel, close: Panel, horizons: Sequence[int] = (1, 5, 10, 20)) -> pd.DataFrame:
    """Information coefficient: the rank correlation with the return of the next `h` rows. A row per time."""
    return _columns({h: rank_corr(signal, later(close, h)) for h in horizons})


def decay(signal: Panel, close: Panel, rows: int = 10) -> pd.Series:
    """The mean rank correlation with the return of the 1st, 2nd, .. row after the signal alone."""
    came = ts.growth(close)
    return _columns({k: rank_corr(ts.shift(signal, k), came) for k in range(1, rows + 1)}).mean()


def ic_stats(ics: pd.DataFrame) -> pd.DataFrame:
    """Per horizon. Returns over `h` rows overlap, so `t` counts one observation in `h`."""
    stats = pd.DataFrame({"mean": ics.mean(), "std": ics.std(), "rows": ics.count()})
    stats["t"] = stats["mean"] / stats["std"] * np.sqrt(stats["rows"] / ics.columns.to_numpy())
    return stats


def quantiles(signal: Panel, close: Panel, horizon: int = 1, count: int = 10) -> pd.DataFrame:
    """The mean return over the next `horizon` rows of each quantile of the signal, lowest first. A row per time."""
    came, bins = later(close, horizon), cs.bins(signal, count)
    return _columns({b: cs.mean(came.where(bins == b)) for b in range(count)})


def corr(signals: Mapping[str, Panel]) -> pd.DataFrame:
    """How alike the signals order the instruments: the rank correlation of each pair, averaged over time."""
    names = list(signals)
    out = pd.DataFrame(np.eye(len(names)), names, names)
    for i, a in enumerate(names):
        for b in names[:i]:
            out.loc[a, b] = out.loc[b, a] = np.nanmean(rank_corr(signals[a], signals[b]))
    return out


def ranked_book(signal: Panel) -> Panel:
    """Weights in proportion to the rank: long the high half, short the low half, gross 1."""
    return cs.scale(cs.demean(cs.rank(signal)))


def earned(weights: Panel, close: Panel) -> pd.Series:
    """What weights held over the next row earned, before costs, as a share of the equity."""
    return _series(cs.sum(ts.shift(weights) * ts.growth(close)))


def traded(weights: Panel) -> pd.Series:
    """The share of the equity that each row's change of weights trades."""
    return _series(cs.sum(abs(ts.change(weights.fill(0)))))


def costs(books: Mapping[str, Panel], close: Panel, bps: Sequence[float] = (0, 2, 5, 10, 20)) -> pd.DataFrame:
    """The Sharpe ratio of each book at each cost of trading."""
    rows = {name: (earned(w, close), traded(w)) for name, w in books.items()}
    return pd.DataFrame({c: {name: sharpe(e - t * c / 1e4) for name, (e, t) in rows.items()} for c in bps})


def sharpe(returns: pd.Series) -> float:
    """A year's, from returns at even times."""
    a_year = YEAR / np.median(np.diff(pd.DatetimeIndex(returns.index).as_unit("ns").asi8))
    return returns.mean() / returns.std() * np.sqrt(a_year)


def screen(
    signals: Mapping[str, Panel],
    close: Panel,
    universes: Mapping[str, Panel],
    horizons: Sequence[int] = (1, 5, 10, 20),
    count: int = 10,
    bps: float = 5.0,
) -> pd.DataFrame:
    """
    A row per universe and signal: the IC at each horizon and its t at the first, the return of the highest quantile
    over the lowest, and the turnover and Sharpe ratio, before and after costs, of the book in proportion to the rank.
    """
    rows = {}
    for universe, members in universes.items():
        for name, signal in signals.items():
            inside = signal.where(members)
            stats = ic_stats(ic(inside, close, horizons))
            spread = quantiles(inside, close, horizons[0], count).mean()
            book = ranked_book(inside)
            gain, cost = earned(book, close), traded(book) * bps / 1e4
            rows[universe, name] = {f"ic_{h}": stats.loc[h, "mean"] for h in horizons} | {
                "t": stats["t"].iloc[0],
                "spread_bps": (spread.iloc[-1] - spread.iloc[0]) * 1e4,
                "turnover": traded(book).mean(),
                "sharpe": sharpe(gain),
                "sharpe_net": sharpe(gain - cost),
            }
    return pd.DataFrame(rows).T.rename_axis(["universe", "signal"])


def strongest(
    signals: Mapping[str, Panel],
    close: Panel,
    horizon: int = 5,
    least: float = 0.15,
    alike: float = 0.5,
    count: int = 10,
) -> dict[str, int]:
    """
    Up to `count` signals and their signs, best first, by the mean over the spread of their rank correlation with the
    return of the `horizon`th row alone. It must exceed `least`, and no two may correlate above `alike`.
    """
    came = ts.growth(close)
    ics = _columns({name: rank_corr(ts.shift(x, horizon), came) for name, x in signals.items()})
    score = ics.mean() / ics.std()
    chosen: dict[str, int] = {}
    for name in score.abs().sort_values(ascending=False).index:
        if len(chosen) == count or not abs(score[name]) > least:
            break
        sign = 1 if score[name] > 0 else -1
        others = (sign * s * np.nanmean(rank_corr(signals[name], signals[n])) for n, s in chosen.items())
        if all(c <= alike for c in others):
            chosen[name] = sign
    return chosen


def walk_forward(
    signals: Mapping[str, Panel],
    close: Panel,
    choose: Callable[[dict[str, Panel], Panel], dict[str, int]],
    book: Callable[[dict[str, Panel], Panel], Panel],
    start: str,
    train: str = "168D",
    test: str = "28D",
    history: str = "720D",
) -> tuple[Panel, pd.DataFrame]:
    """
    The weights of a book whose signals are chosen anew every `test`, and the signs chosen each time.

    `choose(signals, close)` sees the last `train` and gives the names and signs to use, such as `strongest`.
    `book(signals, close)` makes weights of those, with the `history` before them for its averages. Neither sees a row
    that had not ended, so a strategy may call this in `signals`.
    """
    weights, chosen = np.zeros(close.shape), {}
    step = pd.Timedelta(test).value
    for now in range(pd.Timestamp(start).value, close.end[-1] + 1, step):
        first, known = np.searchsorted(close.end, [now - pd.Timedelta(train).value, now], side="right")
        early, begin, stop = np.searchsorted(close.end, [now - pd.Timedelta(history).value, now, now + step])
        signs = choose({n: _rows(x, first, known) for n, x in signals.items()}, _rows(close, first, known))
        if signs:
            used = {n: sign * _rows(signals[n], early, stop) for n, sign in signs.items()}
            weights[begin:stop] = book(used, _rows(close, early, stop)).values[begin - early :]
        chosen[pd.Timestamp(now)] = signs
    return close.like(weights), pd.DataFrame(chosen, index=list(signals)).T.fillna(0).astype(int)


def _rows(x: Panel, first: int, stop: int) -> Panel:
    return Panel(x.values[first:stop], x.end[first:stop], x.instruments)


def _series(x: Panel) -> pd.Series:
    return x.frame().iloc[:, 0]


def _columns[Name: (int, str)](parts: Mapping[Name, Panel]) -> pd.DataFrame:
    return pd.DataFrame({name: _series(x) for name, x in parts.items()})
