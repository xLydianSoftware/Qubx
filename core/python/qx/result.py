"""
A finished run: equity, fills, positions, and the P&L in parts.

Every amount belongs to the time of its own row, `(the row before, this one]`, is in the reporting currency, and has the
sign with which it changes the equity. So in every row the parts add up to the change of the equity, any slice can be
summed, and a curve is a `.cumsum()`.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from enum import IntEnum
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
import yaml

from qx.orders import LEFT, LIQUIDATED, REFUSALS, SETTLED
from qx.shown import each, load, save
from qx.trips import trips

YEAR = pd.Timedelta("365D")
UNKNOWN_COST = REFUSALS[14]
OF_INSTRUMENTS = ("price", "slippage", "funding", "fees")
OF_ACCOUNTS = ("transfers", "currency")
TABLES = ("equities", "rates", *OF_ACCOUNTS, "fills", "refused")


@dataclass(frozen=True)
class Cells:
    """Report time x instrument."""

    qty: pd.DataFrame
    mark: pd.DataFrame
    notional: pd.DataFrame  # signed like the position
    price: pd.DataFrame  # what prices did to the position, as if orders had filled at the price seen
    slippage: pd.DataFrame  # what they paid over it
    funding: pd.DataFrame
    fees: pd.DataFrame  # of the exchange, also for a liquidation or a delivery

    def rows(self, which: slice) -> Self:
        return type(self)(**{f.name: getattr(self, f.name).iloc[which] for f in fields(self)})


@dataclass(frozen=True)
class Metrics:
    """
    Of a whole result. Money is in the reporting currency; the last six add up to the change of the equity. Once the
    equity is zero or below, all is lost whatever comes after: a return and drawdown of -100% and no Sharpe ratio. The
    averages are of the time before.
    """

    return_pa: float  # compounded
    sharpe: float  # of the returns from row to row, a year
    max_drawdown: float  # of the equity's peak
    leverage: float  # size of all positions over the equity, on average
    turnover: float  # traded a day, over the average equity
    fills: int
    refused: int
    price: float
    slippage: float
    funding: float
    fees: float
    transfers: float
    currency: float

    def __str__(self) -> str:
        return (
            f"a year       {self.return_pa:+.1%}, Sharpe {self.sharpe:.2f}, max drawdown {self.max_drawdown:.1%}\n"
            f"positions    {self.leverage:.2f}x the equity, {self.turnover:.2f}x traded a day, "
            f"{self.fills:,} fills, {self.refused:,} refused"
        )


@dataclass(frozen=True)
class Result:
    start: pd.Timestamp
    # owned at the start, by account
    capital: pd.Series
    # of each instrument
    account: pd.Series
    cells: Cells
    # report time x account: owned at the end of the row, money on its way to the account included; what a unit of its
    # currency is worth; what transfers brought and took; what the change of that worth did to the money in it
    equities: pd.DataFrame
    rates: pd.DataFrame
    transfers: pd.DataFrame
    currency: pd.DataFrame
    # `row` is the time of the row that has it in its parts: one at the open after a row counts in the next, one the
    # strategy never heard of in none. `fee` and `slippage` are signed like the parts; `why`: order, settled or
    # liquidated; `tag`: its name where the strategy has `tags()`, "" for none; `held`: the position after it; `made`:
    # what the instrument made in the row up to it
    fills: pd.DataFrame
    refused: pd.DataFrame
    # what orders were matched on: "bars", "quotes" or "book"
    fidelity: str
    # how a `Run` made it, in plain values: settings, time, versions of the code and of each table of data
    about: dict[str, Any] | None = None
    # what the strategy's `shows` returned, with a Series or a DataFrame over all decisions in the place of each value
    shown: Any = None

    @classmethod
    def from_kernel(cls, market, accounts: list[str], kernel, tags: type[IntEnum] | None = None) -> Self:
        """The first row of the kernel's report is the start, before anything was traded."""
        report, names = kernel.report, market.names
        at = pd.DatetimeIndex(report["at"])
        table = lambda column, over: report[column].reshape(len(at), len(over))
        rate, owned = table("rate", accounts), table("owned", accounts)
        for name in (a for a, r in zip(accounts, rate[0], strict=True) if np.isnan(r)):
            raise ValueError(
                f"what the money in account {name!r} is worth is unknown at the start: {market.rates[name]} has no "
                f"price up to {at[0]}. Start the run after its first price"
            )
        of = np.array([accounts.index(i.account) for i in market.instruments], int)
        frame = lambda cells, over: pd.DataFrame(cells, at[1:], over, copy=False)

        def cells(column: str) -> pd.DataFrame:
            values = table(column, names)[1:]
            return frame(values if (rate == 1).all() else values * rate[1:, of], names)

        inside = {name: frame(table(name, names)[1:], names) for name in ("qty", "mark")}
        rates_of = lambda instrument, row: rate[row, of[instrument]]
        return cls(
            at[0],
            pd.Series(owned[0] * rate[0], accounts),
            pd.Series([i.account for i in market.instruments], names, dtype=object),
            Cells(**inside, **{name: cells(name) for name in ("notional", *OF_INSTRUMENTS)}),
            frame(owned[1:] * rate[1:], accounts),
            frame(rate[1:], accounts),
            frame(table("transfers", accounts)[1:] * rate[1:], accounts),
            frame(owned[:-1] * np.diff(rate, axis=0), accounts),
            _fills(kernel.fills(), names, at, rates_of, tags),
            _refused(kernel.refused(), (*names, *(f"account {a}" for a in accounts))),
            market.fidelity,
        )

    @cached_property
    def equity(self) -> pd.Series:
        return self.equities.sum(axis=1, skipna=False).rename("equity")

    def pnl(
        self, by: Literal["time", "month", "year", "instrument", "account"] | Mapping[str, Iterable[str]] = "time"
    ) -> pd.DataFrame:
        """
        A column per part, which add up to the change of the equity. `transfers` and `currency` belong to accounts, so
        a table by instrument, of those that traded or held something, does not have them.
        By groups, `{"A/B": ["X:A", "X:B"]}`, such as those of `Panel.baskets`, there is a row for each of them.
        """
        if isinstance(by, Mapping):
            return self._by_group(by)
        if by == "instrument":
            return self._by_instrument[
                (self._by_instrument != 0).any(axis=1) | self._by_instrument.index.isin(self._used)
            ]
        if by == "account":
            parts = (
                self._by_instrument.groupby(self.account.to_numpy()).sum().reindex(self.capital.index, fill_value=0.0)
            )
            return parts.assign(**{name: getattr(self, name).sum(axis=0) for name in OF_ACCOUNTS})
        if by == "time":
            parts = {name: getattr(self.cells, name).sum(axis=1, skipna=False) for name in OF_INSTRUMENTS}
            return pd.DataFrame(parts | {name: getattr(self, name).sum(axis=1) for name in OF_ACCOUNTS})
        if by in ("month", "year"):
            parts = self.pnl()
            # a row belongs to the time before its end: the one of midnight on January 1 to December
            return parts.groupby(pd.DatetimeIndex(parts.index - pd.Timedelta("1ns")).to_period(by[0].upper())).sum()
        raise ValueError(f"by is {by!r}; it can be 'time', 'month', 'year', 'instrument' or 'account'")

    def _by_group(self, groups: Mapping[str, Iterable[str]]) -> pd.DataFrame:
        whose: dict[str, str] = {}
        for group, name in ((group, name) for group, names in groups.items() for name in names):
            if name not in self._by_instrument.index:
                raise LookupError(f"{name} of {group} was not in this run")
            if whose.setdefault(name, group) != group:
                raise ValueError(f"{name} is in {whose[name]} and in {group}, and nobody knows whose its P&L is")
        parts = self._by_instrument.loc[list(whose)]
        return parts.groupby(list(whose.values())).sum().reindex(list(groups), fill_value=0.0)

    def positions(self) -> pd.DataFrame:
        """A row per report time and instrument that held something then or since the time before, with its parts."""
        columns = {f.name: getattr(self.cells, f.name).to_numpy() for f in fields(Cells)}
        some = np.logical_or.reduce([columns[name] != 0 for name in ("qty", *OF_INSTRUMENTS)])
        rows, places = np.nonzero(some)
        names = pd.Categorical.from_codes(places, self.cells.qty.columns)
        out = {"time": self.cells.qty.index[rows], "instrument": names}
        return pd.DataFrame(out | {name: values[rows, places] for name, values in columns.items()})

    def trips(self) -> pd.DataFrame:
        """
        A row for each time an instrument held something, until it held nothing or the other side: `opened`, `closed`
        (NaT for what is held at the end), how long it `lasted`, the `most` it held, its `pnl` with fees and funding,
        and the tags of its first and last fill. The `pnl` of all is that of the run, without transfers and currency.
        """
        return trips(self.cells, self.fills, self.start)

    def between(self, start: str | pd.Timestamp, stop: str | pd.Timestamp) -> Self:
        """The rows in `(start, stop]`, as if the run had begun at `start` with what it held and owned then."""
        start, stop = _time(start), _time(stop)
        edges = np.append(self.start.to_datetime64(), self.equities.index.to_numpy())
        for t in (start, stop):
            if t.to_datetime64() not in edges:
                near = pd.Timestamp(edges[edges <= t.to_datetime64()].max(initial=edges[0]))
                raise ValueError(f"no row ends at {t}; one ends at {near}. Simulate with a finer `report` to cut there")
        if start >= stop:
            raise ValueError(f"nothing lies between {start} and {stop}")
        first, last = np.searchsorted(edges, [start.to_datetime64(), stop.to_datetime64()])
        which = slice(first, last)
        within = lambda table, time: table[(time > start) & (time <= stop)].reset_index(drop=True)
        return replace(
            self,
            start=start,
            capital=self.equities.iloc[first - 1].rename(None) if first else self.capital,
            cells=self.cells.rows(which),
            **{name: getattr(self, name).iloc[which] for name in ("equities", "rates", *OF_ACCOUNTS)},
            fills=within(self.fills, self.fills.row),
            refused=within(self.refused, self.refused.time),
            shown=None if self.shown is None else each(self.shown, lambda t: t[(t.index > start) & (t.index <= stop)]),
        )

    @cached_property
    def metrics(self) -> Metrics:
        curve = np.concatenate([[self.capital.sum()], self.equity.to_numpy()])
        ruined = self.ruined is not None
        solvent = self.equity.index < self.ruined if ruined else slice(None)
        equity = self.equity[solvent]
        returns = np.diff(curve) / curve[:-1]
        span = self.equity.index[-1] - self.start
        a_year, spread = len(returns) * (YEAR / span), returns.std()
        parts = self.pnl().sum().to_dict()
        return Metrics(
            return_pa=-1.0 if ruined else float((curve[-1] / curve[0]) ** (YEAR / span) - 1),
            sharpe=float(returns.mean() / spread * np.sqrt(a_year)) if spread and not ruined else np.nan,
            max_drawdown=-1.0 if ruined else float((curve / np.maximum.accumulate(curve) - 1).min()),
            leverage=float((self.gross[solvent] / equity).mean()),
            turnover=float(self.fills.notional.sum() / (span / pd.Timedelta("1D")) / equity.mean()),
            fills=len(self.fills),
            refused=len(self.refused),
            **{str(name): float(value) for name, value in parts.items()},
        )

    @cached_property
    def ruined(self) -> pd.Timestamp | None:
        """The first row that ended with nothing left."""
        lost = self.equity.index[self.equity <= 0]
        return lost[0] if len(lost) else None

    @cached_property
    def gross(self) -> pd.Series:
        """Size of all positions."""
        return self.cells.notional.abs().sum(axis=1).rename("gross")

    def __repr__(self) -> str:
        """What to know first, then what ran, on which terms, how it did and where that came from."""
        m, ended = self.metrics, self.equity.index[-1]
        lines = []
        if unknown := int((self.refused.why == UNKNOWN_COST).sum()):
            lines.append(f"{unknown:,} orders refused: their spread or impact was unknown")
        if not m.slippage and self.fidelity == "bars":
            lines.append("no slippage: orders paid no spread and no impact")
        run = (self.about or {}).get("run", {})
        if run:
            said = f"{run['strategy'].rpartition(':')[2]}({_said(run.get('parameters'))})"
            lines += [_short(line) for line in (self.about or {}).get("text", said).splitlines()]
            terms = {name: run.get(name) for name in ("impact", "latency", "fees")} | (run.get("settings") or {})
            if terms := {name: value for name, value in terms.items() if value is not None}:
                lines.append(f"terms        {_said(terms)}")
        lines.append(f"period       {self.start} to {ended}, filled on {self.fidelity}")
        if self.ruined is not None:
            lines.append(f"ruined       on {self.ruined}")
        first, last = self.capital.sum(), self.equity.iloc[-1]
        lines.append(f"equity       {first:,.0f} to {last:,.0f}, {last / first - 1:+.1%}")
        a_year, positions = str(m).splitlines()
        short = ended - self.start < pd.Timedelta("30D")  # too short to say what a year would be
        lines += [f"max drawdown {m.max_drawdown:.1%}" if short else a_year, positions]
        if len(closed := self.trips().dropna(subset="closed")):
            won = closed.pnl > 0
            of_each = {"average win": closed.pnl[won].mean(), "average loss": closed.pnl[~won].mean()}
            money = _money({name: value for name, value in of_each.items() if pd.notna(value)})
            lasted = closed.lasted.median().round("s")
            lines.append(f"trips        {len(closed):,} closed, {won.mean():.1%} won, {money}, half within {lasted}")
        parts = {name: getattr(m, name) for name in (*OF_INSTRUMENTS, *OF_ACCOUNTS)}
        lines.append("P&L          " + _money({n: v for n, v in parts.items() if v or n in OF_INSTRUMENTS}))
        made = self.pnl("instrument").sum(axis=1).sort_values(ascending=False, kind="stable")
        if len(made) <= 6:
            lines.append("instruments  " + _money(made))
        else:
            lines += [f"best of {len(made):<5}" + _money(made[:3]), "worst        " + _money(made[:-4:-1])]
        return "\n".join(lines)

    def plot(self) -> Any:
        """Equity, drawdown, exposure and the P&L of each part, as a figure of matplotlib (`qx[plot]`)."""
        try:
            from qx.plot import figure  # nothing else needs matplotlib
        except ModuleNotFoundError as why:
            raise ModuleNotFoundError("a plot needs matplotlib: uv add 'qubx-core[plot]'", name=why.name) from None

        return figure(self)

    def save(self, folder: str | Path) -> None:
        """Into a new folder: `about.yaml` for people and `Run.load`, and a parquet file per table."""
        if self.about is None:
            raise ValueError("this result does not know how it was made: simulate with qx.Run(...) to save it")
        folder = Path(folder)
        folder.mkdir(parents=True)
        own = {"from": str(self.start), "owned": self.capital.to_dict(), "account": self.account.to_dict()}
        text = {**self.about, **own, "fidelity": self.fidelity, "metrics": asdict(self.metrics)}
        (folder / "about.yaml").write_text(yaml.safe_dump(text, sort_keys=False))
        cells = {f.name: getattr(self.cells, f.name) for f in fields(Cells)}
        for name, table in ({name: getattr(self, name) for name in TABLES} | cells).items():
            table.to_parquet(folder / f"{name}.parquet")
        if self.shown is not None:
            save(self.shown, folder / "shown")

    @classmethod
    def load(cls, folder: str | Path) -> Self:
        folder = Path(folder)
        about = yaml.safe_load((folder / "about.yaml").read_text())
        about.pop("metrics")
        table = lambda name: pd.read_parquet(folder / f"{name}.parquet")
        return cls(
            start=_time(about.pop("from")),
            capital=pd.Series(about.pop("owned")),
            account=pd.Series(about.pop("account"), dtype=object),
            cells=Cells(**{f.name: table(f.name) for f in fields(Cells)}),
            fidelity=about.pop("fidelity"),
            about=about,
            **{name: table(name) for name in TABLES},
            shown=load(folder / "shown") if (folder / "shown").exists() else None,
        )

    @cached_property
    def _by_instrument(self) -> pd.DataFrame:
        return pd.DataFrame({name: getattr(self.cells, name).sum(axis=0) for name in OF_INSTRUMENTS})

    @cached_property
    def _used(self) -> pd.Index:
        held = self.cells.qty.columns[(self.cells.qty != 0).any(axis=0)]
        return held.union(self.fills.instrument.unique())


def _fills(
    columns: dict[str, np.ndarray],
    names: tuple[str, ...],
    at: pd.DatetimeIndex,
    rates: Callable[[np.ndarray, np.ndarray], np.ndarray],
    tags: type[IntEnum] | None,
) -> pd.DataFrame:
    out = pd.DataFrame(columns)
    row, instrument = columns["row"], columns["instrument"]
    worth = rates(instrument, np.minimum(row, len(at) - 1))
    out["notional"] *= worth
    out["fee"] *= worth
    out["made"] *= worth
    out["slippage"] = 0.0 - out["slippage"] * worth
    out["row"] = at.append(pd.DatetimeIndex([pd.NaT]))[np.minimum(row, len(at))]
    out["instrument"] = np.asarray(names, dtype=object)[instrument]
    out["time"] = pd.DatetimeIndex(out["time"])
    why = np.select([out.order == SETTLED, out.order == LIQUIDATED], [1, 2], 0)
    out["why"] = pd.Categorical.from_codes(why, ["order", "settled", "liquidated"])
    if tags is not None:
        used, which = np.unique(columns["tag"], return_inverse=True)
        said = {0: "", LEFT: "LEFT"} | {tag.value: tag.name for tag in tags}
        out["tag"] = pd.Categorical.from_codes(which, [said.get(tag, str(tag)) for tag in used.tolist()])
    return out


def _time(text: str | pd.Timestamp) -> pd.Timestamp:
    time = pd.Timestamp(text)
    if not isinstance(time, pd.Timestamp):
        raise ValueError(f"{text!r} is not a time")
    return time


def _said(values: dict[str, Any] | None) -> str:
    return ", ".join(f"{name}={value}" for name, value in (values or {}).items())


def _short(text: str, most: int = 300) -> str:
    return text if len(text) <= most else f"{text[:most]} ..."


def _money(amounts: Mapping[str, float] | pd.Series) -> str:
    return ", ".join(f"{name} {value:+,.0f}" for name, value in amounts.items())


def _refused(columns: dict[str, np.ndarray], names: tuple[str, ...]) -> pd.DataFrame:
    """There can be a hundred million, so the texts are categories."""
    out = pd.DataFrame(columns)
    out["time"] = pd.DatetimeIndex(out["time"])
    out["why"] = np.searchsorted(sorted(REFUSALS), out.why)
    for column, texts in ("instrument", names), ("why", [REFUSALS[k] for k in sorted(REFUSALS)]):
        out[column] = pd.Categorical.from_codes(out[column], texts).remove_unused_categories()
    return out
