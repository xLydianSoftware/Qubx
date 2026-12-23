"""One description of a run: checked, simulated, varied and traded on paper without saying anything twice."""

import inspect
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
import yaml

from qx.audit import audit, unsettled
from qx.data import Fees, load
from qx.data.loader import Columns, Fills, load_data
from qx.data.source import Source
from qx.impact import square_root
from qx.live.sinks import Sink
from qx.market import Instrument, Market, Stream, stream
from qx.panel import Panel, Table
from qx.result import Result
from qx.saved import code_of, described, restored
from qx.schedule import in_order
from qx.simulate import Latency, decision_times, signals_at, simulate
from qx.strategy import AnyStrategy, Base, bundle
from qx.sweep import by_data, metrics_of, variants

logger = logging.getLogger(__name__)

# what `impact` is measured on: half of its 30 days have to be known before the first order
DAILY = Stream("ohlc", "1D", ("close", "volume"), history="45D")
# what `settings` may have; the rest of `simulate` are fields of a Run, or not for users
SETTINGS = tuple(
    name
    for name in inspect.signature(simulate).parameters
    if name not in ("strategy", "market", "start", "stop", "capital", "latency", "impact_bps", "x")
)


class Checked(dict):
    """What `Run.check` found, printed as a line for each."""

    def __repr__(self) -> str:
        return "\n".join(f"{name}: {what}" for name, what in self.items())


@dataclass(frozen=True)
class Run:
    """
        run = qx.Run(Trend(fast=10), universe=["BINANCE.UM:BTCUSDT"], capital=100_000, impact=1.0)
        run.check()
        result = run.simulate("2024-01-01", "2026-01-01")

    `universe`, `fills`, `fees`, `sources`: as in `load`, which reads the streams that the strategy names in `data()`.
    `universe` may also be a function of the strategy, start and stop that names the instruments, such as those that its
    signals choose at any time in between: minutes of a whole exchange are many.
    Prices of your own: `universe=[qx.Instrument("MINE:A", tick=0.01, lot=0.001, maker=0.0002, taker=0.0005)]` says the
    trading rules, and `fills` names the stream or the table with the bars, such as "px" or "mine:prices".
    `capital`: a number is one account for all. `{"A": 50_000, "B": 50_000}` gives each of these exchanges its own.
    `impact`: the coefficient of `qx.impact.square_root` over the daily volume of what fills orders, or a panel as
    `simulate` takes it. "usual": 1 on bars, and None on events, which have a book instead. None: orders pay no more for
    their size.
    `settings`: everything else `simulate` takes, such as `{"spread_bps": 1.0, "leverage": 3}`.
    """

    strategy: AnyStrategy
    universe: str | Iterable[str | Instrument] | Callable[[Any, str, str], Iterable[str]]
    capital: float | dict[str, float] = 100_000.0
    impact: float | Panel | Literal["usual"] | None = "usual"
    latency: Latency | None = "0s"
    fills: Fills = None
    fees: Mapping[str, Fees] | None = None
    sources: Mapping[str, Source] | None = None
    settings: Mapping[str, Any] | None = None

    def __post_init__(self):
        if not isinstance(self.strategy, Base):
            raise TypeError(f"strategy is {self.strategy!r}; give an instance, such as {_name(self.strategy)}()")
        on_bars = isinstance(self.fills, str | None)
        if on_bars and not self.strategy.data():
            raise ValueError(
                f"{_name(self.strategy)} names no data: write def data(self): return {{'px': qx.bars('1h')}}"
            )
        if not (isinstance(self.universe, str) or callable(self.universe)):
            object.__setattr__(self, "universe", tuple(self.universe))
        if isinstance(self.impact, str):
            if self.impact != "usual":
                raise ValueError(f"impact is {self.impact!r}; it can be 'usual', a number, a Panel or None")
            object.__setattr__(self, "impact", 1.0 if on_bars else None)
        elif self.impact is not None and not on_bars:
            raise ValueError("fills on events meet the book itself: leave out impact")
        own = {"capital": "capital", "latency": "latency", "impact_bps": "impact"}
        if twice := [name for name in own if name in (self.settings or {})]:
            raise ValueError(f"settings has {twice[0]!r}; write Run(..., {own[twice[0]]}=...) instead")
        if unknown := [name for name in self.settings or {} if name not in SETTINGS]:
            raise ValueError(f"no setting is called {unknown[0]!r}; there are: {', '.join(SETTINGS)}")

    def market(self, start: str, stop: str) -> Market:
        """What the strategy's `signals` get for a run over `(start, stop]`: also the history before `start`."""
        return self._market([self.strategy], start, stop)

    def signals(self, start: str, stop: str) -> Any:
        """
        What `decide` reads as `x`, with a row per decision in `(start, stop]`:
        `run.signals("2024-01-01", "2024-02-01").side.frame()`.
        """
        seen = signals_at(self.strategy, self.market(start, stop), decision_times(self.strategy, start, stop))
        return bundle("Seen", seen)

    def simulate(self, start: str, stop: str) -> Result:
        code = code_of(self.strategy)
        market = self.market(start, stop)
        terms, daily = self._terms(market, start, stop)
        result = simulate(self.strategy, market, start, stop, **terms)
        made = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
        about = {"start": str(start), "stop": str(stop), "made": made, "code": code, "data": market.snapshots | daily}
        run = described(self)
        if "not_saved" in run:
            about["text"] = str(self.strategy)
        return replace(result, about={"run": run, **about})

    def sweep(self, grid: dict[str, list[Any]], start: str, stop: str, threads: int = 8) -> pd.DataFrame:
        """One row of metrics per combination of the grid's values, which are parameters of the strategy."""
        strategies = variants(self.strategy, grid)
        groups, tables = by_data(strategies), []
        for places in groups:
            alike = [strategies[k] for k in places]
            market = self._market(alike, start, stop)
            terms = self._terms(market, start, stop)[0]
            tables.append(metrics_of(alike, list(grid), market, start, stop, threads, **terms))
        return pd.concat(tables).iloc[np.argsort(np.concatenate(groups))]

    def check(self, start: str | None = None, stop: str | None = None) -> Checked:
        """
        Runs a few days, by default the five that ended three days ago, and raises on what would spoil a long run: a
        stream without data, a signal that sees the future or never has a value, orders that are all refused. Returns
        what else to know, such as whether the streams have enough history, or that no order was sent.
        """
        last = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta("3D")
        start, stop = str(start or last - pd.Timedelta("5D")), str(stop or last)
        self.strategy.check()
        in_order(start, stop)
        times = decision_times(self.strategy, start, stop)
        if self.strategy.schedule() and not len(times):
            raise ValueError(f"no decision in {start} .. {stop}; give check() a longer time")
        market = self.market(start, stop)
        changed = audit(self.strategy, market, start, stop)
        if len(changed):
            raise ValueError(f"signals that change once later data is gone, so they see the future:\n{changed}")
        known = {name: _known(table) for name, table in market.data.items()}
        if empty := [f"{name}.{c}" for name, shares in known.items() for c, share in shares.items() if not share]:
            raise ValueError(f"no data in {start} .. {stop} for: {', '.join(empty)}; check their table and universe")
        differ = self._unsettled(market, start, stop, times)
        history = f"too short in data(): with more, the first decision reads other values: {', '.join(differ)}"
        if not differ:
            history = "long enough for the first decision, which reads the same with twice as much"
        if not len(times):
            history = "not looked at, as nothing is decided"
        terms = self._terms(market, start, stop)[0]
        result = simulate(self.strategy, market, start, stop, **terms)
        why, fills = result.refused.why.value_counts(), len(result.fills)
        if not fills:
            seen = signals_at(self.strategy, market, times)
            if unknown := [s for s, of in seen.items() if isinstance(of, Panel) and not of.known().values.any()]:
                raise ValueError(f"{', '.join(unknown)} never has a value: is the history in data() long enough?")
            if len(why):
                reasons = ", ".join(f"{n} x {reason}" for reason, n in why.items())
                raise ValueError(f"every order in {start} .. {stop} was refused: {reasons}")
            fills = "none, as no order was sent. If it trades more often than that, look into decide()"
        about = {"instruments": len(market.names), "fills": fills, "history": history}
        for name, shares in known.items():
            values = ", ".join(f"{c} {share:.1%}" for c, share in shares.items())
            about[name] = f"{market.data[name].columns}; with a value: {values}"
        return Checked(about | {f"refused: {reason}": n for reason, n in why.items()})

    def paper(
        self,
        path: str,
        duration: str,
        name: str | None = None,
        copy: str | None = None,
        sinks: Sequence[Sink] = (),
        control: str | None = None,
        read_only: bool = False,
        seen: str | None = None,
    ) -> None:
        """
        Trades live prices with paper money for `duration` and writes a journal to `path`. The machine's settings say
        where the prices come from: `live_data` in ~/.qubx/config.json, see docs/live.md. Orders meet what `fills`
        names, bars or events, as in a simulation, and pay fees and funding; a warning names what else the run sets,
        which paper does not have.

        Started again with the same journal, it goes on. `copy`: the url of a Redis that keeps all of it under `name`,
        which no other run may have, so that it also goes on where the file is not. `sinks` get what is written to the
        journal. `control`: where people can look at it and call its actions over HTTP, as "8080" for this machine only
        or "0.0.0.0:8080". No server can delay a decision.
        `read_only`: it decides and writes its orders down, and none is sent.
        `seen`: a folder that keeps every event the run hears, for `qx.events.kept` and a simulation of the same.
        """
        from qx.live.beside import Beside
        from qx.live.loop import paper  # needs packages that only live runs have
        from qx.live.ticking import paper_on_events

        if callable(self.universe):
            raise ValueError("paper trading does not know its stop: give universe as names")
        names = self.universe if isinstance(self.universe, str) else [x for x in self.universe if isinstance(x, str)]
        if len(names) < len(tuple(self.universe)):
            raise ValueError(
                "paper trading has the prices of an exchange: give what it lists by name, not as Instrument"
            )
        if self._own_bars():
            raise ValueError(f"paper trading fills orders on an exchange's bars, such as '1min', not {self.fills!r}")
        if copy and not name:
            raise ValueError("give the run a name: under that of its strategy another one would take over its copy")
        on_bars = isinstance(self.fills, str | None)
        used = {"impact": self.impact is not None, "settings": self.settings}
        used["latency"] = on_bars and self.latency != "0s"
        if unused := [name for name, value in used.items() if value]:
            logger.warning("paper trading does without: %s", ", ".join(unused))
        beside = Beside(path, name or _name(self.strategy), copy, sinks, control)
        if on_bars and seen:
            raise ValueError("on bars a run hears no events, which `seen` would keep")
        if on_bars:
            data = {"fills": self.fills, "fees": self.fees, "sources": self.sources}
            paper(self.strategy, names, self.capital, beside, duration, read_only, **data)
        elif read_only:
            raise ValueError("on events a strategy hears what its orders do, so read_only is for runs on bars")
        elif isinstance(self.capital, dict):
            raise ValueError("on events paper trading has one account; give capital as a number")
        elif isinstance(self.fills, Mapping):
            raise ValueError("paper trading takes the same events of every exchange; give fills as a tuple")
        elif self.latency is None:
            raise ValueError("on events an order has a way to go: give latency a time, such as '50ms'")
        else:
            events = (self.fills, self.latency, seen)
            own = {"fees": self.fees, "sources": self.sources}
            paper_on_events(self.strategy, names, self.capital, beside, duration, *events, **own)

    def save(self, path: str | Path) -> None:
        """As a yaml file, for `Run.load`."""
        about = described(self)
        if lost := about.get("not_saved"):
            raise ValueError(f"a file cannot hold {', '.join(lost)}")
        Path(path).write_text(yaml.safe_dump(about, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """From a yaml file, or from the folder of a saved result."""
        path = Path(path)
        folder = path.is_dir()
        about = yaml.safe_load((path / "about.yaml" if folder else path).read_text())
        about = restored(about["run"] if folder else about)
        have = [f.name for f in fields(cls)]
        if unknown := about.keys() - set(have):
            raise ValueError(f"{path}: a run has no {', '.join(sorted(unknown))}; it has: {', '.join(have)}")
        return cls(**about)

    def _market(self, alike: Sequence[AnyStrategy], start: str, stop: str) -> Market:
        """For strategies that ask for the same streams: what any of them needs."""
        names = self.universe
        if not isinstance(names, Iterable):
            names = dict.fromkeys(name for strategy in alike for name in names(strategy, start, stop))
        market = load(alike[0].data(), names, start, stop, self.fills, self.fees, self.sources)
        return market.apart() if isinstance(self.capital, dict) else market

    def _unsettled(self, market: Market, start: str, stop: str, times: np.ndarray) -> list[str]:
        """The signals that the first decision would read differently if the streams had more history."""
        if not len(times):
            return []
        streams = {name: stream(asked) for name, asked in self.strategy.data().items()}
        more = {name: replace(s, history=_more(s)) for name, s in streams.items()}
        longer = load(more, self._same(market), start, stop, self.fills, self.fees, self.sources)
        return unsettled(self.strategy, market, longer, times[0])

    def _own_bars(self) -> Stream | None:
        """What fills orders, if it is a stream or a table by name."""
        if not isinstance(self.fills, str):
            return None
        streams = self.strategy.data()
        return stream(streams.get(self.fills, self.fills)) if self.fills in streams or ":" in self.fills else None

    def _same(self, market: Market) -> list[str | Instrument]:
        """The instruments of a market, to load more about them."""
        given = () if isinstance(self.universe, str) or callable(self.universe) else self.universe
        own = {x.name: x for x in given if isinstance(x, Instrument)}
        return [own.get(name, name) for name in market.names]

    def _terms(self, market: Market, start: str, stop: str) -> tuple[dict[str, Any], dict[str, int | str]]:
        """What `simulate` is told, and the versions of the tables that were read for it."""
        terms: dict[str, Any] = {"capital": self.capital, "latency": self.latency, **(self.settings or {})}
        if self.impact is None or isinstance(self.impact, Panel):
            return terms | {"impact_bps": self.impact}, {}
        px = self._own_bars()
        asked = replace(DAILY, name=px.name, where=px.where, by=px.by) if px else DAILY
        try:
            daily = load_data({"px": asked}, self._same(market), start, stop, self.sources)
        except LookupError as why:
            raise LookupError(
                f"{why}. What an order moves is measured on daily volume; impact=None leaves it out"
            ) from why
        return terms | {"impact_bps": square_root(daily.px, float(self.impact))}, daily.snapshots


def _more(asked: Stream) -> str:
    """Twice the history. Of bars that ask for none, what 1,000 of them take: an average may need as many."""
    history = 2 * pd.Timedelta(asked.history)
    if not history and isinstance(asked.every, str):
        history = 1000 * pd.Timedelta(asked.every)
    return str(history)


def _name(strategy: object) -> str:
    return strategy.__name__ if isinstance(strategy, type) else type(strategy).__name__


def _known(table: Table) -> dict[str, float]:
    """The share of values that are there, of the columns that the signals read, or else of those `on_data` gets."""
    assert isinstance(table.columns, Columns)
    used = table.columns.used
    values = {c: table.columns[c].values for c in used} if used else table.rows().columns
    return {c: float(np.isfinite(v).mean()) if v.size else 0.0 for c, v in values.items()}
