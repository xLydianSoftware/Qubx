"""The market up to now: history from the lake, then the rows that the caller pushes."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from qx.data.catalog import LAKE, Catalog, about
from qx.data.fees import Fees
from qx.data.instruments import Instruments
from qx.data.loader import Columns, again, load
from qx.data.source import Source
from qx.live.gate import Gate
from qx.market import Market, Stream, stream
from qx.panel import Panel, Table
from qx.schedule import Every, Schedule, Time, after, moment, schedule

OHLC = {"open", "high", "low", "close"}
# a window can be asked for this long after newer bars came
LATE = 3600 * 10**9

type Offers = Callable[[str], frozenset[str] | None]


class Tail:
    """
    `window(t)` equals `load(streams, universe, t - span, t, fills)` once every row up to `t` is there.

    What is known has no gaps: a series counts for the gate up to its first hole, however much came after it. After the
    start, `since` says where the caller has to begin for each instrument, which is where the lake's rows end.
    `offers`: the columns the caller can push of a table, by its name without venue and length, or None; see `LiveData`.
    What it lacks is refused at once. A stream that names no columns has those of the lake's. Without `offers`: all.
    `streams` are bars; the table that fills orders is the stream `prices` when `fills` asks for one of its own. Without
    either there are none, for a strategy that lives on events alone.
    `first`: the earliest window that will be asked for, and from when on payments count; without it, `now`.
    A table of a source of one's own without `every` is read again for every window, and no decision waits for it.
    `apart`: each exchange has an account of its own.
    """

    def __init__(
        self,
        streams: Mapping[str, Stream | str],
        universe: str | Iterable[str],
        span: str,
        now: Time,
        fills: str | None = None,
        fees: Mapping[str, Fees] | None = None,
        wait: str = "20s",
        sources: Mapping[str, Source] | None = None,
        catalog: Catalog | None = None,
        offers: Offers | None = None,
        first: int | None = None,
        apart: bool = False,
    ):
        self.reach, self.began = pd.Timedelta(span).value, moment(now).value
        self.first = self.began if first is None else first
        catalog = catalog or Catalog(sources=sources)
        asked = {name: stream(what) for name, what in streams.items()}
        # rows of one's own, which are no bars
        rows = [name for name, what in asked.items() if _is_own(what, catalog) and not _has_bars(what, catalog)]
        self._again, self._sources = {name: asked.pop(name) for name in rows}, catalog.sources
        if offers:
            universe = [universe] if isinstance(universe, str) else list(universe)
            _refuse(asked, offers, {name.partition(":")[0] for name in universe}, catalog)
        market = load(streams, universe, self.first - self.reach, self.began, fills, fees, catalog=catalog)
        self._market = market.apart() if apart else market
        self.fills = next((n for n, table in market.data.items() if table is market.prices), "prices")
        if self.fills == "prices" and market.prices is not None:
            asked["prices"] = Stream("ohlc", fills)
        self.pushed = asked  # what the caller has to keep up to date
        self._series = {}
        for name, what in asked.items():
            table = self._market.bars if name == self.fills else self._market.data[name]
            offered = offers(catalog.find(what.name).bare) if offers else None
            columns = set(table.named or [c for c in table.columns if offered is None or c in offered])
            columns |= OHLC if name == self.fills else set()
            self._series[name] = _Rows(table, what, self.reach, self.began - self.first + LATE, columns)
        self.names, self.instruments = self._market.names, self._market.instruments
        # funding since `first` that nobody has taken yet: (time, instrument) -> rate
        self.payments: dict[tuple[int, str], float] = {}
        # a table with one value for all has one series, `all`
        series = frozenset((s, i) for s, rows in self._series.items() for i in rows.instruments)
        self.gate = Gate(series, wait, self.listing_ends(self.began))
        for name, rows in self._series.items():
            for i in range(len(rows.instruments)):
                self._tell(name, rows, i)

    def since(self, stream: str, instrument: str) -> pd.Timestamp:
        """Everything up to here is known, and what comes next is missing."""
        rows = self._series[stream]
        return moment(rows.known[rows.place[instrument]].until)

    def heard(self) -> dict[str, dict[str, int]]:
        """By exchange and stream, up to when something of it is known."""
        found: dict[str, dict[str, int]] = {}
        for of, rows in self._series.items():
            for name, known in zip(rows.instruments, rows.known, strict=True):
                its = found.setdefault(name.partition(":")[0], {})
                its[of] = max(its.get(of, 0), known.until)
        return found

    def add(self, stream: str, instrument: str, end, values: Mapping[str, float | np.ndarray]) -> None:
        """
        One or more final bars: when they end, and arrays or numbers per column. A bar that is told again changes
        nothing, since a decision may have been made on it.
        """
        rows = self._series[stream]
        i = rows.place[instrument]
        rows.put(i, np.atleast_1d(np.asarray(end, np.int64)), values)
        self._tell(stream, rows, i)

    def quiet(self, stream: str, instrument: str, start: int, stop: int) -> None:
        """The source has no bars in `(start, stop]` but those that were added."""
        rows = self._series[stream]
        i = rows.place[instrument]
        rows.known[i].add(start, stop)
        self._tell(stream, rows, i)

    def pay(self, instrument: str, time: int, rate: float) -> None:
        """
        What a perpetual paid. A window does not show it; it is for who keeps the account, who takes it out of
        `payments`. It may be told again, for a day.
        """
        if time > self.first:
            self.payments[time, instrument] = rate

    def last(self, t: int) -> np.ndarray:
        """The last price of each instrument up to `t`, NaN for one without a trade in all that is kept."""
        return self._series[self.fills].last("close", t)

    def listing_ends(self, now: int) -> dict[str, int]:
        """When the listing of each instrument ends, as is known now. This may ask for the listings and take a while."""
        known = Instruments()
        return {name: known.find(name, now).delisted for name in self.names}

    def window(self, t: int) -> Market:
        """Views, not copies: a row that comes late shows in the windows that were given out before."""
        tables = {name: rows.table(t) for name, rows in self._series.items()}
        if self._again:
            tables |= again(self._again, self.names, t - self.reach, t, self._sources)
        return replace(
            self._market, prices=tables.get(self.fills), data={name: tables[name] for name in self._market.data}
        )

    def _tell(self, stream: str, rows: "_Rows", i: int) -> None:
        # a bar settles its stream until the next one is due
        self.gate.closed(stream, rows.instruments[i], rows.due(rows.known[i].until) + rows.delay - 1)


@dataclass
class _Known:
    """Up to where there is no gap, and what is known beyond one."""

    until: int
    ahead: list[tuple[int, int]] = field(default_factory=list)

    def lacks(self, end: np.ndarray) -> np.ndarray:
        """Of bars that end then."""
        lacks = end > self.until
        for start, stop in self.ahead:
            lacks &= (end <= start) | (end > stop)
        return lacks

    def add(self, start: int, stop: int) -> None:
        if start > self.until:
            self.ahead.append((start, stop))
            return
        self.until = max(self.until, stop)
        while reached := [a for a in self.ahead if a[0] <= self.until]:
            self.ahead = [a for a in self.ahead if a[0] > self.until]
            self.until = max(self.until, *(stop for _, stop in reached))


class _Rows:
    """One stream's bars in arrays with room at the end."""

    def __init__(self, table: Table, stream: Stream, span: int, late: int, columns: set[str]):
        self.name, self.instruments = stream.name, table.instruments
        self.place = {name: i for i, name in enumerate(self.instruments)}
        self._like = table.like
        self.every: Schedule = schedule(stream.every) if stream.every else Every(f"{np.diff(table.starts)[0]}ns")
        self.reach = span + pd.Timedelta(stream.history).value
        self.late = late  # how far behind the newest bar a window may end
        self.delay = int(table.end[0]) - after(self.every, int(table.starts[0]))
        # when each bar ends, before the delay; the one before the first is where that begins
        self.edges = np.append(table.starts, table.end[-1] - self.delay)
        assert isinstance(table.columns, Columns)
        table.columns.read(sorted(columns))
        self.values = {c: table.columns[c].values for c in sorted(columns)}
        # a bar inside which its table ends is not whole
        whole = np.searchsorted(self.edges, table.columns.query.ends(sorted(columns)), side="right") - 1
        cut = np.flatnonzero((whole >= 0) & (whole < len(table.starts)))
        for values in self.values.values():
            values[whole[cut], cut] = np.nan
        some = np.logical_or.reduce([~np.isnan(v) for v in self.values.values()])
        last = np.where(some.any(axis=0), len(some) - some[::-1].argmax(axis=0), 0)
        self.known = [_Known(int(self.edges[k])) for k in last]
        self.rows = len(some)
        self._due: dict[int, int] = {}

    def put(self, i: int, end: np.ndarray, values: Mapping[str, float | np.ndarray]) -> None:
        if lacking := self.values.keys() - values.keys():
            raise ValueError(f"{self.name}: a bar came without {', '.join(sorted(lacking))}")
        self._extend(int(end.max()))
        edges = self.edges[: self.rows + 1]
        kept = (end > edges[0]) & self.known[i].lacks(end)
        at = np.searchsorted(edges, end[kept])
        if (stray := edges[np.minimum(at, self.rows)] != end[kept]).any():
            raise ValueError(f"{self.name}: no bar ends at {pd.Timestamp(end[kept][stray][0])}")
        for c, into in self.values.items():
            into[at - 1, i] = np.broadcast_to(values[c], len(end))[kept]
        for first, last in _runs(np.unique(at)):
            self.known[i].add(int(edges[first - 1]), int(edges[last]))

    def table(self, t: int) -> Table:
        self._extend(t)
        edges = self.edges[: self.rows + 1]
        first, last = np.searchsorted(edges[1:], [t - self.reach, t], side="right")
        if edges[first] > t - self.reach:
            raise ValueError(f"{self.name}: the bars of a window up to {pd.Timestamp(t)} are no longer kept")
        end = edges[first + 1 : last + 1] + self.delay
        columns = {c: Panel(v[first:last], end, self.instruments) for c, v in self.values.items()}
        return self._like(columns, edges[first:last])

    def last(self, column: str, t: int) -> np.ndarray:
        return last_known(self.values[column][: np.searchsorted(self.edges[1 : self.rows + 1], t, side="right")])

    def due(self, time: int) -> int:
        """When the first bar after `time` ends."""
        if time not in self._due:
            # the series of a stream are mostly at the same few times
            self._due = {**dict(list(self._due.items())[-8:]), time: after(self.every, time)}
        return self._due[time]

    def _extend(self, t: int) -> None:
        """Empty bars up to `t`. When the room is used up, what no window reaches is left behind."""
        if t < self.due(int(self.edges[self.rows])):
            return
        new = self.every.times(moment(self.edges[self.rows]), moment(t))
        rows = self.rows + len(new)
        if rows >= len(self.edges):
            left = max(
                0, int(np.searchsorted(self.edges[: self.rows + 1], new[-1] - self.reach - self.late, side="right")) - 1
            )
            rows, kept = rows - left, slice(left, self.rows)
            room = rows + rows // 4 + 16
            self.edges = np.concatenate(
                [self.edges[left : self.rows + 1], np.zeros(room - (self.rows - left), np.int64)]
            )
            for c, old in self.values.items():
                self.values[c] = np.full((room, len(self.instruments)), np.nan)
                self.values[c][: self.rows - left] = old[kept]
        self.edges[rows + 1 - len(new) : rows + 1] = new
        self.rows = rows


def last_known(values: np.ndarray) -> np.ndarray:
    """Of each column the last value that is there; NaN if there is none."""
    if not len(values):
        return np.full(values.shape[1], np.nan)
    last = len(values) - 1 - np.isfinite(values[::-1]).argmax(axis=0)
    return values[last, np.arange(values.shape[1])]


def _runs(places: np.ndarray) -> Iterator[tuple[int, int]]:
    """The first and last of each group of neighbours."""
    if len(places):
        cuts = np.flatnonzero(np.diff(places) > 1)
        yield from zip(places[np.append(0, cuts + 1)], places[np.append(cuts, -1)], strict=True)


def _is_own(what: Stream, catalog: Catalog) -> bool:
    return catalog.find(what.name).source != LAKE


def _has_bars(what: Stream, catalog: Catalog) -> bool:
    return bool(what.every or catalog.tables(catalog.find(what.name), None)[0].step)


def _refuse(asked: Mapping[str, Stream], offers: Offers, exchanges: set[str], catalog: Catalog) -> None:
    """Raises for all that nobody would push."""
    lacks = {name: why for name, what in asked.items() if (why := _lacking(what, offers, exchanges, catalog))}
    if lacks:
        raise LookupError("a live run cannot have:\n" + "\n".join(f"  {name}: {why}" for name, why in lacks.items()))


def _lacking(what: Stream, offers: Offers, exchanges: set[str], catalog: Catalog) -> str | None:
    if _is_own(what, catalog):
        return (
            f"{what.name!r} is a table of your own with bars, which nobody goes on with; rows are read again for every "
            "decision: no `every`, and stamps='end'"
        )
    found = catalog.find(what.name)
    space = found.namespace or catalog.shared(found.stem)
    if space and {about(space).exchange} != exchanges:
        return f"{what.name!r} is not a table of {', '.join(sorted(exchanges))}"
    if (offered := offers(found.bare)) is None:
        return f"{what.name!r} is not among the live data"
    if lacking := {found.column, *(what.columns or ())} - offered - {None}:
        return f"{what.name!r} has live no {', '.join(sorted(map(str, lacking)))}; it has: {', '.join(sorted(offered))}"
    return None
