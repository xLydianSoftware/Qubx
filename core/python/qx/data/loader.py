"""`load`: the streams a strategy declares, as a Market."""

import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import cached_property

import numpy as np
import pandas as pd

from qx.data import fees
from qx.data.catalog import HOLDS, LAKE, PRICES, Catalog, Found, Namespace, SourceTable, about
from qx.data.fees import Fees
from qx.data.instruments import Instruments, Listing, Own
from qx.data.naming import stem_of
from qx.data.query import Answer, Query, edges
from qx.data.reading import keys_of
from qx.data.rows import read_rows
from qx.data.source import Source
from qx.data.store import encoded
from qx.data.ticks import chunks
from qx.events import Events
from qx.market import Cashflows, Instrument, Market, Settlements, Stream, bars, stream
from qx.panel import Panel, Rows, Table
from qx.schedule import DAY, Every, Time, in_order, moment, schedule

logger = logging.getLogger(__name__)

NEVER = np.iinfo(np.int64).max
FOR_ALL = ("all",)
# every perpetual pays within this time
LONGEST_UNPAID = DAY

# bars, a stream or a table with bars, raw tables, or raw tables by exchange
Fills = str | tuple[str, ...] | Mapping[str, tuple[str, ...]] | None


class Columns(Mapping):
    """The columns of a stream, each read when it is first used."""

    def __init__(self, query: Query, instruments: tuple[str, ...], delay: int):
        self.query, self.instruments, self.delay = query, instruments, delay
        self._names = query.parts[0].tables[-1].values
        self._read: dict[str, Panel] = {}
        self._rows: Rows | None = None

    @cached_property
    def end(self) -> np.ndarray:
        edges = self.query.edges
        return (self.query.times() if edges is None else edges[1:]) + self.delay

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, column: object) -> bool:
        return column in self._names

    def __getitem__(self, column: str) -> Panel:
        if column not in self:
            self.query.parts[0].tables[-1].check([column])
        return self.read([column])[column]

    def read(self, columns: Iterable[str]) -> dict[str, Panel]:
        """Several columns at once, faster than one by one."""
        if new := [c for c in columns if c not in self._read]:
            _, values = self.query.panels(new)
            self._read |= {c: Panel(v, self.end, self.instruments) for c, v in values.items()}
        return self._read

    def rows(self, columns: tuple[str, ...]) -> Rows | None:
        """As the source has them, when it was asked for rows and not for bars."""
        if self.query.edges is None:
            self._rows = read_rows(self.query, list(columns), self.delay)
        return self._rows

    @property
    def used(self) -> tuple[str, ...]:
        """The columns that were read so far."""
        return tuple(self._read)

    def __str__(self) -> str:
        """Whose the rows are, and from when on one that is there is used."""
        tables = [part.tables[0] for part in self.query.parts]
        whose = "; ".join(dict.fromkeys(f"{t.name} {t.whose(self.query.where)}" for t in tables))
        end = self.end if self._rows is None else self._rows.time
        if not len(end):
            return f"{whose}; no rows"
        known, edges, at = end[-1], self.query.edges, lambda t: f"{pd.Timestamp(t):%Y-%m-%d %H:%M:%S}"
        if edges is not None:
            row = "row stamped" if tables[0].step == self.query.step else "bar from"
            return f"{whose}; the {row} {at(edges[-2])} is used from {at(known)} on"
        if seen := tables[0].about.seen:
            return f"{whose}; a row is used from its {seen} on, the last one from {at(known)}"
        return f"{whose}; the row stamped {at(known - self.delay)} is used from {at(known)} on"


def load(
    streams: Mapping[str, Stream | str],
    universe: str | Iterable[str | Instrument] | None,
    start: Time,
    stop: Time,
    fills: Fills = None,
    fees: Mapping[str, Fees] | None = None,
    sources: Mapping[str, Source] | None = None,
    catalog: Catalog | None = None,
) -> Market:
    """
    What `streams` say about the instruments of `universe` over `(start, stop]`. Local after the first time.

    `universe`: `EXCHANGE:SYMBOL` names, or an exchange for all it listed in that time and in the
    streams' history: a rank or a mean over what survived sees the future. None: whatever each table has, by the names
    it uses itself, to look at data. One that no venue lists is an `Instrument` in place of its name, which says its
    trading rules and fees; it pays no funding.
    `fills`: the bars that fill orders, such as "1min"; by default the finest `ohlc` stream. Prices of your own do when
    they are named: one of the `streams`, or a table such as "mine:prices" with open, high, low and close. Or raw
    tables, such as
    `("quotes", "trades")` or `("orderbook_updates_l2", "trades")`, to match them on events; by exchange if they differ:
    `{"A": ("orderbook_updates_l2", "trades"), "B": ("quotes",)}`. Events begin with the books as they were at `start`.
    Without either, the Market is for research and cannot be simulated.
    `fees`: by exchange; by default what it charges without volume discounts.
    `sources`: where streams called `name:table` come from; see `qx.data.source`.
    `catalog`: pass one with the `snapshots` of an earlier Market to read exactly the same data. It has the sources.
    """
    first, last = in_order(start, stop)
    if catalog and sources:
        raise ValueError("give the sources to the catalog: Catalog(sources=...)")
    streams = {name: stream(asked) for name, asked in streams.items()}
    history = max((pd.Timedelta(s.history).value for s in streams.values()), default=0)
    loader = _Loader(universe, first.value, last.value, history, catalog or Catalog(sources=sources))
    return loader.market(streams, fills, fees or {})


def load_data(
    streams: Mapping[str, Stream],
    universe: Iterable[str | Instrument],
    start: Time,
    stop: Time,
    sources: Mapping[str, Source] | None = None,
) -> Market:
    """The streams alone, to compute with: nothing fills orders, and nobody pays fees or funding."""
    first, last = in_order(start, stop)
    history = max((pd.Timedelta(s.history).value for s in streams.values()), default=0)
    loader = _Loader(universe, first.value, last.value, history, Catalog(sources=sources))
    data = {name: loader.table(s) for name, s in streams.items()}
    instruments = tuple(x.instrument(last.value, Fees(np.nan, np.nan)) for x in loader.listings)
    return Market(instruments, None, data, snapshots=loader.catalog.snapshots)


def again(
    streams: Mapping[str, Stream], names: tuple[str, ...], start: int, stop: int, sources: Mapping[str, Source]
) -> dict[str, Table]:
    """
    The tables of a Market as their sources have them now. That an instrument has no rows was told when it was loaded;
    a name that is not in the universe is told every time, as nobody trades it.
    """
    history = max((pd.Timedelta(s.history).value for s in streams.values()), default=0)
    loader = _Loader(names, start, stop, history, Catalog(sources=sources), quiet=True)
    return {name: loader.table(s) for name, s in streams.items()}


def listed(exchange: str, start: str, stop: str, quote: str | None = None, underlying: str | None = None) -> list[str]:
    """What traded there at any time of the range, e.g. those quoted in "USDT" on a "CRYPTO" underlying."""
    found = Instruments().listed(exchange, _ns(start), _ns(stop))
    return [x.name for x in found if quote in (None, x.quote) and underlying in (None, x.underlying)]


class _Loader:
    def __init__(
        self,
        universe: str | Iterable[str | Instrument] | None,
        start: int,
        stop: int,
        history: int,
        catalog: Catalog,
        quiet: bool = False,
    ):
        self.start, self.stop, self.catalog, self.quiet = start, stop, catalog, quiet
        self.known = Instruments()
        self.look = universe is None
        self.told: set[str] = set()
        universe = [universe] if isinstance(universe, str) else universe or ()
        self.listings = tuple(self._listings(universe, start - history))
        self.names = tuple(x.name for x in self.listings)

    def _listings(self, universe: Iterable[str | Instrument], since: int) -> Iterator[Listing]:
        for name in universe:
            if isinstance(name, Instrument):
                yield Own.of(name)
            elif ":" in name:
                yield self.known.find(name, self.stop)
            else:
                yield from self.known.listed(name, since, self.stop)

    def market(self, streams: Mapping[str, Stream], fills: Fills, own: Mapping[str, Fees]) -> Market:
        data = {name: self.table(s) for name, s in streams.items()}
        prices, flows = None, Cashflows()
        if isinstance(fills, tuple | Mapping):
            coins = [x.coins(self.stop) for x in self.listings]
            prices = chunks(list(self.raw(fills)), self.start, self.stop, coins)
        elif fills:
            prices = self.bars(fills, streams, data)
        elif self.listings:
            # one that is known late or made by one rule does not say when and at what one could trade
            usable = [data[name] for name, s in streams.items() if self.is_ohlc(s) and not (s.delay or s.how)]
            prices = min(usable, key=lambda px: np.median(px.end - px.start), default=None)
        if isinstance(prices, Table):
            assert isinstance(prices.columns, Columns)
            prices.columns.read(PRICES)
        if prices is not None:
            flows = self.funding(prices)
        # where nothing is traded, fees that nobody knows are no mistake
        priced = lambda x: prices is not None or x.exchange in own.keys() | fees.BASE.keys()
        fee = lambda x: fees.of(x.exchange, own) if priced(x) and not isinstance(x, Own) else Fees(np.nan, np.nan)
        instruments = tuple(x.instrument(self.stop, fee(x)) for x in self.listings)
        ends = self.endings(prices) if isinstance(prices, Table) else Settlements()
        return Market(instruments, prices, data, flows, self.catalog.snapshots, ends)

    def bars(self, fills: str, streams: Mapping[str, Stream], data: Mapping[str, Table]) -> Table:
        """The bars that `fills` names: a stream's, a table's, or the venue's of that length."""
        asked = streams.get(fills)
        if asked is None and ":" not in fills:
            try:
                pd.Timedelta(fills)
            except ValueError:
                raise ValueError(
                    f"fills={fills!r} is no length of bars such as '1min', no table such as 'mine:prices' and none of "
                    f"the streams: {', '.join(streams)}"
                ) from None
            return self.table(bars(fills))
        if asked and (asked.delay or asked.how):
            raise ValueError(f"fills={fills!r}: a stream with a `delay` or `how` does not say when one could trade")
        found = data[fills] if asked else self.table(Stream(fills))
        if lacking := [c for c in PRICES if c not in found.columns]:
            raise LookupError(f"fills={fills!r} needs open, high, low and close; it lacks {', '.join(lacking)}")
        if found.start is None:
            raise ValueError(
                f"fills={fills!r} has rows and no bars: name a stream of them with an `every`, or say in its source "
                "how long a row is, such as stamps='1h'"
            )
        return found

    def endings(self, px: Table) -> Settlements:
        """A contract that is delisted on the way pays its last price."""
        rows = []
        for i, x in enumerate(self.listings):
            if self.start < x.delisted <= self.stop:
                close = px.close.values[: np.searchsorted(px.end, x.delisted, side="right"), i]
                if len(known := np.flatnonzero(np.isfinite(close))):
                    rows.append((x.delisted, i, close[known[-1]]))
        return Settlements.of(rows)

    def is_ohlc(self, s: Stream) -> bool:
        """Bars of the venues that the universe is on."""
        found = self.catalog.find(s.name)
        if found.source != LAKE or found.column or stem_of(found.stem) != "candles":
            return False
        return found.namespace is None or {x.exchange for x in self.listings} == {about(found.namespace).exchange}

    def raw(self, fills: tuple[str, ...] | Mapping[str, tuple[str, ...]]) -> Iterator[Answer]:
        exchanges = dict.fromkeys(x.exchange for x in self.listings)
        by_exchange = fills if isinstance(fills, Mapping) else dict.fromkeys(exchanges, fills)
        if by_exchange.keys() != exchanges.keys():
            raise ValueError(f"fills are for {', '.join(by_exchange)}, the universe is on {', '.join(exchanges)}")
        for exchange, names in by_exchange.items():
            among = [i for i, x in enumerate(self.listings) if x.exchange == exchange]
            for name in names:
                yield from self.answers(Stream(name), among=among)[0]

    def table(self, s: Stream) -> Table:
        column = self.catalog.find(s.name).column
        if column and s.columns:
            raise ValueError(f"{s.name!r} names one column and `columns` others: leave one out")
        asked = (column,) if column else s.columns or ()
        start = self.start - pd.Timedelta(s.history).value
        bars = edges(schedule(s.every), start, self.stop) if s.every else None
        parts, delay = self.answers(s, bars)
        if bars is None and (step := parts[0].tables[0].step):
            bars = edges(Every(f"{step}ns"), start, self.stop)
        names = parts[0].names or self.names
        query = Query(parts, len(names), start, self.stop, bars, s.how, s.where or {})
        columns = Columns(query, names, pd.Timedelta(s.delay or delay).value)
        for part in parts:
            part.tables[-1].check(asked)
        if bars is not None:
            columns.read(asked)
        return Table(s.name, columns, None if bars is None else bars[:-1], column or asked)

    def answers(
        self, s: Stream, bars: np.ndarray | None = None, among: Iterable[int] | None = None
    ) -> tuple[tuple[Answer, ...], str]:
        """Who answers for which instruments: the table that is named, else the one of that name that each one's
        exchange has, unless there is one for all venues."""
        step = None if bars is None else int(np.gcd.reduce(bars))
        found = self.catalog.find(s.name)
        among = range(len(self.listings)) if among is None else among
        if found.source != LAKE:
            return (self.answer(s, found, step, among, Namespace(None, "symbol")),), "0s"
        if shared := found.namespace or self.catalog.shared(found.stem):
            found = Found(LAKE, shared, found.stem, found.column)
            return (self.answer(s, found, step, among, about(shared)),), about(shared).delay
        if self.look:
            raise LookupError(f"{s.name!r} is a table of many venues: write the namespace of one before it")
        by_exchange = defaultdict(list)
        for i in among:
            by_exchange[self.listings[i].exchange].append(i)
        spaces = {e: self.catalog.namespace(e) for e in by_exchange}
        full = lambda e: Found(LAKE, spaces[e], found.stem, found.column)
        return tuple(self.answer(s, full(e), step, at, about(spaces[e])) for e, at in by_exchange.items()), "0s"

    def answer(self, s: Stream, found: Found, step: int | None, among: Iterable[int], space: Namespace) -> Answer:
        tables = tuple(t.keyed(s.by, s.where or {}, space.keyed_by) for t in self.catalog.tables(found, step))
        table = tables[-1]
        since = self.start - pd.Timedelta(s.history).value - table.step
        if not table.values:
            raise LookupError(f"{table.name} has no column with numbers; it has: {', '.join(table.about.columns)}")
        if table.about.stamps == "unsaid" and s.delay is None:
            raise LookupError(
                f"{table.name} is dated by {table.about.time!r}, and when such a row is known is not said: "
                "give the stream a `delay`"
            )
        if s.where and table.key in s.where:
            return Answer(tables, np.zeros(1, int), encoded([s.where[table.key]]), np.full(1, NEVER), FOR_ALL)
        if table.key is None or self.look:
            names = keys_of(table, since, self.stop)
            if not names:
                raise LookupError(f"{table.name} has no rows in {pd.Timestamp(since)} .. {pd.Timestamp(self.stop)}")
            until = np.full(len(names), NEVER)
            return Answer(tables, np.arange(len(names)), encoded(names), until, tuple(names) if table.key else FOR_ALL)
        keys = [(i, key) for i in among if (key := self.key(self.listings[i], table, space)) is not None]
        if found.source != LAKE:
            self.compare_names(table, {i: key for i, (key, _) in keys}, since)
        at = np.array([i for i, _ in keys], int)
        until = np.array([until for _, (_, until) in keys], np.int64)
        return Answer(tables, at, encoded([name for _, (name, _) in keys]), until)

    def key(self, listing: Listing, table: SourceTable, space: Namespace) -> tuple[str, int] | None:
        """What a table calls an instrument, and until when it has it."""
        if table.holds == "symbol" and space.exchange:
            same = space.exchange == listing.exchange
            there = listing if same else self.known.twin(listing, space.exchange, self.stop)
            return (there.symbol, there.delisted) if there else None
        name = _what(listing, table.holds)
        return (name, NEVER) if name else None

    def compare_names(self, table: SourceTable, asked: dict[int, str], since: int) -> None:
        """A symbol alone does not say where it trades, and names that match nothing would read as missing data."""
        exchanges = {x.exchange for x in self.listings}
        if table.holds == "symbol" and len(exchanges) > 1:
            raise LookupError(
                f"{table.name} has symbols, and the universe is on {', '.join(sorted(exchanges))}: give the table a "
                f"column `instrument` such as {self.names[0]!r}, or say by={{{table.key!r}: 'asset'}}"
            )
        have = set(keys_of(table, since, self.stop))
        lacking = [x for i, x in enumerate(self.listings) if asked.get(i) not in have]
        unused = sorted(have.difference(asked.values()))
        if not lacking or (self.quiet and not unused):
            return
        # what the unused names would be right for
        fits = {h: len({_what(x, h) for x in lacking}.intersection(unused)) for h in HOLDS if h != table.holds}
        best = max(fits, key=lambda h: fits[h])
        hint = f"; perhaps by={{{table.key!r}: {best!r}}}" if fits[best] else ""
        n = len(self.listings)
        what = (
            f"{table.name}, by {table.key} as the {table.holds}: no rows for {len(lacking)} of {n} "
            f"instruments ({_some(x.name for x in lacking)}), and {len(unused)} of its {len(have)} names are not in "
            f"the universe ({_some(unused)}){hint}"
        )
        if have and len(lacking) == n:
            raise LookupError(what)
        if what not in self.told:
            self.told.add(what)
            logger.warning(what)

    def funding(self, prices: Table | Sequence[Events]) -> Cashflows:
        """What perpetuals paid; nothing for spot."""
        perps = [i for i, x in enumerate(self.listings) if x.kind == "SWAP"]
        if not perps:
            return Cashflows()
        parts, _ = self.answers(Stream("funding_payment"), among=perps)
        flows = Cashflows(*Query(parts, len(self.names), self.start, self.stop).events("funding_rate"))
        silent = sorted(set(perps) - set(flows.instrument.tolist()))
        if lacking := [self.names[i] for i in silent if self.traded(prices, i) >= LONGEST_UNPAID]:
            logger.warning(
                f"no funding is known for {len(lacking)} of {len(perps)} perpetuals that trade ({_some(lacking)}): "
                "the run goes on as if they paid and got none"
            )
        return flows

    def traded(self, prices: Table | Sequence[Events], i: int) -> int:
        """For how long, in ns: from the first price to the last one, or on events, while it was listed."""
        if not isinstance(prices, Table):
            return min(self.stop, self.listings[i].delisted) - max(self.start, self.listings[i].listed)
        first = np.searchsorted(prices.end, self.start, side="right")
        known = first + np.flatnonzero(np.isfinite(prices.close.values[first:, i]))
        return int(prices.end[known[-1]] - prices.starts[known[0]]) if len(known) else 0


def _what(listing: Listing, holds: str) -> str | None:
    return listing.name if holds == "instrument" else getattr(listing, holds)


def _some(names: Iterable[str]) -> str:
    names = list(names)
    return ", ".join(names[:3]) + (", ..." if len(names) > 3 else "") if names else "none"


def _ns(time: Time) -> int:
    return moment(time).value
