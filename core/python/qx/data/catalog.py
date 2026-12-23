"""Finds tables by name, `[source:]table[.column]`, and knows what each holds. The lake's are `namespace.table`."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from difflib import get_close_matches
from functools import cached_property
from typing import NoReturn, Self

import pandas as pd

from qx.data.lakes import Lake
from qx.data.naming import interval_of, stem_of
from qx.data.source import About, Part, Source

LAKE = "lake"
ALIASES = {"ohlc": "candles"}
OHLC = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
PRICES = ("open", "high", "low", "close")
# of these, a value over an interval is the same rule over the values of its parts
COMPOSABLE = {"sum", "min", "max", "first", "last"}
# a column with such a name holds what it says about an instrument
HOLDS = ("instrument", "symbol", "base", "asset", "coin")
NUMBERS = ("double", "float", "int", "uint", "long", "decimal", "bool", "timestamp", "date", "half")
TEXT = ("string", "large_string", "dictionary<values=string", "utf8")


@dataclass(frozen=True)
class Namespace:
    """A venue's tables hold its own symbols; the others are keyed by `base` ("BTC") or by `coin` ("bitcoin")."""

    exchange: str | None
    keyed_by: str
    # how long after its time a row can be read
    delay: str = "0s"


SPECIAL = {
    "binance_perp": Namespace("BINANCE.UM", "symbol"),
    "lighter_perp": Namespace("LIGHTER", "symbol"),
    "coingecko": Namespace(None, "coin", "3h"),
    "global_crypto": Namespace(None, "base", "3h"),
}


def about(namespace: str) -> Namespace:
    """Namespaces are named `<venue>_<market>`, and Qubx's exchanges `VENUE` for spot and `VENUE.F` for perpetuals."""
    if namespace in SPECIAL:
        return SPECIAL[namespace]
    venue, _, market = namespace.rpartition("_")
    if market in ("perp", "spot"):
        return Namespace(venue.upper() + (".F" if market == "perp" else ""), "symbol")
    return Namespace(None, "base")


@dataclass(frozen=True)
class SourceTable:
    """A table of a source. Column `key` says whose a row is, by what it `holds`; without one a row is for all."""

    name: str
    own: str  # what its source calls it
    source: Source
    about: About
    key: str | None = None
    holds: str = ""

    @property
    def parts(self) -> tuple[Part, ...]:
        return self.about.parts

    def within(self, first: int, last: int) -> list[Part]:
        return [p for p in self.about.parts if p.first <= last and p.last >= first]

    @cached_property
    def rules(self) -> dict[str, str]:
        return self.about.rules | (OHLC if self.about.columns.keys() >= set(PRICES) else {})

    @cached_property
    def values(self) -> list[str]:
        """The columns that are numbers. Booleans count as 0 and 1, times as ns."""
        own = (self.about.time, self.key)
        return [c for c, kind in self.about.columns.items() if kind.startswith(NUMBERS) and c not in own]

    @cached_property
    def step(self) -> int:
        """The length of the interval that a row covers; 0: a row is known at its time."""
        return 0 if self.about.stamps in ("end", "unsaid") else pd.Timedelta(self.about.stamps).value

    def check(self, columns: Iterable[str]) -> None:
        for c in columns:
            if c in self.values:
                continue
            if (kind := self.about.columns.get(c)) is None:
                near = get_close_matches(c, self.values, 3, 0.4)
                hint = f"near: {', '.join(near)}" if near else f"it has: {', '.join(self.values)}"
                raise LookupError(f"{self.name} has no column {c!r}; {hint}")
            use = f"; choose rows by it with where={{{c!r}: ...}}" if kind.startswith(TEXT) else ""
            raise LookupError(f"{self.name}: column {c!r} is {kind}, not a number{use}")

    def whose(self, where: Mapping[str, str]) -> str:
        """In words."""
        if self.key is None or self.key in where:
            return "one value for all"
        return f"by {self.key}, which holds the {self.holds}"

    def keyed(self, by: Mapping[str, str] | None, where: Mapping[str, str], keyed_by: str = "symbol") -> Self:
        """The same table, knowing whose its rows are. Raises where that would be a guess."""
        columns, name = self.about.columns, self.name
        for c in (*where, *(by or ())):
            if c not in columns:
                raise LookupError(f"{name} has no column {c!r}; it has: {', '.join(columns)}")
        if by == {}:
            return replace(self, key=None)
        if by:
            [(key, holds)] = by.items()
            if holds not in HOLDS:
                raise ValueError(f"{name}: by={by}: {key!r} can hold an instrument's {', '.join(HOLDS)}, not {holds!r}")
            return replace(self, key=key, holds=holds)
        found = [self.about.key] if self.about.key else [c for c in HOLDS if c in columns]
        if fixed := next((c for c in found if c in where), None):
            return replace(self, key=fixed, holds=fixed)
        if len(found) > 1:
            choose = " or ".join(f"by={{{c!r}: {c!r}}}" for c in found)
            raise LookupError(f"{name} says in {' and in '.join(found)} whose its rows are: choose with {choose}")
        if found:
            return replace(self, key=found[0], holds=keyed_by if found[0] == "symbol" else found[0])
        if text := [c for c, kind in columns.items() if kind.startswith(TEXT) and c not in where]:
            raise LookupError(
                f"{name} does not say whose its rows are. If it is {text[0]!r}: by={{{text[0]!r}: 'asset'}}, or what "
                f"else it holds of {', '.join(HOLDS)}. For one value for all: by={{}}, or where={{{text[0]!r}: ...}}"
            )
        return self


@dataclass(frozen=True)
class Found:
    """What a name means. `stem`: the table without its source; `namespace` is None for a venue's table of any venue."""

    source: str
    namespace: str | None
    stem: str
    column: str | None

    @property
    def full(self) -> str:
        return f"{self.namespace}.{self.stem}" if self.namespace else self.stem

    @property
    def bare(self) -> str:
        """Without its venue and the length of its bars, as live data are asked for it."""
        stem = stem_of(self.stem)
        return next((alias for alias, own in ALIASES.items() if own == stem), stem)


class Catalog:
    """
    `sources`: by the name that goes before the colon, next to the lake.
    `snapshots`: tables to read at an earlier version, as recorded in `Market.snapshots`.
    `max_age`: how long a table of the lake is read as it is on disk before the lake is asked for a newer one.
    """

    def __init__(
        self,
        max_age: str = "12h",
        snapshots: Mapping[str, int | str] | None = None,
        sources: Mapping[str, Source] | None = None,
    ):
        self.sources: dict[str, Source] = {LAKE: Lake(max_age), **(sources or {})}
        self._pinned = snapshots or {}
        self._tables: dict[str, SourceTable] = {}
        self._names: dict[str, frozenset[str]] = {}

    @property
    def snapshots(self) -> dict[str, int | str]:
        """The tables read so far."""
        return {t.name: t.about.version for t in self._tables.values()}

    def names(self, source: str = LAKE) -> frozenset[str]:
        if source not in self._names:
            self._names[source] = frozenset(self.sources[source].tables())
        return self._names[source]

    def table(self, source: str, own: str) -> SourceTable:
        name = own if source == LAKE else f"{source}:{own}"
        if name not in self._tables:
            of = self.sources[source]
            self._tables[name] = SourceTable(name, own, of, of.describe(own, self._pinned.get(name)))
        return self._tables[name]

    def find(self, name: str) -> Found:
        """The longest part of a name that is a table; what is left is a column."""
        source, _, rest = name.rpartition(":")
        source = source or LAKE
        if source not in self.sources:
            _unknown(f"there is no source {source!r}", source, self.sources, "give it as sources={...}; there is")
        stems = self.names(source) | ({stem_of(t) for t in self.names(source)} if source == LAKE else set())
        for table, column in ((rest, None), rest.rpartition(".")[::2]):
            table = _unaliased(table) if source == LAKE else table
            if table in stems:
                return Found(source, *_split(table, source), column)
        if source != LAKE:
            _unknown(f"{source!r} has no table {rest!r}", rest, stems, "it has")
        first, _, more = rest.partition(".")
        spaces = {t.partition(".")[0] for t in stems}
        if first in spaces:
            table = more.partition(".")[0]
            _unknown(f"{first} has no table {table!r}", table, _within(stems, first), "it has")
        found = Found(LAKE, None, _unaliased(first), more or None)
        if "." in more or (more and not any(t.partition(".")[2] == found.stem for t in stems)):
            _unknown(
                f"the lake has no namespace or table {first!r}",
                first,
                spaces | {t.partition(".")[2] for t in stems},
                "it has",
            )
        return found

    def tables(self, found: Found, step: int | None) -> tuple[SourceTable, ...]:
        """The tables that can answer in bars that begin and end at multiples of `step`, coarsest first."""
        names, stem = self.names(found.source), found.full
        if found.source != LAKE or interval_of(stem):
            return (self.table(found.source, stem),)
        own = {t: i for t in names if (i := interval_of(t)) and stem_of(t) == stem}
        steps = {t: pd.Timedelta(i).value for t, i in own.items()}
        if stem in names and (step is None or not steps):
            return (self.table(found.source, stem),)
        if not steps:
            _unknown(
                f"{found.namespace} has no table {found.stem!r}",
                found.stem,
                _within(names, found.namespace or ""),
                "it has",
            )
        have = ", ".join(own[t] for t in sorted(steps, key=lambda t: steps[t]))
        if step is None:
            raise LookupError(f"{stem} needs an interval: set `every`; it has: {have}")
        fitting = sorted((t for t, each in steps.items() if step % each == 0), key=lambda t: steps[t], reverse=True)
        if not fitting:
            raise LookupError(f"{stem}: bars of {pd.Timedelta(step)} do not divide into: {have}")
        return tuple(self.table(found.source, t) for t in fitting)

    def namespace(self, exchange: str) -> str:
        names = {t.partition(".")[0] for t in self.names()}
        found = next((n for n in names if about(n).exchange == exchange), None)
        if found is None:
            raise LookupError(f"the lake has nothing for {exchange!r}; it has: {', '.join(sorted(names))}")
        return found

    def shared(self, stem: str) -> str | None:
        """The namespace that holds this table for all venues, such as market caps; None when venues have their own."""
        found = {n for n, _, t in (t.partition(".") for t in self.names()) if stem_of(t) == stem}
        if any(about(n).exchange for n in found):
            return None
        if len(found) > 1:
            raise LookupError(f"{stem!r} is in {', '.join(sorted(found))}: write one of them before it")
        return next(iter(found), None)


def _split(table: str, source: str) -> tuple[str | None, str]:
    space, _, stem = table.partition(".")
    return (space, stem) if source == LAKE else (None, table)


def _within(tables: Iterable[str], namespace: str) -> set[str]:
    return {stem_of(t.partition(".")[2]) for t in tables if t.startswith(f"{namespace}.")}


def _unaliased(table: str) -> str:
    space, dot, stem = table.rpartition(".")
    return space + dot + ALIASES.get(stem, stem)


def _unknown(what: str, name: str, have: Iterable[str], it_has: str) -> NoReturn:
    near = get_close_matches(name, list(have), 5, 0.4)
    raise LookupError(f"{what}; near: {', '.join(near)}" if near else f"{what}; {it_has}: {', '.join(sorted(have))}")
