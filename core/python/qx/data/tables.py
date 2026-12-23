"""What data there is: `print(qx.tables())`."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from textwrap import wrap

import pandas as pd

from qx.data.catalog import LAKE, Catalog, Namespace, SourceTable, about
from qx.data.naming import stem_of
from qx.data.source import About as SourceAbout
from qx.data.source import Source

WIDTH = 120


@dataclass(frozen=True)
class Column:
    """`rule`: how it adds up over a longer bar; "" where a stream has to say `how`."""

    kind: str
    rule: str = ""


@dataclass(frozen=True)
class About:
    """
    `columns`: by name. `whose`: which column says whose a row is. `stamps`: what the time of a row means.
    `first`, `last`: the times of the first and the last row.
    """

    name: str
    columns: dict[str, Column]
    whose: str
    stamps: str
    first: pd.Timestamp | None
    last: pd.Timestamp | None
    rows: int

    def __repr__(self) -> str:
        width = max(map(len, self.columns), default=0)
        columns = (f"  {name:{width}}  {c.kind:14}{c.rule}".rstrip() for name, c in self.columns.items())
        span = f"{self.first} to {self.last}, {self.rows:,} rows" if self.rows else "no rows"
        return "\n".join([self.name, f"  {span}", f"  rows are {self.whose}", f"  {self.stamps}", "", *columns])


class Tables:
    def __init__(self, catalog: Catalog, sources: tuple[str, ...]):
        self._catalog, self._sources = catalog, sources
        self.names = tuple(
            name if source == LAKE else f"{source}:{name}"
            for source in sources
            for name in sorted(catalog.names(source))
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __getitem__(self, name: str) -> About:
        if name not in self:
            found = self._catalog.find(name)
            alike = [n for n in self if stem_of(n) == stem_of(name)]
            raise LookupError(f"{name!r} is not one table; there is: {', '.join(alike or [found.full])}")
        source, _, own = name.rpartition(":")
        return _about(self._catalog.table(source or LAKE, own))

    def __repr__(self) -> str:
        """By namespace or source; tables that differ in the length of their bars are together."""
        spaces: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for name in self:
            cut = name.find(":" if ":" in name else ".") + 1
            stem = stem_of(name[cut:])
            spaces[name[:cut]][stem].append(name[cut + len(stem) :].removeprefix("_"))
        lines = []
        for space, stems in spaces.items():
            of = [_named(stem, lengths) for stem, lengths in stems.items()]
            lines += [space, *wrap(", ".join(of), WIDTH, initial_indent="  ", subsequent_indent="  ")]
        return "\n".join(lines) or "no tables"


def tables(sources: Mapping[str, Source] | None = None) -> Tables:
    """
    The tables of the lake, or of `sources`, by the names that a `Stream` takes. Printed, they are a list; one of them
    says what it holds:

        print(qx.tables())
        print(qx.tables()["binance_perp.funding_1h"])
        print(qx.tables({"mine": qx.Parquet("folder", stamps="1D")})["mine:scores"])
    """
    return Tables(Catalog(sources=sources), tuple(sources) if sources else (LAKE,))


def _named(stem: str, lengths: list[str]) -> str:
    bars = sorted(filter(None, lengths), key=lambda n: pd.Timedelta(n.replace("m", "min").replace("d", "D")))
    return ", ".join([stem] * ("" in lengths) + [f"{stem}_[{' '.join(bars)}]"] * bool(bars))


def _about(table: SourceTable) -> About:
    parts = table.parts
    columns = {name: Column(kind, table.rules.get(name, "")) for name, kind in table.about.columns.items()}
    space = Namespace(None, "symbol") if ":" in table.name else about(table.name.partition(".")[0])
    try:
        whose = table.keyed(None, {}, space.keyed_by).whose({})
    except LookupError as choose:
        whose = str(choose)
    return About(
        table.name,
        columns,
        whose,
        _stamps(table.about, space.delay),
        _time(min(p.first for p in parts)) if parts else None,
        _time(max(p.last for p in parts)) if parts else None,
        sum(p.rows for p in parts),
    )


def _time(ns: int) -> pd.Timestamp:
    time = pd.Timestamp(ns)
    assert isinstance(time, pd.Timestamp)
    return time


def _stamps(of: SourceAbout, delay: str) -> str:
    late = f" and {delay}" if pd.Timedelta(delay) else ""
    if of.stamps == "unsaid":
        return f"{of.time!r} dates a row; when it is known is not said, so a stream needs a `delay`"
    if of.stamps == "end":
        return f"a row is known at its {of.seen or of.time!r}{late}"
    return f"{of.time!r} is the start of the {of.stamps} that a row covers; it is known when they are over{late}"
