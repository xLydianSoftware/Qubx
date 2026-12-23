"""The rows of a table for some symbols, columns and times: from local disk, and from the source what is not there."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate, groupby

import numpy as np

from qx.data import store
from qx.data.catalog import SourceTable
from qx.data.reading import POOL, by_symbol, read
from qx.data.source import Part
from qx.data.store import Block
from qx.schedule import DAY

# read from the source at once, by the size of the parts; their rows are in memory until they are written
PERIODS, ROWS = 6, 70_000_000
# a table with fewer rows a month is kept by the year
SMALL = 100_000


@dataclass(frozen=True)
class Rows:
    """One table's rows with a time in `first .. last` (ns)."""

    table: SourceTable
    symbols: np.ndarray
    first: int
    last: int
    where: dict[str, str]

    @property
    def whole(self) -> bool:
        """Whether all symbols are read at once: not when `where` wants a single one."""
        return self.table.about.whole and self.table.key not in self.where

    def periods(self) -> list[tuple[str, list[Part]]]:
        """
        The parts to read, by the month they start in, or by the year for a small table; one that is not settled is a
        period of its own. No two periods overlap.
        """
        if not len(self.symbols):
            return []
        low, high = min(self.symbols).decode(), max(self.symbols).decode()
        parts = [p for p in self.table.parts if self.whole or not p.keys or (p.keys[0] <= high and p.keys[1] >= low)]
        parts.sort(key=lambda p: (p.first, p.id))
        settled = [p.rows for p in parts if p.settled]
        length = "M8[Y]" if self.table.about.whole and sum(settled) < SMALL * len(settled) else "M8[M]"
        began = lambda p, unit: str(np.datetime64(p.first, "ns").astype(unit))
        period = lambda p: began(p, length) if p.settled else store.GROWING + began(p, "M8[D]")
        ends = [None, *accumulate((p.last for p in parts), max)]
        name, names = "", []
        for part, end in zip(parts, ends, strict=False):
            # days are filled in parallel, each from one period
            name = period(part) if end is None or part.first // DAY > end // DAY else name
            names.append(name)
        groups = [(n, [p for _, p in g]) for n, g in groupby(zip(names, parts, strict=True), lambda x: x[0])]
        return [(n, g) for n, g in groups if g[0].first <= self.last and max(p.last for p in g) >= self.first]

    def blocks(self, columns: list[str]) -> list[list[Block]]:
        """Per period, in time order, blocks that together hold every symbol and column."""
        homes = [
            (store.folder(self.table, name, self.where, [p.id for p in parts]), parts) for name, parts in self.periods()
        ]
        found = [store.read(home) for home, _ in homes]
        missing = [k for k, have in enumerate(found) if self._missing(have, columns)]
        if missing:
            largest = max(sum(f.rows for f in homes[k][1]) for k in missing)
            with ThreadPoolExecutor(max(1, min(PERIODS, ROWS // largest))) as pool:
                fresh = pool.map(lambda k: self._fetch(*homes[k], self._missing(found[k], columns)), missing)
                for k, blocks in zip(missing, fresh, strict=True):
                    found[k] = blocks
            if any(not part.settled for k in missing for part in homes[k][1]):
                store.drop_outgrown(self.table.name)
            store.evict()
        return found

    def _missing(self, have: list[Block], columns: list[str]) -> list[tuple[list[str], list[str]]]:
        """Symbols and columns that are not on disk yet, as rectangles."""
        gaps: dict[tuple[str, ...], list[str]] = {}
        for c in columns:
            lacking = self.symbols
            for block in (b for b in have if c in b.columns):
                lacking = lacking[:0] if block.whole else lacking[block.find(lacking) < 0]
            if len(lacking):
                gaps.setdefault(tuple(s.decode() for s in lacking.tolist()), []).append(c)
        return [(list(symbols), names) for symbols, names in gaps.items()]

    def _fetch(self, home, parts: list[Part], gaps: list[tuple[list[str], list[str]]]) -> list[Block]:
        for symbols, columns in gaps:
            keys = None if self.whole else symbols
            fetch = lambda p: read(self.table, p, columns, keys, self.where)  # noqa: B023
            store.write(home, *by_symbol(list(POOL.map(fetch, parts)), columns, symbols), whole=keys is None)
        return store.read(home)
