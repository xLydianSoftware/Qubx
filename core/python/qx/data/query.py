"""Reads a stream's columns from local blocks into panels, periods and columns in parallel."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from qx.data.blocks import Block, Rows
from qx.data.catalog import COMPOSABLE, SourceTable
from qx.data.grid import CODES, gather, locate, place
from qx.data.store import blank
from qx.schedule import DAY, Schedule, moment

POOL = ThreadPoolExecutor(16, "qx-load")  # reads the local disk and copies


@dataclass(frozen=True)
class Answer:
    """The instruments that one namespace answers for: its tables call instrument `at[n]` `keys[n]`. `tables`: those
    that can answer, coarsest first. `until`: when each was delisted; what a venue repeats after that is no price."""

    tables: tuple[SourceTable, ...]
    at: np.ndarray
    keys: np.ndarray
    until: np.ndarray
    # columns of its own, when they are not the universe's
    names: tuple[str, ...] = ()

    def table_for(self, column: str, step: int) -> SourceTable:
        """The coarsest one whose rows add up to bars of `step`."""
        for table in self.tables:
            table.check([column])
            if table.step == step or table.rules.get(column) in COMPOSABLE:
                return table
        return self.tables[-1]


@dataclass(frozen=True)
class Piece:
    """Runs of rows in one block: `runs[n]` belongs to instrument `at[n]`."""

    block: Block
    runs: np.ndarray
    at: np.ndarray


@dataclass(frozen=True)
class Found:
    """What one table gives: for each period, in time order, the pieces that hold each column."""

    table: SourceTable
    periods: list[dict[str, list[Piece]]]
    columns: list[str]


def edges(every: Schedule, start: int, stop: int) -> np.ndarray:
    """Where the bars that end in `(start, stop]` begin and end: the first one is whole, so it can begin before."""
    first = moment(start)
    for days in (1, 40, 400):
        if len(before := every.times(moment(start - days * DAY), first)):
            return np.append(before[-1], every.times(first, moment(stop)))
    raise ValueError(f"{every} has no time in the 400 days before {first}, where its first bar would begin")


@dataclass
class Query:
    """`width` instruments over the bars between `edges`, or, without them, a row for each time in `(start, stop]`
    that has one."""

    parts: tuple[Answer, ...]
    width: int
    start: int
    stop: int
    edges: np.ndarray | None = None
    how: str | None = None
    where: dict[str, str] = field(default_factory=dict)
    _times: np.ndarray | None = field(default=None, init=False)

    @cached_property
    def step(self) -> int:
        """The length of the bars, 0 when they are not all as long."""
        steps = np.diff(self.edges) if self.edges is not None else np.empty(0)
        return int(steps[0]) if len(steps) and (steps == steps[0]).all() else 0

    @cached_property
    def by_day(self) -> bool:
        """Whether no bar goes on over a midnight, where periods are cut."""
        if self.edges is None:
            return True
        first, last = self.edges[0], self.edges[-1]
        return (self.edges % DAY == 0).sum() == last // DAY - (first - 1) // DAY

    def panels(self, columns: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """When each row ends, and the columns over rows and instruments."""
        sources = self._sources(columns)
        edges = self.edges
        if edges is None:
            edges = np.append(self.start, self.times(columns[0]))
        end = edges[1:]
        out = dict(zip(columns, POOL.map(lambda _: blank((len(end), self.width)), columns), strict=True))
        steps = {
            id(p): (p, s.table.step) for s in sources for period in s.periods for ps in period.values() for p in ps
        }
        rows = dict(zip(steps, POOL.map(lambda x: _locate(*x, edges), steps.values()), strict=True))
        tasks = []
        for source in sources:
            # periods of whole bars are cut at midnight; any other bar can go on into the next one
            whole = self.by_day and not source.table.about.seen
            apart = whole and (source.table.step or self.edges is None)
            for c in source.columns:
                rule = CODES[self._rule(source.table, c)]
                pieces = [period[c] for period in source.periods]
                tasks += [(c, rule, rows, group) for group in (pieces if apart else [sum(pieces, [])])]
        list(POOL.map(lambda task: self._place(*task, out[task[0]]), tasks))
        for part in self.parts:
            for i, row in zip(part.at, np.searchsorted(edges[:-1], part.until), strict=True):
                for values in out.values():
                    values[row:, i] = np.nan
        return end, out

    def ends(self, columns: list[str]) -> np.ndarray:
        """Up to when the tables that give these columns have rows, for each instrument."""
        out = np.full(self.width, np.iinfo(np.int64).min)
        for part in self.parts:
            tables = [self._table(part, c) for c in columns]
            out[part.at] = min(max((p.last for p in t.parts), default=0) + t.step for t in tables)
        return out

    def times(self, column: str | None = None) -> np.ndarray:
        """When there is any row, asked with a column that is read anyway."""
        if self._times is None:
            column = column or self.parts[0].tables[-1].values[0]
            found = self._events(self._sources([column]), column)
            self._times = np.unique(np.concatenate([time for time, _, _ in found]))
        return self._times

    def events(self, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every row there is, in time order: when it ends, its instrument, its value."""
        found = self._events(self._sources([column]), column)
        time, instrument, value = (np.concatenate(x) for x in zip(*found, strict=True))
        if (time[1:] >= time[:-1]).all():
            return time, instrument, value
        order = np.argsort(time, kind="stable")
        return time[order], instrument[order], value[order]

    def _events(self, sources: list[Found], column: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        def rows(piece: Piece, step: int):
            b, low, high = piece.block, self.start + 1 - step, self.stop - step
            width = (high - low) // 65536 + 1
            time, instrument, value = gather(
                b.time, b.columns[column], b.offsets, piece.runs, piece.at, low, high, width
            )
            return time + step, instrument, value

        pieces = [(p, s.table.step) for s in sources for period in s.periods for p in period[column]]
        nothing = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
        return [nothing, *POOL.map(lambda p: rows(*p), pieces)]

    def _sources(self, columns: list[str]) -> list[Found]:
        out = []
        for part in self.parts:
            by_table = defaultdict(list)
            for c in columns:
                by_table[self._table(part, c).name].append(c)
            first, last = (self.start, self.stop) if self.edges is None else (self.edges[0], self.edges[-1])
            for table in (t for t in part.tables if t.name in by_table):
                rows = Rows(table, part.keys, first - table.step, last - table.step, self.where)
                names = by_table[table.name]
                periods = [_pieces(part, blocks, names) for blocks in rows.blocks(names)]
                out.append(Found(table, periods, names))
        return out

    def _table(self, part: Answer, column: str) -> SourceTable:
        return part.tables[-1] if self.how else part.table_for(column, self.step)

    def _rule(self, table: SourceTable, column: str) -> str:
        if self.how:
            return self.how
        if table.step == self.step:
            return "only"
        rule = table.rules.get(column)
        if rule is None:
            raise LookupError(f"{table.name} does not say how {column!r} adds up over a bar: set the stream's `how`")
        return rule

    def _place(self, column: str, rule: int, rows: dict[int, np.ndarray], pieces: list[Piece], out: np.ndarray) -> None:
        bar, count = np.full(self.width, -1), np.zeros(self.width, np.int64)
        for p in pieces:
            b = p.block
            if not place(rows[id(p)], b.columns[column], b.offsets, p.runs, p.at, rule, out, bar, count):
                raise ValueError(
                    f"{column!r} has several rows for one symbol and time: choose with the stream's `where`"
                )


def _locate(piece: Piece, step: int, edges: np.ndarray) -> np.ndarray:
    return locate(piece.block.time, piece.block.offsets, piece.runs, step, edges)


def _pieces(part: Answer, blocks: list[Block], columns: list[str]) -> dict[str, list[Piece]]:
    """For each column, each instrument's rows in a period, from one of the blocks that hold them."""
    known: dict[tuple[bool, ...], list[Piece]] = {}
    out = {}
    for c in columns:
        usable = tuple(c in b.columns for b in blocks)
        if usable not in known:
            known[usable], left = [], np.arange(len(part.keys))
            for block in (b for b, use in zip(blocks, usable, strict=True) if use):
                runs = block.find(part.keys[left])
                known[usable].append(Piece(block, runs[runs >= 0], part.at[left[runs >= 0]]))
                left = left[runs < 0]
        out[c] = known[usable]
    return out
