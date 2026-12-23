"""Reads parts of any source's tables, and brings them to one form."""

import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import reduce

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from qx.data import store
from qx.data.catalog import SourceTable
from qx.data.source import Part, Wanted, nanoseconds

# the network is full at 48 requests in flight
POOL = ThreadPoolExecutor(48, "qx-read")
KEY = "symbol"
ALWAYS = (np.iinfo(np.int64).min, np.iinfo(np.int64).max)


def select(
    table: SourceTable,
    part: Part,
    columns: list[str],
    keys: list[str] | None = None,
    where: Mapping[str, str] | None = None,
    between: tuple[int, int] = ALWAYS,
) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    """The rows with one of the keys (None: all) and a time in `between`; when each happened, and was received."""
    about, where = table.about, where or {}
    wanted = Wanted(about.time, *between, table.key, keys if table.key else None)
    own = [c for c in (about.time, about.seen, table.key) if c]
    data = table.source.read(table.own, part.id, list(dict.fromkeys([*own, *where, *columns])), wanted)
    if lacking := [c for c in own if c not in data.column_names or data[c].null_count]:
        raise ValueError(f"{table.name}: {part.id} has rows without {' and '.join(lacking)}")
    masks = [pc.equal(data[c], pa.scalar(v).cast(data[c].type)) for c, v in where.items()]
    if between != ALWAYS:
        time = nanoseconds(data[about.time])
        masks.append(pa.array((time >= between[0]) & (time <= between[1])))
    if wanted.keys is not None:
        masks.append(pc.is_in(data[table.key], pa.array(keys, pa.string()).cast(data[table.key].type)))
    if masks:
        data = data.filter(reduce(pc.and_, masks))
    time = nanoseconds(data[about.time])
    # a venue's clock can be ahead of ours: nothing is received before it happened
    return data, time, np.maximum(time, nanoseconds(data[about.seen])) if about.seen else time


def read(table: SourceTable, part: Part, columns: list[str], *which, **more) -> pa.Table:
    """What `select` finds as `time`, when it was received, `symbol` ("" without a key) and the columns as doubles."""
    data, _, seen = select(table, part, columns, *which, **more)
    own = data[table.key].cast(pa.string()) if table.key else pa.array([""] * len(data), pa.string())
    # a part older than a column has none of its values
    values = {c: _double(data[c]) if c in data.column_names else pa.nulls(len(data), pa.float64()) for c in columns}
    return pa.table({"time": pa.array(seen), KEY: own, **values})


def keys_of(table: SourceTable, first: int, last: int) -> list[str]:
    """Whose rows there are in that time, by whole parts."""
    if table.key is None:
        return [""]
    return sorted(set().union(*POOL.map(lambda p: keys_in(table, p), table.within(first, last))))


def keys_in(table: SourceTable, part: Part) -> set[str]:
    """Kept on disk: every load asks, to tell which names match nothing."""
    if part.keys and part.keys[0] == part.keys[1]:
        return {part.keys[0]}
    path = store.kept(table.name, "names", [part.id, table.key]).with_suffix(".json")
    if not path.exists():
        found = pc.unique(read(table, part, [])[KEY]).to_pylist()
        store.write_atomic(path, json.dumps(found).encode())
    return set(json.loads(path.read_text()))


def by_symbol(
    parts: list[pa.Table], columns: list[str], symbols: list[str]
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Rows of several files sorted by symbol and time: the symbols, where the rows of each start, the columns.
    A symbol that was asked for and has no rows is listed too. Empties `parts`: a month of a market is gigabytes."""
    data = pa.concat_tables(parts)
    parts.clear()
    symbol = data[KEY]
    names = sorted({*symbols, *pc.unique(symbol).to_pylist()})
    code = pc.index_in(symbol, pa.array(names, symbol.type)).to_numpy()
    del symbol
    data = data.drop_columns(KEY)
    order = np.lexsort((data["time"].to_numpy(), code))
    offsets = np.concatenate([[0], np.cumsum(np.bincount(code, minlength=len(names)))])
    out = {}
    for c in ("time", *columns):
        out[c] = data[c].to_numpy()[order]
        data = data.drop_columns(c)
        # arrow keeps what it frees
        pa.default_memory_pool().release_unused()
    return names, offsets, out


def _double(column: pa.ChunkedArray) -> pa.ChunkedArray:
    if pa.types.is_temporal(column.type):
        column = column.cast(pa.timestamp("ns", getattr(column.type, "tz", None))).cast(pa.int64())
    return column.cast(pa.float64(), safe=False)
