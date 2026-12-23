"""A table's rows as they came, for `on_data`: in the order they were received, on disk, however many there are."""

import tempfile
from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from qx.data import store
from qx.data.query import Answer, Query
from qx.data.reading import KEY, POOL, read
from qx.data.settings import cache_dir
from qx.data.source import Part
from qx.panel import Rows

# values in memory at once
CELLS = 50_000_000
# what was received after the start is looked for among what happened this long before it
LATE = 3600 * 10**9

Arrays = dict[str, np.ndarray]


def read_rows(query: Query, columns: list[str], delay: int) -> Rows:
    """Those that were known in `(start, stop]`."""
    tables = [
        (a.tables[0].name, a.tables[0].key, a.at.tolist(), [k.decode() for k in a.keys.tolist()]) for a in query.parts
    ]
    parts = [p.id for _, p in _parts(query, delay)]
    made_of = [tables, parts, sorted(query.where.items()), columns, delay, query.start, query.stop]
    home = store.kept(f"{tables[0][0]} rows", str(np.datetime64(query.start, "ns").astype("M8[D]")), made_of)
    if not (blocks := store.read(home)):
        _write(home, query, columns, delay)
        store.evict()
        blocks = store.read(home)
    return Rows(blocks[0].time, blocks[0].columns["instrument"], {c: blocks[0].columns[c] for c in columns})


def _write(home, query: Query, columns: list[str], delay: int) -> None:
    kinds = {"time": np.int64, "instrument": np.int64, **dict.fromkeys(columns, np.float64)}
    cache_dir().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir(), prefix=".rows-") as folder:
        paths = {c: f"{folder}/{k}" for k, c in enumerate(kinds)}
        size = 0
        for rows in _in_order(query, columns, delay):
            size += len(rows["time"])
            for c, path in paths.items():
                with open(path, "ab") as file:
                    rows[c].tofile(file)
        # an empty file cannot be mapped
        whole = lambda c: np.memmap(paths[c], kinds[c], "r") if size else np.empty(0, kinds[c])
        store.write(home, [], np.zeros(1), {c: whole(c) for c in kinds}, whole=True)


def _in_order(query: Query, columns: list[str], delay: int) -> Iterator[Arrays]:
    """By windows of the time it happened. What was received after its window waits for the next one."""
    parts = _parts(query, delay)
    if not parts:
        return
    first, last = (
        max(_since(query, delay), min(p.first for _, p in parts)),
        min(query.stop, max(p.last for _, p in parts)),
    )
    inside = lambda p: (min(p.last, last) - max(p.first, first) + 1) / (p.last - p.first + 1)
    windows = int(sum(p.rows * inside(p) for _, p in parts) * (len(columns) + 2) // CELLS) + 1
    edges = [first + (last + 1 - first) * k // windows for k in range(windows + 1)]
    waiting: list[Arrays] = []
    for low, end in zip(edges[:-1], edges[1:], strict=True):
        here = [(a, p) for a, p in parts if p.first < end and p.last >= low]
        found = [*waiting, *POOL.map(lambda x: _read(*x, query, columns, low, end - 1), here)]  # noqa: B023
        if not found:
            continue
        rows = {c: np.concatenate([f[c] for f in found]) for c in found[0]}
        order = np.argsort(rows["time"], kind="stable")
        rows = {c: values[order] for c, values in rows.items()}
        ready = len(order) if end == edges[-1] else np.searchsorted(rows["time"], end)
        waiting = [{c: values[ready:] for c, values in rows.items()}]
        rows["time"] = rows["time"] + delay
        a, b = np.searchsorted(rows["time"][:ready], [query.start, query.stop], side="right")
        yield {c: values[a:b] for c, values in rows.items()}


def _since(query: Query, delay: int) -> int:
    late = LATE if any(a.tables[0].about.seen for a in query.parts) else 0
    return query.start - delay - late


def _parts(query: Query, delay: int) -> list[tuple[Answer, Part]]:
    out = []
    for answer in (a for a in query.parts if len(a.keys)):
        low, high = min(answer.keys).decode(), max(answer.keys).decode()
        for p in answer.tables[0].parts:
            if p.first <= query.stop and p.last >= _since(query, delay):
                if not p.keys or (p.keys[0] <= high and p.keys[1] >= low):
                    out.append((answer, p))
    return sorted(out, key=lambda x: (x[1].first, x[1].id))


def _read(answer: Answer, part: Part, query: Query, columns: list[str], first: int, last: int) -> Arrays:
    """A key can stand for several instruments, such as an asset that two venues list: each gets the row."""
    keys, counts = np.unique(answer.keys, return_counts=True)
    order = np.argsort(answer.keys, kind="stable")
    begins = np.cumsum(counts) - counts
    names = [key.decode() for key in keys.tolist()]
    data = read(answer.tables[0], part, columns, names, query.where, (first, last))
    code = pc.index_in(data[KEY], pa.array(names, pa.string())).to_numpy()
    times = counts[code]
    row = np.repeat(np.arange(len(code)), times)
    nth = np.arange(len(row)) - np.repeat(np.cumsum(times) - times, times)
    who = order[begins[code[row]] + nth]
    time = data["time"].to_numpy()[row]
    listed = time < answer.until[who]
    out = {"time": time, "instrument": answer.at[who].astype(np.int64)}
    out |= {c: data[c].to_numpy()[row] for c in columns}
    return {c: values[listed] for c, values in out.items()}
