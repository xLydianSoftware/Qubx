"""Qubx `IStorage`/`IReader` over an Iceberg data lake behind a REST catalog (e.g. R2 Data Catalog).

Install with `qubx[iceberg]`. Read-only: the lake is written elsewhere.

A lake table is `<venue>_<market>.<name>`, where the name is either a canonical
raw data type or `<kernel>_<interval>`; provider and lineage are table
properties (`dvault.*`), not name segments. Namespace and properties together
decode into a Qubx `DataType` plus the exchange/market pair Qubx addresses
readers by. "All data columns" is every column of the table; a raw table's
`ts_event` (exchange time) is presented as `timestamp`, and its `ts_recv`
(receive time) is kept as a column.
"""

import datetime as dt
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pyiceberg.catalog import Catalog
from pyiceberg.catalog.rest import RestCatalog
from pyiceberg.expressions import AlwaysTrue
from pyiceberg.io import FileIO, InputFile, InputStream, OutputFile
from pyiceberg.io.pyarrow import ArrowScan, _read_all_delete_files, schema_to_pyarrow
from pyiceberg.table import DataScan, FileScanTask, Table

from qubx import logger
from qubx.config import get_settings
from qubx.core.basics import DataType
from qubx.data.containers import RawData, RawMultiData
from qubx.data.registry import storage
from qubx.data.storage import IReader, IStorage, Transformable
from qubx.data.storages.utils import calculate_time_windows_for_chunking
from qubx.utils.time import handle_start_stop

# - column names the lake speaks in
TIME_COLUMN = "timestamp"
SYMBOL_COLUMN = "symbol"
RAW_TIME_COLUMN = "ts_event"

# - namespaces the lake owns nothing in: scratch runs and operational tables
SKIP_ROOTS = frozenset({"scratch", "ops"})

# - a derived table's `<stem>_<interval>` name
FEATURE_NAME_RE = re.compile(r"^(?P<stem>.+)_(?P<interval>\d+[a-zA-Z]+)$")

# - pyarrow's S3 client aborts a request stalled for 3 s by default; R2 stalls that long often enough
_S3_TIMEOUTS = {"s3.connect-timeout": "10", "s3.request-timeout": "60"}

# - default size of a storage's cache of lake file bytes; 0 turns it off
FILE_CACHE_MB = 512.0

_OP_SQL = {
    "sum": "sum({x})",
    "avg": "avg({x})",
    "min": "min({x})",
    "max": "max({x})",
    "first": "arg_min({x}, timestamp)",
    "last": "arg_max({x}, timestamp)",
}
# - QuestDB stores a NaN double as null, so the lake's rollups skip a NaN minute in these; first/last keep it
_SKIPS_NAN = frozenset({"sum", "avg", "min", "max"})
MINUTES_PER_DAY = 1440


def is_lake_namespace(namespace: str, *, prefix: str = "") -> bool:
    """With a `prefix` (a scratch instance), exactly the namespaces carrying it; without one,
    everything but the reserved roots. The roots stay reserved under a prefix too."""
    if prefix and not namespace.startswith(prefix):
        return False
    return namespace[len(prefix) :].split("_", 1)[0] not in SKIP_ROOTS


@dataclass(frozen=True)
class IcebergConfig:
    uri: str
    warehouse: str
    token: str


def build_catalog(cfg: IcebergConfig, name: str = "r2") -> Catalog:
    """R2 vends data-file credentials, so the bearer token is the only credential."""
    return RestCatalog(name, uri=cfg.uri, warehouse=cfg.warehouse, token=cfg.token, **_S3_TIMEOUTS)


def resample_minutes(timeframe: str) -> int | None:
    """The minutes of `timeframe` if a minute table can be resampled to it: a whole number of minutes that divides a
    day, so every bar starts at a midnight or a whole number of its own length after one. None otherwise."""
    try:
        seconds = _seconds(timeframe)
    except (ValueError, TypeError):
        return None
    if seconds <= 0 or seconds % 60 or MINUTES_PER_DAY % (seconds // 60):
        return None
    return int(seconds // 60)


def _column_sql(data: pa.Table, c: str, op: str) -> str:
    x = f'"{c}"'
    if op in _SKIPS_NAN and pa.types.is_floating(data.schema.field(c).type):
        x = f"CASE WHEN isnan({x}) THEN NULL ELSE {x} END"
    return _OP_SQL[op].format(x=x)


def aggregate(data: pa.Table, aggs: dict[str, str], interval: str) -> pa.Table:
    """Resample (timestamp, symbol, ...) rows to `interval` (see `resample_minutes`) with one aggregation per column,
    each column keeping its type: the rows the lake's `_1h`/`_1d` rollup tables are built with."""
    minutes = resample_minutes(interval)
    if minutes is None:
        raise ValueError(f"cannot resample to {interval!r}: not a whole number of minutes that divides a day")
    selects = "".join(f', {_column_sql(data, c, op)} AS "{c}"' for c, op in aggs.items())
    sql = (
        f"SELECT time_bucket(INTERVAL {minutes} MINUTE, timestamp) AS timestamp, symbol{selects} "
        f"FROM data GROUP BY 1, 2 ORDER BY symbol, timestamp"
    )
    con = duckdb.connect()
    try:
        con.register("data", data)
        rel = con.sql(sql)
        # - duckdb >= 1.5 renames fetch_arrow_table() to to_arrow_table()
        out = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()
    finally:
        con.close()
    return out.cast(pa.schema([data.schema.field(n) for n in out.column_names]))


# - the rollup tables the lake builds next to a minute table; a coarser request without one is resampled in DuckDB
ROLLUP_INTERVALS = ("1h", "1d")
OHLC_AGGS = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
DISCOVERY_ROLLUP = "1d"
DISCOVERY_PARTITIONS = 7
# - a day in the `_1d` rollup stands for the whole day of the minute table
DAY_END = dt.timedelta(hours=23, minutes=59)

# - load_table is latency-bound: 16 in flight beat 8 on a cold R2 enumeration
DISCOVERY_WORKERS = 16

VENUE_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("binance", "perp"): ("BINANCE.UM", "SWAP"),
    ("binance", "spot"): ("BINANCE", "SPOT"),
    ("hyperliquid", "perp"): ("HYPERLIQUID.F", "SWAP"),
    ("okx", "perp"): ("OKX.F", "SWAP"),
    ("bybit", "perp"): ("BYBIT.F", "SWAP"),
    ("gateio", "perp"): ("GATEIO.F", "SWAP"),
    ("kraken", "perp"): ("KRAKEN.F", "SWAP"),
    ("deribit", "options"): ("DERIBIT", "OPTION"),
    ("deribit", "perp"): ("DERIBIT", "SWAP"),
    ("lighter", "perp"): ("LIGHTER", "SWAP"),
    # - venue-less provider data, addressed as Qubx's QuestDB storage addresses it
    ("global", "crypto"): ("COINGECKO", "FUNDAMENTAL"),
}

_FEATURE_DTYPES = {"candles": DataType.OHLC, "quotes": DataType.QUOTE}
_RAW_DTYPES = {"trades": DataType.TRADE, "quotes": DataType.QUOTE}
# - a Qubx data-type request answers to these lake stems besides its own name
_STEM_ALIASES: dict[str, tuple[str, ...]] = {"ohlc": ("candles",), "quote": ("quotes",), "trade": ("trades",)}


def _seconds(timeframe: str) -> float:
    return pd.Timedelta(timeframe).total_seconds()


def _tf_name(seconds: int) -> str | None:
    """`1m`, `4h`, `1d`: the largest whole unit; None for a span that is no whole number of minutes."""
    if seconds <= 0 or seconds % 60:
        return None
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return None


def _canonical_timeframe(value: str) -> str:
    try:
        return _tf_name(int(_seconds(value))) or value.lower()
    except (ValueError, TypeError):
        return value.lower()


def _suffixed(name: str) -> tuple[str, str] | None:
    """`(stem, canonical timeframe)` of a `<stem>_<interval>` name; a suffix that is no interval is part of the name."""
    parsed = FEATURE_NAME_RE.match(name)
    if parsed is None:
        return None
    try:
        seconds = int(_seconds(parsed["interval"]))
    except (ValueError, TypeError):
        return None
    return parsed["stem"], _tf_name(seconds) or parsed["interval"].lower()


def _known_dtype(name: str) -> DataType | None:
    resolved, _ = DataType.from_str(name)
    return None if resolved == DataType.NONE else resolved


@dataclass(frozen=True)
class LakeTable:
    identifier: tuple[str, ...]
    kind: str
    provider: str
    dtype: DataType
    alias: str | None
    timeframe: str | None
    aggs: dict[str, str]
    rollups: dict[str, tuple[str, ...]]

    @property
    def time_column(self) -> str:
        return RAW_TIME_COLUMN if self.kind == "raw" else TIME_COLUMN

    @property
    def name_key(self) -> str:
        """The request name this table answers to: the kernel for a feature
        table, the data type for a raw one."""
        last = self.identifier[-1]
        if self.timeframe and last.endswith(f"_{self.timeframe}"):
            return last[: -len(self.timeframe) - 1]
        return last

    @property
    def request(self) -> str:
        base = self.alias or str(self.dtype)
        return f"{base}({self.timeframe})" if self.timeframe else base


def decode_table(identifier: tuple[str, ...], properties: dict[str, str], *, prefix: str = "") -> LakeTable | None:
    if len(identifier) != 2 or not is_lake_namespace(identifier[0], prefix=prefix):
        return None
    kind = properties.get("dvault.kind")
    if not kind:
        # - every lake table carries dvault.kind; one without it was not written by the lake
        logger.warning(f"[iceberg] {'.'.join(identifier)} carries no dvault.kind property; skipped")
        return None
    name = identifier[1]
    provider = properties.get("dvault.provider", "")
    aggs = {k.removeprefix("dvault.agg."): v for k, v in properties.items() if k.startswith("dvault.agg.")}

    if kind == "raw":
        dtype = _RAW_DTYPES.get(name, DataType.RECORD)
        alias = name if dtype == DataType.RECORD else None
        return LakeTable(tuple(identifier), kind, provider, dtype, alias, None, aggs, {})

    kernel, interval = properties.get("dvault.kernel"), properties.get("dvault.interval")
    if not kernel or not interval:
        kernel, interval = _suffixed(name) or (name, None)
    dtype = _FEATURE_DTYPES.get(kernel) or _known_dtype(kernel) or DataType.RECORD
    alias = kernel if dtype == DataType.RECORD else None
    return LakeTable(tuple(identifier), kind, provider, dtype, alias, interval, aggs, {})


def _record_batch(data: pa.Table) -> pa.RecordBatch:
    batches = data.combine_chunks().to_batches()
    if len(batches) > 1:
        # - a RawData holds one RecordBatch; only >2GiB of one variable-width column keeps several chunks
        raise ValueError(f"{data.num_rows} rows do not fit one Arrow record batch: read a narrower range")
    if not batches:
        return pa.RecordBatch.from_pylist([], schema=data.schema)
    return batches[0]


def _raw_data(data_id: str, dtype: DataType | str, data: pa.Table) -> RawData:
    return RawData.from_record_batch(data_id, dtype, _record_batch(data))


def _iso(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).isoformat()


def _bound_to_datetime64(raw: bytes) -> np.datetime64:
    """Iceberg column bounds are the type's single-value serialization: a
    timestamp is int64 microseconds, little-endian."""
    return np.datetime64(int.from_bytes(raw, "little", signed=True), "us")


def _in_list(values: list[str]) -> str:
    return f"{SYMBOL_COLUMN} in ({', '.join(repr(str(v)) for v in values)})"


def _shape(data: pa.Table, time_column: str) -> pa.Table:
    """The reader's column layout: the time column presented as `timestamp`,
    then `symbol`, then everything else in schema order."""
    if time_column != TIME_COLUMN:
        data = data.rename_columns([TIME_COLUMN if n == time_column else n for n in data.column_names])
    rest = [n for n in data.column_names if n not in (TIME_COLUMN, SYMBOL_COLUMN)]
    return data.select([TIME_COLUMN, SYMBOL_COLUMN, *rest])


def _containers(data: pa.Table, dtype: DataType | str, data_id: str | list[str]) -> Transformable:
    data = data.sort_by([(SYMBOL_COLUMN, "ascending"), (TIME_COLUMN, "ascending")])
    empty = data.drop_columns([SYMBOL_COLUMN]).slice(0, 0)
    per_symbol, offset = {}, 0
    for group in pc.value_counts(data.column(SYMBOL_COLUMN)).to_pylist():
        rows = group["counts"]
        per_symbol[group["values"]] = data.slice(offset, rows).drop_columns([SYMBOL_COLUMN])
        offset += rows

    if isinstance(data_id, str):
        return _raw_data(data_id, dtype, per_symbol.get(data_id, empty))
    return RawMultiData([_raw_data(s, dtype, part) for s, part in per_symbol.items()])


def _task_order(task: FileScanTask, field_id: int) -> tuple[int, int]:
    """Files inside a symbol partition are time-contiguous, so a file's lower
    bound on the time column orders the stream; a file without one goes last."""
    raw = (task.file.lower_bounds or {}).get(field_id)
    return (1, 0) if raw is None else (0, int.from_bytes(raw, "little", signed=True))


def _task_batches(scan: DataScan, tasks: list[FileScanTask]) -> Iterator[pa.RecordBatch]:
    arrow = ArrowScan(scan.table_metadata, scan.io, scan.projection(), scan.row_filter, scan.case_sensitive)
    for task in tasks:
        # - pyiceberg 0.12's public to_record_batches materializes each task's batches as a list;
        #   this private generator is the only batch-lazy entry point
        deletes = _read_all_delete_files(scan.io, [task])
        yield from arrow._record_batches_from_scan_tasks_and_deletes([task], deletes)


def _row_chunks(batches: Iterator[pa.RecordBatch], chunksize: int) -> Iterator[pa.Table]:
    """Regroup a batch stream into tables of exactly `chunksize` rows (the last
    one shorter), holding at most one chunk plus one batch."""
    pending: list[pa.Table] = []
    rows = 0
    for batch in batches:
        table = pa.Table.from_batches([batch])
        while rows + table.num_rows >= chunksize:
            pending.append(table.slice(0, chunksize - rows))
            # - files can differ in string width, as `to_table` allows, so the chunk is promoted
            yield pa.concat_tables(pending, promote_options="permissive")
            table = table.slice(chunksize - rows)
            pending, rows = [], 0
        if table.num_rows:
            pending.append(table)
            rows += table.num_rows
    if rows:
        yield pa.concat_tables(pending, promote_options="permissive")


class FileBytesCache:
    """
    Bytes of lake files (data files and manifests) by location, the least recently used dropped first
    once `max_bytes` is reached; a file larger than that is not kept. Iceberg never rewrites a file in
    place, so a location always holds the same bytes.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self.hits = 0
        self.misses = 0
        self.dropped = 0
        self._files: OrderedDict[str, pa.Buffer] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, location: str) -> pa.Buffer | None:
        with self._lock:
            data = self._files.get(location)
            if data is None:
                self.misses += 1
                return None
            self._files.move_to_end(location)
            self.hits += 1
            return data

    def put(self, location: str, data: pa.Buffer) -> None:
        if data.size > self.max_bytes:
            return
        with self._lock:
            if (old := self._files.pop(location, None)) is not None:
                self.size -= old.size
            self._files[location] = data
            self.size += data.size
            while self.size > self.max_bytes:
                _, gone = self._files.popitem(last=False)
                self.size -= gone.size
                self.dropped += 1

    def clear(self) -> None:
        with self._lock:
            self._files.clear()
            self.size = 0


class _CachingInputFile(InputFile):
    def __init__(self, inner: InputFile, cache: FileBytesCache) -> None:
        super().__init__(inner.location)
        self._inner = inner
        self._cache = cache

    def __len__(self) -> int:
        return len(self._inner)

    def exists(self) -> bool:
        return self._inner.exists()

    def open(self, seekable: bool = True) -> InputStream:
        data = self._cache.get(self.location)
        if data is None:
            with self._inner.open(seekable=False) as f:
                data = pa.py_buffer(f.read())
            self._cache.put(self.location, data)
        return pa.BufferReader(data)


class _CachingFileIO(FileIO):
    """
    A table's FileIO whose reads go through a FileBytesCache.
    """

    def __init__(self, inner: FileIO, cache: FileBytesCache) -> None:
        super().__init__(inner.properties)
        self._inner = inner
        self._cache = cache

    def new_input(self, location: str) -> InputFile:
        return _CachingInputFile(self._inner.new_input(location), self._cache)

    def new_output(self, location: str) -> OutputFile:
        return self._inner.new_output(location)

    def delete(self, location: str | InputFile | OutputFile) -> None:
        self._inner.delete(location)


class IcebergLakeReader(IReader):
    """Reads one (exchange, market) slice of the lake."""

    # - every loaded Table brings its own FileIO (an S3 client with threads and eventfds); loading one per
    # - read accumulates them faster than they are collected, so a table is reused for this many seconds
    TABLE_TTL_SECONDS = 600.0

    def __init__(
        self,
        catalog: Catalog,
        exchange: str,
        market: str,
        tables: list[LakeTable] | Callable[[], list[LakeTable]],
        names: Callable[[], list[tuple[str, ...]]] | None = None,
        load: Callable[[tuple[str, ...]], LakeTable | None] | None = None,
        file_cache: FileBytesCache | None = None,
    ) -> None:
        """`tables` enumerates the slice; `names` and `load` let a single request
        resolve from table names and load only what it reads. Without them the
        enumeration stands in for both. `file_cache` keeps the bytes of the files
        read, shared with the other readers of the same storage."""
        self.exchange = exchange
        self.market = market
        self._catalog = catalog
        self._source = tables
        self._names = names or (lambda: [t.identifier for t in self.tables])
        self._load = load or (lambda identifier: {t.identifier: t for t in self.tables}.get(identifier))
        self._resolved: list[LakeTable] | None = None
        self._symbols: dict[tuple[str, ...], list[str]] = {}
        self._days: dict[tuple[str, ...], dict[str, tuple[np.datetime64, np.datetime64]]] = {}
        self._loaded: dict[tuple[str, ...], tuple[Table, float]] = {}
        self._loaded_lock = threading.Lock()
        self._file_cache = file_cache

    def _table(self, identifier: tuple[str, ...]) -> Table:
        """The loaded table, reloaded once it is older than `TABLE_TTL_SECONDS` so a long-lived reader
        still sees new snapshots."""
        now = time.monotonic()
        with self._loaded_lock:
            hit = self._loaded.get(identifier)
            if hit is not None and now - hit[1] < self.TABLE_TTL_SECONDS:
                return hit[0]
        table = self._catalog.load_table(identifier)
        if self._file_cache is not None:
            table.io = _CachingFileIO(table.io, self._file_cache)
        with self._loaded_lock:
            self._loaded[identifier] = (table, now)
        return table

    def _discover(self) -> None:
        """Layout discovery costs a namespace walk and one `load_table` per
        table, so it waits for the first request instead of running when a
        reader is handed out."""
        if self._resolved is not None:
            return
        resolved = self._source() if callable(self._source) else list(self._source)
        self._claim(((t.name_key, t.timeframe), f"{t.name_key}({t.timeframe})", t.identifier) for t in resolved)
        # - `_resolved` says "discovery is done", so it is published only once the clash check passed
        self._resolved = resolved

    def _claim(self, entries: Iterable[tuple[Hashable, str, tuple[str, ...]]]) -> dict:
        """`key -> identifier`, refusing two tables that answer one request."""
        claimed: dict = {}
        for key, request, identifier in entries:
            if key in claimed:
                raise ValueError(
                    f"{self.exchange}/{self.market}: {'.'.join(claimed[key])} and {'.'.join(identifier)} "
                    f"both answer {request}"
                )
            claimed[key] = identifier
        return claimed

    @property
    def tables(self) -> list[LakeTable]:
        self._discover()
        return self._resolved  # type: ignore[return-value]

    def _candidates(self, name: str) -> dict[tuple[str, ...], tuple[LakeTable | None, str | None]]:
        """Every table answering `name`, by identifier: a suffixed name carries its
        timeframe and stays unloaded; a bare one is loaded, since only its
        properties say whether it has a timeframe. Tables the lake did not
        write are dropped."""
        stems = (name, *_STEM_ALIASES.get(name, ()))
        found: dict[tuple[str, ...], tuple[LakeTable | None, str | None]] = {}
        for identifier in self._names():
            suffixed = _suffixed(identifier[-1])
            if suffixed:
                if suffixed[0] in stems:
                    found[identifier] = (None, suffixed[1])
            elif identifier[-1] in stems and (table := self._load(identifier)) is not None:
                found[identifier] = (table, table.timeframe)
        return found

    def _resolve(self, dtype: DataType | str) -> tuple[LakeTable, str | None]:
        """Map a request to the table that answers it and the timeframe it must
        be resampled to (None when the table is already at the right one)."""
        request = str(dtype)
        name, _, params = request.partition("(")
        name = name.strip().lower()
        timeframe = _canonical_timeframe(params.rstrip(")").strip()) if params else None
        missing = f"no lake table for {request!r} in {self.exchange}/{self.market}"

        candidates = self._candidates(name)
        if not candidates:
            raise ValueError(missing)
        claimed = self._claim((tf, f"{name}({tf})", i) for i, (_, tf) in sorted(candidates.items()))

        resample, table = None, None
        if timeframe is None:
            chosen = claimed.get(None) or claimed[min((tf for tf in claimed if tf), key=_seconds)]
        elif timeframe in claimed:
            chosen = claimed[timeframe]
        else:
            finer = sorted((tf for tf in claimed if tf and _seconds(tf) < _seconds(timeframe)), key=_seconds)
            if finer and resample_minutes(timeframe) is None:
                raise ValueError(
                    f"{request!r}: no {timeframe} rollup, and only a whole number of minutes that divides a day "
                    "can be resampled"
                )
            # - a resample aggregates the finest-grained truth it can: a base table, never another rollup
            for tf in reversed(finer):
                if _seconds(timeframe) % _seconds(tf):
                    continue
                table = candidates[claimed[tf]][0] or self._load(claimed[tf])
                if table is not None and table.kind != "rollup":
                    chosen, resample = claimed[tf], timeframe
                    break
            else:
                raise ValueError(f"no lake table at or below {timeframe} for {request!r}")

        table = table or candidates[chosen][0] or self._load(chosen)
        if table is None:
            # - a namespace with no lake table at all answers with the storage's own error
            self._discover()
            raise ValueError(missing)
        if table.timeframe is None or table.kind in ("raw", "event"):
            return table, resample
        return replace(table, rollups=self._rollups_by_name(chosen)), resample

    def _rollups_by_name(self, identifier: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        suffixed = _suffixed(identifier[-1])
        stem = suffixed[0] if suffixed else identifier[-1]
        names = set(self._names())
        rollups = {i: (*identifier[:-1], f"{stem}_{i}") for i in ROLLUP_INTERVALS}
        return {i: r for i, r in rollups.items() if r in names and r != identifier}

    def _aggs_for(self, table: LakeTable, columns: list[str]) -> dict[str, str]:
        fixed = OHLC_AGGS if table.dtype == DataType.OHLC else {}
        aggs = {c: fixed.get(c) or table.aggs.get(c) for c in columns}
        missing = sorted(c for c, op in aggs.items() if not op)
        if missing:
            raise ValueError(f"{'.'.join(table.identifier)}: no aggregation known for {missing}")
        return aggs

    def answers(self, dtype: DataType | str) -> bool:
        """Whether a table of this slice answers `dtype`, at its own timeframe or by a resample."""
        try:
            self._resolve(dtype)
        except ValueError:
            return False
        return True

    def schema(self, dtype: DataType | str) -> pa.Schema:
        """The columns a read of `dtype` answers with, `timestamp` first and no `symbol`; a resample keeps the
        types of the table it aggregates."""
        table, _ = self._resolve(dtype)
        source = schema_to_pyarrow(self._table(table.identifier).schema(), include_field_ids=False)
        return _shape(source.empty_table(), table.time_column).drop_columns([SYMBOL_COLUMN]).schema

    def aggregations(self, dtype: DataType | str) -> dict[str, str]:
        """The aggregation of each data column (`first`, `last`, `sum`, `avg`, `min`, `max`) that `dtype`'s table
        family is resampled and rolled up with."""
        table, _ = self._resolve(dtype)
        return self._aggs_for(table, [n for n in self.schema(dtype).names if n != TIME_COLUMN])

    def _plan(
        self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None = None
    ) -> tuple[Table, DataScan]:
        source = self._table(table.identifier)
        time_column = table.time_column
        names = source.schema().column_names
        if columns is None:
            projection = tuple(names)
        else:
            missing = sorted(set(columns) - set(names))
            if missing:
                raise ValueError(f"{'.'.join(table.identifier)} has no column(s) {missing}")
            keep = {time_column, SYMBOL_COLUMN, *columns}
            projection = tuple(n for n in names if n in keep)

        predicates = []
        if start is not None:
            predicates.append(f"{time_column} >= '{_iso(start)}'")
        if stop is not None:
            predicates.append(f"{time_column} < '{_iso(stop)}'")
        if symbols:
            predicates.append(_in_list(symbols))

        scan = source.scan(
            row_filter=" and ".join(predicates) if predicates else AlwaysTrue(),
            selected_fields=projection,
        )
        return source, scan

    def _scan(
        self, table: LakeTable, symbols: list[str] | None, start, stop, columns: list[str] | None = None
    ) -> pa.Table:
        _, scan = self._plan(table, symbols, start, stop, columns)
        return _shape(scan.to_arrow(), table.time_column)

    def _block(
        self,
        table: LakeTable,
        resample: str | None,
        dtype: DataType | str,
        data_id: str | list[str],
        symbols: list[str] | None,
        start,
        stop,
        columns: list[str] | None = None,
    ) -> Transformable:
        rollup = table.rollups.get(resample) if resample else None
        source = replace(table, identifier=rollup, timeframe=resample) if rollup else table
        data = self._scan(source, symbols, start, stop, columns)
        if resample and rollup is None:
            columns = [n for n in data.column_names if n not in (TIME_COLUMN, SYMBOL_COLUMN)]
            data = aggregate(data, self._aggs_for(table, columns), resample)
        return _containers(data, dtype, data_id)

    def _stream(
        self,
        table: LakeTable,
        dtype: DataType | str,
        data_id: str | list[str],
        symbols: list[str] | None,
        start,
        stop,
        chunksize: int,
        columns: list[str] | None = None,
    ) -> Iterator[Transformable]:
        """A table with no native timeframe has no windows to cut, so `chunksize`
        counts rows: plan once, then read the files one at a time, oldest first."""
        source, scan = self._plan(table, symbols, start, stop, columns)
        field_id = source.schema().find_field(table.time_column).field_id
        tasks = sorted(scan.plan_files(), key=partial(_task_order, field_id=field_id))
        batches = _task_batches(scan, tasks)
        for chunk in _row_chunks(batches, chunksize):
            yield _containers(_shape(chunk, table.time_column), dtype, data_id)

    def read(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        chunksize=0,
        **kwargs,
    ) -> Iterator[Transformable] | Transformable:
        table, resample = self._resolve(dtype)
        columns = kwargs.get("columns")
        if columns is not None:
            columns = [columns] if isinstance(columns, str) else list(columns)
        if isinstance(data_id, str):
            symbols = [data_id]
        else:
            symbols = list(data_id) or None

        start_ts, stop_ts = handle_start_stop(start, stop, convert=pd.Timestamp)
        if chunksize <= 0:
            return self._block(table, resample, dtype, data_id, symbols, start_ts, stop_ts, columns)

        timeframe = resample or table.timeframe or ""
        if not timeframe:
            return self._stream(table, dtype, data_id, symbols, start_ts, stop_ts, chunksize, columns)
        # - an open-ended range has no windows to cut: read it as one block
        windows = calculate_time_windows_for_chunking(start_ts, stop_ts, timeframe, chunksize) or [(start_ts, stop_ts)]
        return (self._block(table, resample, dtype, data_id, symbols, w0, w1, columns) for w0, w1 in windows)

    def _discovery_table(self, table: LakeTable) -> tuple[str, ...] | None:
        """The `_1d` rollup a feature family is discovered through: its symbols
        and their spans, one small file per year, instead of the minute table's
        whole history. A `_1d` table is its own; a raw table has neither."""
        rollup = table.rollups.get(DISCOVERY_ROLLUP)
        if rollup is not None:
            return rollup
        return table.identifier if table.timeframe == DISCOVERY_ROLLUP else None

    def _day_index(self, identifier: tuple[str, ...]) -> dict[str, tuple[np.datetime64, np.datetime64]]:
        """First and last day of every symbol in a `_1d` table, cached for the
        life of the reader: one projected scan answers every later call."""
        cached = self._days.get(identifier)
        if cached is not None:
            return cached
        source = self._table(identifier)
        data = source.scan(selected_fields=(SYMBOL_COLUMN, TIME_COLUMN)).to_arrow()
        spans = data.group_by(SYMBOL_COLUMN).aggregate([(TIME_COLUMN, "min"), (TIME_COLUMN, "max")])
        index = {
            row[SYMBOL_COLUMN]: (
                np.datetime64(row[f"{TIME_COLUMN}_min"]),
                np.datetime64(row[f"{TIME_COLUMN}_max"] + DAY_END),
            )
            for row in spans.to_pylist()
        }
        self._days[identifier] = index
        return index

    def _symbols_of(self, table: LakeTable) -> list[str]:
        discovery = self._discovery_table(table)
        if discovery is not None:
            return sorted(self._day_index(discovery))
        cached = self._symbols.get(table.identifier)
        if cached is not None:
            return cached
        source = self._table(table.identifier)
        partitions = [f.name for f in source.spec().fields]
        values = source.inspect.partitions().column("partition").to_pylist()
        if SYMBOL_COLUMN in partitions:
            found = sorted({v[SYMBOL_COLUMN] for v in values if v.get(SYMBOL_COLUMN)})
        else:
            found = sorted(self._scan_symbols(source, table, partitions, values))
        self._symbols[table.identifier] = found
        return found

    def _scan_symbols(self, source: Table, table: LakeTable, partitions: list[str], values: list[dict]) -> list[str]:
        """Fallback for a family with no `_1d` rollup. Feature tables partition
        by time, so symbols only exist in the data: read the column out of the
        most recent partitions rather than all of them."""
        days = sorted(v[partitions[0]] for v in values) if partitions else []
        days = [d for d in days if isinstance(d, dt.date)]
        row_filter = AlwaysTrue()
        if days:
            since = dt.datetime.combine(days[-DISCOVERY_PARTITIONS:][0], dt.time())
            row_filter = f"{table.time_column} >= '{since.isoformat()}'"
        data = source.scan(row_filter=row_filter, selected_fields=(SYMBOL_COLUMN,)).to_arrow()
        return pc.unique(data.column(SYMBOL_COLUMN)).to_pylist()

    def get_data_id(self, dtype: DataType | str = DataType.ALL) -> list[str]:
        if str(dtype) == str(DataType.ALL):
            found: set[str] = set()
            for table in self.tables:
                found.update(self._symbols_of(table))
            return sorted(found)
        table, _ = self._resolve(dtype)
        return list(self._symbols_of(table))

    def get_data_types(self, data_id: str) -> list[DataType]:
        return [t.request for t in self.tables if data_id in self._symbols_of(t)]  # type: ignore[misc]

    def get_time_range(self, data_id: str, dtype: DataType | str) -> tuple[np.datetime64, np.datetime64]:
        table, _ = self._resolve(dtype)
        discovery = self._discovery_table(table)
        if discovery is not None:
            span = self._day_index(discovery).get(data_id)
            if span is None:
                raise ValueError(f"{'.'.join(discovery)} has no data for {data_id}")
            return span

        source = self._table(table.identifier)
        if SYMBOL_COLUMN in [f.name for f in source.spec().fields]:
            return self._range_from_files(source, table, data_id)
        return self._range_from_scan(source, table, data_id)

    @staticmethod
    def _range_from_scan(source: Table, table: LakeTable, data_id: str) -> tuple[np.datetime64, np.datetime64]:
        """Fallback for a family with no `_1d` rollup: only the data itself says
        how far a symbol runs."""
        data = source.scan(
            row_filter=f"{SYMBOL_COLUMN} == '{data_id}'", selected_fields=(table.time_column,)
        ).to_arrow()
        if data.num_rows == 0:
            raise ValueError(f"{'.'.join(table.identifier)} has no data for {data_id}")
        column = data.column(table.time_column)
        return np.datetime64(pc.min(column).as_py()), np.datetime64(pc.max(column).as_py())

    @staticmethod
    def _range_from_files(source: Table, table: LakeTable, data_id: str) -> tuple[np.datetime64, np.datetime64]:
        """Symbol-partitioned tables answer from file statistics — no data read."""
        field_id = source.schema().find_field(table.time_column).field_id
        lows, highs = [], []
        for row in source.inspect.files().to_pylist():
            if row["partition"].get(SYMBOL_COLUMN) != data_id:
                continue
            lows.append(dict(row["lower_bounds"])[field_id])
            highs.append(dict(row["upper_bounds"])[field_id])
        if not lows:
            raise ValueError(f"{'.'.join(table.identifier)} has no files for {data_id}")
        return min(map(_bound_to_datetime64, lows)), max(map(_bound_to_datetime64, highs))

    def close(self) -> None:
        self._symbols.clear()
        self._days.clear()


@storage("iceberg")
class IcebergLakeStorage(IStorage):
    """Lake-wide entry point: `StorageRegistry.get("iceberg::r2")` or
    `IcebergLakeStorage()` build the R2 catalog from configuration, and
    `from_catalog` wraps any pyiceberg catalog directly."""

    def __init__(
        self,
        account: str = "r2",
        *,
        uri: str | None = None,
        warehouse: str | None = None,
        token: str | None = None,
        namespace_prefix: str = "",
        file_cache_mb: float = FILE_CACHE_MB,
    ) -> None:
        """`file_cache_mb` caps the bytes of lake files kept in memory and shared by the readers; 0 turns it off."""
        prefix = _resolve_namespace_prefix(account, namespace_prefix)
        catalog = build_catalog(_resolve_config(account, uri, warehouse, token), name=account)
        self._setup(catalog, namespace_prefix=prefix, file_cache_mb=file_cache_mb)

    @classmethod
    def from_catalog(
        cls, catalog: Catalog, *, namespace_prefix: str | None = None, file_cache_mb: float = FILE_CACHE_MB
    ) -> "IcebergLakeStorage":
        """`namespace_prefix` omitted (`None`) falls back to
        `DVAULT_ICEBERG_NAMESPACE_PREFIX`, same as `__init__`; there is no
        `account` here, so `~/.qubx/config.json`'s per-account prefix does not
        apply. An explicit value -- including `""` -- always wins."""
        instance = cls.__new__(cls)
        prefix = namespace_prefix if namespace_prefix is not None else _namespace_prefix_from_env()
        instance._setup(catalog, namespace_prefix=prefix, file_cache_mb=file_cache_mb)
        return instance

    def _setup(self, catalog: Catalog, *, namespace_prefix: str = "", file_cache_mb: float = FILE_CACHE_MB) -> None:
        self._catalog = catalog
        self._file_cache = FileBytesCache(int(file_cache_mb * 2**20)) if file_cache_mb > 0 else None
        self._namespace_prefix = namespace_prefix
        self._namespaces: dict[tuple[str, str], str] | None = None
        self._names: dict[str, list[tuple[str, ...]]] = {}
        self._tables: dict[str, list[LakeTable]] = {}
        self._decoded: dict[tuple[str, ...], LakeTable | None] = {}
        self._lock = threading.Lock()
        self._table_lock = threading.Lock()

    def _lake_namespaces(self) -> dict[tuple[str, str], str]:
        """(EXCHANGE, MARKET) -> namespace, from namespace names alone."""
        namespaces = self._namespaces
        if namespaces is None:
            namespaces = {}
            for identifier in self._catalog.list_namespaces():
                if len(identifier) != 1 or not is_lake_namespace(identifier[0], prefix=self._namespace_prefix):
                    continue
                namespace = identifier[0]
                venue, _, market = namespace.removeprefix(self._namespace_prefix).rpartition("_")
                qubx_names = VENUE_MAP.get((venue, market))
                if qubx_names is not None:
                    namespaces[qubx_names] = namespace
            self._namespaces = namespaces
        return namespaces

    def _venues(self) -> list[tuple[str, str]]:
        """(EXCHANGE, MARKET) pairs whose namespace holds a table: an empty namespace is no venue."""
        namespaces = self._lake_namespaces()
        with ThreadPoolExecutor(max_workers=max(1, min(DISCOVERY_WORKERS, len(namespaces)))) as pool:
            listed = list(pool.map(self._list_names, namespaces.values()))
        return [venue for venue, names in zip(namespaces, listed) if names]

    def get_exchanges(self) -> list[str]:
        return sorted({exchange for exchange, _ in self._venues()})

    def get_market_types(self, exchange: str) -> list[str]:
        return sorted(market for name, market in self._venues() if name == exchange.upper())

    def get_reader(self, exchange: str, market: str) -> IcebergLakeReader:
        """Handing out a reader costs nothing: the layout is discovered on the
        reader's first request."""
        name, kind = exchange.upper(), market.upper()
        return IcebergLakeReader(
            self._catalog,
            name,
            kind,
            partial(self._tables_for, exchange, market),
            names=partial(self._table_names, exchange, market),
            load=self._load_table,
            file_cache=self._file_cache,
        )

    def read_venues(
        self,
        exchanges: list[str],
        market: str,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
    ) -> pd.DataFrame:
        """One frame across venues, `venue` first, exchanges in the given order.

        Cross-venue tables are reserved and never created, so a multi-venue
        request is served by reading each venue's own table and stacking them.
        """
        frames = []
        for exchange in exchanges:
            data = self[exchange, market].read(data_id, dtype, start, stop)
            frame = data.to_pd(id_in_index=True) if isinstance(data, RawMultiData) else data.to_pd()
            if frame.empty:
                continue
            frame.insert(0, "venue", exchange.upper())
            frames.append(frame)
        return pd.concat(frames) if frames else pd.DataFrame(columns=["venue"])

    def _namespace_of(self, exchange: str, market: str) -> str:
        namespace = self._lake_namespaces().get((exchange.upper(), market.upper()))
        if namespace is None:
            raise _no_tables(exchange, market)
        return namespace

    def _list_names(self, namespace: str) -> list[tuple[str, ...]]:
        """Listed on first use and refilled on a miss: a concurrent `close()` may clear the cache."""
        names = self._names.get(namespace)
        if names is None:
            names = self._names[namespace] = [tuple(t) for t in self._catalog.list_tables(namespace)]
        return names

    def _table_names(self, exchange: str, market: str) -> list[tuple[str, ...]]:
        names = self._list_names(self._namespace_of(exchange, market))
        if not names:
            raise _no_tables(exchange, market)
        return names

    def _load_table(self, identifier: tuple[str, ...]) -> LakeTable | None:
        """One table's decoded properties, loaded once for the life of the storage.
        The lock is held across the load: a lazy read needs one or two tables."""
        with self._table_lock:
            if identifier not in self._decoded:
                properties = self._catalog.load_table(identifier).properties
                self._decoded[identifier] = decode_table(identifier, properties, prefix=self._namespace_prefix)
            return self._decoded[identifier]

    def _tables_for(self, exchange: str, market: str) -> list[LakeTable]:
        namespace = self._namespace_of(exchange, market)
        with self._lock:
            if namespace not in self._tables:
                tables = self._load_namespace(namespace)
                if not tables:
                    raise _no_tables(exchange, market)
                self._tables[namespace] = tables
            return self._tables[namespace]

    def _load_namespace(self, namespace: str) -> list[LakeTable]:
        identifiers = self._list_names(namespace)
        with ThreadPoolExecutor(max_workers=DISCOVERY_WORKERS) as pool:
            properties = list(pool.map(lambda i: self._catalog.load_table(i).properties, identifiers))
        entries = []
        for identifier, props in zip(identifiers, properties):
            decoded = decode_table(identifier, props, prefix=self._namespace_prefix)
            with self._table_lock:
                self._decoded.setdefault(identifier, decoded)
            if decoded is not None:
                entries.append((decoded, props))
        return _attach_rollups(entries)

    def close(self) -> None:
        self._namespaces = None
        self._names.clear()
        self._tables.clear()
        self._decoded.clear()
        if self._file_cache is not None:
            self._file_cache.clear()


def _no_tables(exchange: str, market: str) -> ValueError:
    return ValueError(f"no lake tables for exchange {exchange!r} and market type {market!r}")


def _attach_rollups(entries: list[tuple[LakeTable, dict[str, str]]]) -> list[LakeTable]:
    """A rollup is not a table of its own to a reader — it is a coarser
    timeframe of its base, reachable through `LakeTable.rollups`."""
    bases = {t.identifier: t for t, props in entries if not props.get("dvault.rollup_of")}
    rollups: dict[tuple[str, ...], dict[str, tuple[str, ...]]] = {}
    for table, props in entries:
        base = props.get("dvault.rollup_of")
        if not base or not table.timeframe:
            continue
        rollups.setdefault(tuple(base.split(".")), {})[table.timeframe] = table.identifier
    return [replace(t, rollups=rollups.get(i, {})) for i, t in sorted(bases.items())]


def _qubx_account(account: str) -> dict[str, str]:
    """The account's fields set in QubxSettings (`~/.qubx/config.json` or `QUBX_ICEBERG__<ACCOUNT>__<FIELD>`)."""
    configured = get_settings().iceberg.get(account)
    return configured.model_dump(exclude_none=True) if configured else {}


def _namespace_prefix_from_env() -> str:
    return os.environ.get("DVAULT_ICEBERG_NAMESPACE_PREFIX") or ""


def _resolve_namespace_prefix(account: str, explicit: str) -> str:
    """Same precedence as `_resolve_config`'s per-key fallback: explicit arg,
    then `~/.qubx/config.json`, then `DVAULT_ICEBERG_NAMESPACE_PREFIX`."""
    configured = _qubx_account(account)
    return explicit or configured.get("namespace_prefix") or _namespace_prefix_from_env()


def _resolve_config(account: str, uri: str | None, warehouse: str | None, token: str | None) -> IcebergConfig:
    configured = _qubx_account(account)
    resolved, missing = {}, []
    for key, explicit in (("uri", uri), ("warehouse", warehouse), ("token", token)):
        value = explicit or configured.get(key) or os.environ.get(f"DVAULT_ICEBERG_{key.upper()}")
        if not value:
            missing.append(key)
        resolved[key] = value
    if missing:
        raise ValueError(
            f"iceberg account {account!r}: missing {', '.join(missing)} — pass it explicitly, "
            f"put it in ~/.qubx/config.json under iceberg.{account}, or set DVAULT_ICEBERG_*"
        )
    return IcebergConfig(**resolved)
