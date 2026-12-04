from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit

from qubx import logger
from qubx.core.basics import DataType
from qubx.data.containers import RawData, RawMultiData
from qubx.data.registry import storage
from qubx.data.storage import IReader, IStorage
from qubx.data.storages.utils import calculate_time_windows_for_chunking
from qubx.rate_limiting import RateLimitGateTimeout
from qubx.utils.time import to_timedelta


@njit
def _tol_mask_nb(times_ns: np.ndarray, tolerance_ns: int, keep_last: bool) -> np.ndarray:
    """
    Numba-compiled greedy tolerance-grouping mask.

    Scans `times_ns` (sorted int64 nanosecond timestamps) left-to-right,
    extending the current group while successive elements fall within `tolerance_ns` of the group's first element.
    Exactly one element per group is marked True in the returned boolean array - the last element of
    the group when ``keep_last=True``, otherwise the first.
    """
    n = len(times_ns)
    keep = np.zeros(n, dtype=np.bool_)
    i = 0
    while i < n:
        j = i + 1
        while j < n and times_ns[j] - times_ns[i] <= tolerance_ns:
            j += 1
        # - group spans [i, j); mark the chosen representative
        keep[j - 1 if keep_last else i] = True
        i = j
    return keep


class MultiReader(IReader):
    """
    An IReader that combines data from multiple IReader instances for the same exchange and market type.

    Reads from all underlying readers, merges results by sorting on the time column and deduplicating timestamp collisions
    according to the configured strategy.

    Deduplication modes (controlled by ``tolerance`` and ``keep``):

    * ``tolerance=None`` (default) — **exact** dedup: rows with identical
      timestamps are collapsed; the last reader in the list wins.
    * ``tolerance="<timedelta>"`` — **tolerance-based** dedup: rows whose
      timestamps fall within the given window are treated as the same event
      and collapsed to one representative (first or last, per ``keep``).
      Typical use-case: combining two funding-rate feeds where one source
      lags the other by ~30 s.

    For chunked reading (chunksize > 0) all data is collected from every
    reader first, merged in memory, then re-yielded in chunks of the
    requested size.
    """

    def __init__(
        self,
        readers: list[IReader],
        tolerance: str | None = None,
        keep: str = "last",
    ):
        """
        Args:
            readers:   underlying IReader instances to merge
            tolerance: optional pandas-style timedelta string (e.g. ``"1min"``, ``"30s"``) for near-duplicate grouping; ``None`` means exact dedup
            keep:      which row to retain per duplicate group – ``"last"`` (default, last reader wins) or ``"first"``
        """
        self._readers = readers
        self._tolerance = tolerance
        self._keep = keep
        self._warned_failures: set[tuple[int, str]] = set()

    def _warn_read_failure(self, reader: IReader, dtype: DataType | str, what: str, e: Exception) -> None:
        """
        A failing source silently truncates the merged result to the other sources' rows, so say so -
        once per (source, dtype) to keep repeated reads quiet.
        """
        key = (id(reader), str(dtype))
        msg = f"{reader.__class__.__name__} failed to read {what} ({dtype}), merging other sources only: {e}"
        if key in self._warned_failures:
            logger.debug(msg)
        else:
            self._warned_failures.add(key)
            logger.warning(msg)

    def _get_readers(self, **kwargs) -> list[IReader]:
        """Return readers to use, optionally filtering out rate-limited ones."""
        skip_rate_limited = kwargs.pop("skip_rate_limited", False)
        if skip_rate_limited:
            return [r for r in self._readers if not r.is_rate_limited]
        return self._readers

    def read(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None = None,
        stop: str | None = None,
        chunksize: int = 0,
        **kwargs,
    ) -> Iterator | Any:
        readers = self._get_readers(**kwargs)
        if windows := self._chunk_windows(dtype, start, stop, chunksize):
            return self._read_windows(data_id, dtype, windows, readers, **kwargs)
        if isinstance(data_id, list):
            return self._read_multi(data_id, dtype, start, stop, chunksize, readers=readers, **kwargs)
        return self._read_single(data_id, dtype, start, stop, chunksize, readers=readers, **kwargs)

    @staticmethod
    def _chunk_windows(
        dtype: DataType | str, start: str | None, stop: str | None, chunksize: int
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Windows of `chunksize` intervals for a chunked read of a name(interval) type. No windows for chunksize 0, a type
        without an interval or an open range: those are merged in one go.
        """
        if chunksize <= 0:
            return []
        _, interval = DataType.parse_str(str(dtype))
        if interval is None:
            return []
        return calculate_time_windows_for_chunking(start, stop, interval, chunksize)

    def _read_windows(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        windows: list[tuple[pd.Timestamp, pd.Timestamp]],
        readers: list[IReader],
        **kwargs,
    ) -> Iterator[RawData | RawMultiData]:
        """
        Read every reader one window at a time and merge each window on its own, so memory holds one window of
        all readers. A column seen in an earlier window stays in later ones (null where no source has it). With a
        tolerance, the rows of a group still open at a window's end are merged with the next window, so the
        de-duplication matches a merge of the whole range.
        """
        schema: pa.Schema | None = None
        held: dict[str, pa.RecordBatch] = {}
        dtype_ref: DataType | str = dtype
        found = False

        for i, (w0, w1) in enumerate(windows):
            if isinstance(data_id, list):
                batches_per_id, _, w_dtype = self._collect_multi(data_id, dtype, str(w0), str(w1), readers, **kwargs)
            else:
                batches, _, _, w_dtype = self._collect_single(
                    data_id, dtype, str(w0), str(w1), readers=readers, **kwargs
                )
                batches_per_id = {data_id: batches} if batches else {}
            if batches_per_id:
                dtype_ref = w_dtype

            # - held rows are older than this window's rows, so they go first
            for did, rows in held.items():
                batches_per_id.setdefault(did, []).insert(0, rows)
            if not batches_per_id:
                continue

            # - normalize this window's batches together with the columns of the windows before it
            seen = [pa.RecordBatch.from_pylist([], schema=schema)] if schema is not None else []
            normalized, time_idx = self._normalize_batches(seen + [b for bl in batches_per_id.values() for b in bl])
            schema = normalized[0].schema
            it = iter(normalized[len(seen) :])
            batches_per_id = {did: [next(it) for _ in blist] for did, blist in batches_per_id.items()}

            last = i == len(windows) - 1
            held, raws = {}, []
            for did, blist in batches_per_id.items():
                merged, open_rows = self._merge(blist, time_idx, hold_open_group=not last)
                if open_rows is not None:
                    held[did] = open_rows
                if merged.num_rows > 0:
                    raws.append(RawData.from_record_batch(did, dtype_ref, merged))
            if not raws:
                continue

            found = True
            yield raws[0] if isinstance(data_id, str) else RawMultiData(raws)

        if not found:
            if isinstance(data_id, str):
                raise ValueError(f"No data for '{data_id}' ({dtype}) in any of the {len(self._readers)} readers")
            logger.warning(
                f"No data for ({dtype}) in any of {len(self._readers)} reader(s): {[r.__class__.__name__ for r in self._readers]}"
            )

    def _read_single(
        self,
        data_id: str,
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        chunksize: int,
        readers: list[IReader] | None = None,
        **kwargs,
    ) -> Any:
        batches, time_idx, schema, dtype_ref = self._collect_single(data_id, dtype, start, stop, readers=readers, **kwargs)

        if not batches:
            raise ValueError(f"No data for '{data_id}' ({dtype}) in any of the {len(self._readers)} readers")

        merged = self._merge_batches(batches, time_idx)
        raw = RawData.from_record_batch(data_id, dtype_ref, merged)

        if chunksize == 0:
            return raw

        return self._chunk_iter(raw, chunksize)

    def _collect_single(
        self,
        data_id: str,
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        readers: list[IReader] | None = None,
        **kwargs,
    ) -> tuple[list[pa.RecordBatch], int, pa.Schema | None, DataType | str]:
        batches: list[pa.RecordBatch] = []
        time_idx = 0
        schema: pa.Schema | None = None
        dtype_ref: DataType | str = dtype

        for reader in (readers if readers is not None else self._readers):
            try:
                result = reader.read(data_id, dtype, start, stop, chunksize=0, **kwargs)
                if result is None:
                    continue
                if not isinstance(result, RawData):
                    # - reader returned iterator despite chunksize=0; drain it
                    for chunk in result:
                        if isinstance(chunk, RawData) and len(chunk) > 0:
                            if schema is None:
                                schema = chunk.data.schema
                                time_idx = chunk.index
                                dtype_ref = chunk.dtype
                            batches.append(chunk.data)
                elif len(result) > 0:
                    if schema is None:
                        schema = result.data.schema
                        time_idx = result.index
                        dtype_ref = result.dtype
                    batches.append(result.data)
            except Exception as e:
                self._warn_read_failure(reader, dtype, f"'{data_id}'", e)

        return batches, time_idx, schema, dtype_ref

    def _read_multi(
        self,
        data_ids: list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        chunksize: int,
        readers: list[IReader] | None = None,
        **kwargs,
    ) -> Any:
        batches_per_id, time_idx, dtype_ref = self._collect_multi(data_ids, dtype, start, stop, readers, **kwargs)

        if not batches_per_id:
            # - all readers exhausted with no data — only now it's worth a warning
            logger.warning(
                f"No data for ({dtype}) in any of {len(self._readers)} reader(s): {[r.__class__.__name__ for r in self._readers]}"
            )
            return RawMultiData([])

        # - one schema for every symbol, so a symbol served by a single source still carries the union columns
        all_batches = [b for blist in batches_per_id.values() for b in blist]
        if any(not b.schema.equals(all_batches[0].schema) for b in all_batches[1:]):
            normalized, _ = self._normalize_batches(all_batches)
            it = iter(normalized)
            batches_per_id = {did: [next(it) for _ in blist] for did, blist in batches_per_id.items()}

        merged_raws = [
            RawData.from_record_batch(did, dtype_ref, self._merge_batches(blist, time_idx))
            for did, blist in batches_per_id.items()
        ]
        multi = RawMultiData(merged_raws)

        if chunksize == 0:
            return multi

        # - a type without an interval or an open range is merged in one go: a single chunk
        return iter([multi])

    def _collect_multi(
        self,
        data_ids: list[str],
        dtype: DataType | str,
        start: str | None,
        stop: str | None,
        readers: list[IReader] | None = None,
        **kwargs,
    ) -> tuple[dict[str, list[pa.RecordBatch]], int, DataType | str]:
        batches_per_id: dict[str, list[pa.RecordBatch]] = {}
        time_idx = 0
        schema: pa.Schema | None = None
        dtype_ref: DataType | str = dtype

        for reader in (readers if readers is not None else self._readers):
            try:
                result = reader.read(data_ids, dtype, start, stop, chunksize=0, **kwargs)
                if result is None:
                    continue
                if isinstance(result, RawData):
                    batches_per_id.setdefault(result.data_id, []).append(result.data)
                    if schema is None:
                        schema = result.data.schema
                        time_idx = result.index
                        dtype_ref = result.dtype
                elif isinstance(result, RawMultiData):
                    for raw in result:
                        batches_per_id.setdefault(raw.data_id, []).append(raw.data)
                        if schema is None:
                            schema = raw.data.schema
                            time_idx = raw.index
                            dtype_ref = raw.dtype
            except Exception as e:
                self._warn_read_failure(reader, dtype, "multi data_ids", e)

        return batches_per_id, time_idx, dtype_ref

    # ------------------------------------------------------------------
    # Arrow merge / chunk helpers
    # ------------------------------------------------------------------

    def _normalize_batches(self, batches: list[pa.RecordBatch]) -> tuple[list[pa.RecordBatch], int]:
        """
        Project all batches onto the union of their columns and unify timestamp precision
        to the finest unit seen across all sources (e.g. ``ms`` + ``us`` → ``us``).

        A column some source lacks is null in that source's rows, so the output schema does not
        depend on which sources happen to return rows for the requested window. Column order:
        first batch's columns, then new columns in order of first appearance.

        Column type is the first non-null type seen; if sources disagree on a numeric type
        the column is promoted (any float → ``float64``, all integers → ``int64``).

        Returns ``(normalized_batches, time_idx)`` where ``time_idx`` is the index of
        the timestamp column in the output schema.
        """
        if len(batches) == 1:
            schema = batches[0].schema
            time_idx = next((i for i, f in enumerate(schema) if pa.types.is_timestamp(f.type)), 0)
            return batches, time_idx

        ordered: list[str] = []
        types_seen: dict[str, list[pa.DataType]] = {}
        for b in batches:
            for f in b.schema:
                if f.name not in types_seen:
                    ordered.append(f.name)
                    types_seen[f.name] = []
                if not pa.types.is_null(f.type):
                    types_seen[f.name].append(f.type)

        if not ordered:
            raise ValueError("MultiReader: no columns in any schema — cannot merge")

        # - timestamp column: first timestamp-typed column; finest precision across batches
        _precision_rank = {"s": 0, "ms": 1, "us": 2, "ns": 3}
        ts_name: str | None = None
        ts_unit: str | None = None
        for name in ordered:
            ts_types = [t for t in types_seen[name] if pa.types.is_timestamp(t)]
            if ts_types:
                ts_name = name
                ts_unit = max((t.unit for t in ts_types), key=lambda u: _precision_rank.get(u, 0))
                break
        ts_unit = ts_unit or "ms"

        target_fields = []
        for name in ordered:
            if name == ts_name:
                target_fields.append(pa.field(name, pa.timestamp(ts_unit)))
            else:
                target_fields.append(pa.field(name, self._unified_type(types_seen[name])))
        target_schema = pa.schema(target_fields)

        normalized: list[pa.RecordBatch] = []
        for b in batches:
            arrays = []
            for f in target_schema:
                if f.name in b.schema.names:
                    col = b.column(f.name)
                    if col.type != f.type:
                        col = col.cast(f.type)
                else:
                    col = pa.nulls(b.num_rows, type=f.type)
                arrays.append(col)
            normalized.append(pa.RecordBatch.from_arrays(arrays, schema=target_schema))

        time_idx = ordered.index(ts_name) if ts_name is not None else 0
        return normalized, time_idx

    @staticmethod
    def _unified_type(types: list[pa.DataType]) -> pa.DataType:
        if not types:
            return pa.null()
        first = types[0]
        if all(t == first for t in types):
            return first
        if all(pa.types.is_integer(t) or pa.types.is_floating(t) for t in types):
            return pa.float64() if any(pa.types.is_floating(t) for t in types) else pa.int64()
        return first

    def _merge_batches(self, batches: list[pa.RecordBatch], time_idx: int) -> pa.RecordBatch:
        """
        Concatenate Arrow RecordBatches, sort ascending by the time column at
        ``time_idx``, then deduplicate according to ``self._tolerance`` and
        ``self._keep``:

        * ``tolerance=None`` — exact dedup: the last reader's row wins on an
          identical timestamp.
        * ``tolerance=<str>`` — tolerance-based dedup: timestamps within the
          given window are grouped; ``keep`` controls which row survives.
        """
        if len(batches) == 1:
            return batches[0]
        return self._merge(batches, time_idx)[0]

    def _merge(
        self, batches: list[pa.RecordBatch], time_idx: int, hold_open_group: bool = False
    ) -> tuple[pa.RecordBatch, pa.RecordBatch | None]:
        """
        Sort and de-duplicate like ``_merge_batches``, a single batch included. With ``hold_open_group`` and a
        tolerance, the rows of the last group are returned apart and left out of the merged rows: the next
        window may still extend that group.
        """
        # - unify schemas (column union + timestamp precision) before concatenation
        batches, time_idx = self._normalize_batches(batches)

        # - pa.Table.from_batches() concatenates multiple RecordBatches into one table
        table = pa.Table.from_batches(batches)
        if table.num_rows == 0:
            return batches[0], None

        time_col_name = table.schema.names[time_idx]

        # - stable sort preserves reader order within equal timestamps
        table = table.sort_by(time_col_name)

        times_np = table.column(time_col_name).to_numpy()
        n = len(times_np)

        if self._tolerance is None:
            keep = self._exact_mask(times_np, n)
        else:
            keep = self._tolerance_mask(times_np, n)

        held = None
        if hold_open_group and self._tolerance is not None:
            kept = np.flatnonzero(keep)
            # - a group keeps its first row (keep='first') or its last one, right before the next group starts
            if self._keep == "last":
                group_start = int(kept[-2]) + 1 if len(kept) > 1 else 0
            else:
                group_start = int(kept[-1])
            held = table.slice(group_start).combine_chunks().to_batches()[0]
            keep[group_start:] = False

        deduped = table.take(pa.array(np.where(keep)[0]))

        # - combine_chunks() ensures a single RecordBatch after Arrow slicing
        out = deduped.combine_chunks().to_batches()
        if out:
            return out[0], held
        return pa.RecordBatch.from_pydict({col: [] for col in table.schema.names}, schema=table.schema), held

    def _exact_mask(self, times_np: np.ndarray, n: int) -> np.ndarray:
        """
        Keep mask for exact-timestamp dedup.
        Marks the last occurrence of each unique timestamp as True.
        """
        keep = np.ones(n, dtype=bool)
        if n > 1:
            # - current row is NOT the last of its group when the next row has the same time
            keep[:-1] = times_np[:-1] != times_np[1:]
        return keep

    def _tolerance_mask(self, times_np: np.ndarray, n: int) -> np.ndarray:
        """
        Keep mask for tolerance-based dedup — thin wrapper around the
        Numba-compiled ``_tol_mask_nb`` kernel.

        Timestamps are normalised to contiguous int64 nanoseconds before being
        passed to the kernel so it works for both ``int64`` (ns-epoch) and
        any ``datetime64[*]`` Arrow column.
        """
        # - normalise to int64 nanoseconds; handles both int64 and datetime64[*]
        if np.issubdtype(times_np.dtype, np.datetime64):
            times_ns = np.ascontiguousarray(times_np.astype("datetime64[ns]").view(np.int64))
        else:
            times_ns = np.ascontiguousarray(times_np.astype(np.int64))

        tolerance_ns = to_timedelta(self._tolerance).value
        return _tol_mask_nb(times_ns, tolerance_ns, self._keep == "last")

    def _chunk_iter(self, raw: Any, chunksize: int) -> Iterator:
        """
        Yield slices of a RawData in chunks of chunksize rows.
        """
        from qubx.data.containers import RawData

        total = len(raw)
        for offset in range(0, total, chunksize):
            length = min(chunksize, total - offset)
            yield RawData.from_record_batch(raw.data_id, raw.dtype, raw.data.slice(offset, length))

    # ------------------------------------------------------------------
    # IReader metadata methods
    # ------------------------------------------------------------------

    def get_data_id(self, dtype: DataType | str = DataType.ALL) -> list[str]:
        result: set[str] = set()
        for reader in self._readers:
            try:
                result.update(reader.get_data_id(dtype))
            except Exception:
                pass
        return sorted(result)

    def get_data_types(self, data_id: str) -> list[DataType]:
        result: set[DataType] = set()
        for reader in self._readers:
            try:
                result.update(reader.get_data_types(data_id))
            except Exception:
                pass
        return list(result)

    def get_time_range(self, data_id: str, dtype: DataType | str) -> tuple[np.datetime64 | None, np.datetime64 | None]:
        mins: list = []
        maxes: list = []
        for reader in self._readers:
            try:
                t0, t1 = reader.get_time_range(data_id, dtype)
                if t0 is not None:
                    mins.append(t0)
                if t1 is not None:
                    maxes.append(t1)
            except Exception:
                pass
        return (min(mins) if mins else None, max(maxes) if maxes else None)

    def close(self) -> None:
        for reader in self._readers:
            reader.close()


@storage("multi")
@storage("multistorage")
class MultiStorage(IStorage):
    """
    An IStorage that combines multiple IStorage instances.

    get_reader(exchange, market) returns a MultiReader that merges data from
    every underlying storage supporting that exchange + market combination.
    Readers are cached so repeated calls for the same key return the same object.

    ``tolerance`` and ``keep`` are forwarded to every created MultiReader — see MultiReader for their semantics.
    """

    def __init__(
        self,
        storages: list[str | IStorage],
        tolerance: str | None = None,
        keep: str = "last",
    ):
        from qubx.data.registry import StorageRegistry

        # - resolve string URIs (e.g. "qdb::quantlab") to IStorage instances
        self._storages = [StorageRegistry.get(s) if isinstance(s, str) else s for s in storages]
        self._tolerance = tolerance
        self._keep = keep
        self._reader_cache: dict[tuple[str, str], IReader] = {}

    def get_exchanges(self) -> list[str]:
        result: set[str] = set()
        for s in self._storages:
            try:
                result.update(s.get_exchanges())
            except Exception:
                pass
        return sorted(result)

    def get_market_types(self, exchange: str) -> list[str]:
        result: set[str] = set()
        for s in self._storages:
            try:
                result.update(s.get_market_types(exchange))
            except Exception:
                pass
        return sorted(result)

    def get_reader(self, exchange: str, market: str) -> IReader:
        key = (exchange, market)
        if key in self._reader_cache:
            return self._reader_cache[key]

        readers: list[IReader] = []
        transient = False
        for s in self._storages:
            try:
                readers.append(s.get_reader(exchange, market))
            except RateLimitGateTimeout as e:
                # the venue is throttling us, not telling us this storage lacks the data
                transient = True
                logger.warning(f"{s.__class__.__name__} rate limited for {exchange}:{market}: {e}")
            except Exception as e:
                logger.debug(f"{s.__class__.__name__} has no reader for {exchange}:{market}: {e}")
        if not readers:
            raise ValueError(f"No reader available for {exchange}:{market} in any of the {len(self._storages)} storages")

        reader = MultiReader(readers, tolerance=self._tolerance, keep=self._keep) if len(readers) > 1 else readers[0]
        # caching a set built while a storage was throttled would drop it for the whole run
        if not transient:
            self._reader_cache[key] = reader
        return reader

    def close(self) -> None:
        for reader in self._reader_cache.values():
            reader.close()
        self._reader_cache.clear()
        for s in self._storages:
            try:
                s.close()
            except Exception:
                pass
