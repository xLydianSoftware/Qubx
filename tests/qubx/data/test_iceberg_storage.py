import contextlib
import datetime as dt
import email.utils
import json
import multiprocessing
import os
import queue
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

pytest.importorskip("pyiceberg")

from pyiceberg.catalog.memory import InMemoryCatalog  # noqa: E402
from pyiceberg.catalog.sql import SqlCatalog  # noqa: E402
from pyiceberg.expressions import AlwaysTrue  # noqa: E402
from pyiceberg.io.pyarrow import PyArrowFile, PyArrowFileIO  # noqa: E402
from pyiceberg.manifest import ManifestFile  # noqa: E402
from pyiceberg.table import Table  # noqa: E402
from pyiceberg.transforms import DayTransform, MonthTransform  # noqa: E402
from pyiceberg.types import DoubleType  # noqa: E402

from qubx.core.basics import DataType  # noqa: E402
from qubx.data.containers import RawData, RawMultiData  # noqa: E402
from qubx.data.storages import iceberg  # noqa: E402
from qubx.data.storages.iceberg import (  # noqa: E402
    OHLC_AGGS,
    DiskCache,
    FileBytesCache,
    IcebergConfig,
    IcebergLakeReader,
    IcebergLakeStorage,
    LakeFiles,
    _entry_order,
    _FileEntry,
    _resolve_config,
    _resolve_namespace_prefix,
    _shape,
    aggregate,
    bar_windows,
    decode_table,
)

# - the lake layout, rebuilt with pyiceberg alone
STATS_AGGS = {"buy_volume": "sum", "sell_volume": "sum", "mean_score": "avg"}
STATS_SCHEMA = pa.schema(
    [pa.field("timestamp", pa.timestamp("us"), nullable=False), pa.field("symbol", pa.string(), nullable=False)]
    + [pa.field(c, pa.float64()) for c in STATS_AGGS]
)
QUOTES_SCHEMA = pa.schema(
    [
        pa.field("ts_event", pa.timestamp("us"), nullable=False),
        pa.field("ts_recv", pa.timestamp("us"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("bid_price", pa.float64()),
        pa.field("bid_amount", pa.float64()),
        pa.field("ask_price", pa.float64()),
        pa.field("ask_amount", pa.float64()),
    ]
)


def _create(catalog, identifier, schema, properties, partition=None):
    """`partition` is (column, transform) or (column, None) for identity."""
    if (identifier[0],) not in catalog.list_namespaces():
        catalog.create_namespace(identifier[0])
    table = catalog.create_table(identifier, schema=schema, properties=properties)
    if partition is not None:
        column, transform = partition
        with table.update_spec() as update:
            if transform is None:
                update.add_identity(column)
            else:
                update.add_field(column, transform, f"{column}_{transform}")
    return table


def _feature_props(kernel, interval, kind="feature", rollup_of=None):
    props = {"dvault.kind": kind, "dvault.kernel": kernel, "dvault.interval": interval, "dvault.provider": "vendor"}
    props |= {f"dvault.agg.{c}": op for c, op in STATS_AGGS.items()}
    if rollup_of:
        props["dvault.rollup_of"] = rollup_of
    return props


def _feature_day(day, symbols, minutes=120):
    rows = {n: [] for n in STATS_SCHEMA.names}
    t0 = dt.datetime(day.year, day.month, day.day)
    for s in symbols:
        for m in range(minutes):
            rows["timestamp"].append(t0 + dt.timedelta(minutes=m))
            rows["symbol"].append(s)
            for c in STATS_AGGS:
                rows[c].append(float(m))
    return pa.Table.from_pydict(rows, schema=STATS_SCHEMA)


def _stats_table(catalog, namespace, days_symbols):
    table = _create(
        catalog,
        (namespace, "bar_stats_1m"),
        STATS_SCHEMA,
        _feature_props("bar_stats", "1m"),
        ("timestamp", DayTransform()),
    )
    for day, symbols in days_symbols:
        table.append(_feature_day(day, symbols))
    return table


def _rollup(catalog, namespace, interval):
    base = catalog.load_table((namespace, "bar_stats_1m")).scan().to_arrow()
    rolled = aggregate(base, STATS_AGGS, interval).cast(STATS_SCHEMA)
    table = _create(
        catalog,
        (namespace, f"bar_stats_{interval}"),
        STATS_SCHEMA,
        _feature_props("bar_stats", interval, kind="rollup", rollup_of=f"{namespace}.bar_stats_1m"),
        ("timestamp", MonthTransform()),
    )
    table.append(rolled)


def _quotes(t0, rows, symbol, price):
    stamps = [t0 + dt.timedelta(seconds=i) for i in range(rows)]
    return pa.Table.from_pydict(
        {
            "ts_event": stamps,
            "ts_recv": stamps,
            "symbol": [symbol] * rows,
            "bid_price": [price + i for i in range(rows)],
            "bid_amount": [1.0] * rows,
            "ask_price": [price + i + 0.5 for i in range(rows)],
            "ask_amount": [2.0] * rows,
        },
        schema=QUOTES_SCHEMA,
    )


def _quotes_table(catalog):
    return _create(
        catalog,
        ("binance_perp", "quotes"),
        QUOTES_SCHEMA,
        {"dvault.kind": "raw", "dvault.provider": "vendor"},
        ("symbol", None),
    )


@pytest.fixture(autouse=True)
def disk_cache_dir(tmp_path, monkeypatch):
    """A storage's default disk cache lives in the test's own directory."""
    path = tmp_path / "disk-cache"
    monkeypatch.setattr("qubx.data.storages.iceberg.get_local_data_cache_folder", lambda name="": str(path))
    return path


@pytest.fixture
def catalog(tmp_path):
    return SqlCatalog("test", **{"uri": f"sqlite:///{tmp_path}/cat.db", "warehouse": f"file://{tmp_path}"})


DAYS = (dt.date(2026, 8, 10), dt.date(2026, 8, 11))


@pytest.fixture
def lake(catalog):
    _stats_table(catalog, "binance_perp", [(d, ["BTCUSDT", "ETHUSDT"]) for d in DAYS])
    _quotes_table(catalog).append(_quotes(dt.datetime(2026, 8, 10), 10, "BTCUSDT", 1.0))
    return IcebergLakeStorage.from_catalog(catalog)


QUOTE_FILES = ((dt.datetime(2026, 8, 10), 4000), (dt.datetime(2026, 8, 10, 12), 4000), (dt.datetime(2026, 8, 11), 2000))
QUOTE_SYMBOLS = {"BTCUSDT": 100.0, "ETHUSDT": 200.0}


def _quotes_lake(catalog, order):
    table = _quotes_table(catalog)
    for symbol, price in QUOTE_SYMBOLS.items():
        for i in order:
            t0, rows = QUOTE_FILES[i]
            table.append(_quotes(t0, rows, symbol, price))
    return IcebergLakeStorage.from_catalog(catalog)


@pytest.fixture
def raw_lake(catalog):
    """One quotes table with three data files per symbol, appended in time order."""
    return _quotes_lake(catalog, (0, 1, 2))


@pytest.fixture
def shuffled_raw_lake(catalog):
    """The same three files per symbol, the newest appended first."""
    return _quotes_lake(catalog, (2, 0, 1))


@pytest.fixture
def daily_lake(catalog, lake):
    """The `lake` feature table plus the `_1d` rollup discovery reads."""
    _rollup(catalog, "binance_perp", "1d")
    return IcebergLakeStorage.from_catalog(catalog)


@pytest.fixture
def two_venue_lake(catalog, lake):
    _stats_table(catalog, "bybit_perp", [(dt.date(2026, 8, 10), ["BTCUSDT"])])
    return IcebergLakeStorage.from_catalog(catalog)


@pytest.fixture
def scratch_lake(catalog):
    """A `bar_stats_1m` table under a `scratch__` namespace prefix: the plain reader must not see it."""
    _stats_table(catalog, "scratch__binance_perp", [(dt.date(2026, 8, 10), ["BTCUSDT"])])
    return catalog


def test_decode_feature_and_raw_names():
    f = decode_table(("binance_perp", "bar_stats_1m"), {"dvault.kind": "feature", "dvault.agg.buy_volume": "sum"})
    assert (f.kind, f.provider, f.dtype, f.alias, f.timeframe) == ("feature", "", DataType.RECORD, "bar_stats", "1m")
    assert f.aggs == {"buy_volume": "sum"}
    r = decode_table(("binance_perp", "quotes"), {"dvault.kind": "raw", "dvault.provider": "vendor"})
    assert (r.kind, r.provider, r.dtype, r.alias) == ("raw", "vendor", DataType.QUOTE, None)
    c = decode_table(("binance_perp", "candles_1m"), {"dvault.kind": "feature"})
    assert (c.dtype, c.timeframe) == (DataType.OHLC, "1m")


def test_decode_skips_a_table_without_kind():
    """Every lake table carries dvault.kind; one without it is not the lake's."""
    assert decode_table(("binance_perp", "book_updates"), {}) is None
    assert decode_table(("binance_perp", "bar_stats_1m"), {"dvault.agg.x": "sum"}) is None


def test_decode_reads_a_rollup_as_derived():
    t = decode_table(("binance_perp", "bar_stats_1h"), {"dvault.kind": "rollup", "dvault.rollup_of": "x"})
    assert (t.kind, t.alias, t.timeframe, t.time_column) == ("rollup", "bar_stats", "1h", "timestamp")


def test_decode_skips_scratch_and_ops_and_every_other_arity():
    kind = {"dvault.kind": "feature"}
    assert decode_table(("scratch", "rg20k"), kind) is None
    assert decode_table(("ops", "parity"), kind) is None
    assert decode_table(("binance_perp",), kind) is None
    assert decode_table(("features", "binance", "perp", "bar_stats_1m"), kind) is None
    assert decode_table(("binance", "perp", "trades"), kind) is None


def test_exchanges_and_readers(lake):
    assert lake.get_exchanges() == ["BINANCE.UM"]
    assert lake.get_market_types("BINANCE.UM") == ["SWAP"]
    reader = lake["BINANCE.UM", "SWAP"]
    assert set(reader.get_data_id("bar_stats")) == {"BTCUSDT", "ETHUSDT"}
    assert reader.get_data_id("quotes") == ["BTCUSDT"]


def test_binance_spot_namespace_maps_to_binance_spot(catalog):
    _stats_table(catalog, "binance_perp", [(DAYS[0], ["BTCUSDT"])])
    _stats_table(catalog, "binance_spot", [(DAYS[0], ["BTCUSDT"])])
    lake = IcebergLakeStorage.from_catalog(catalog)
    assert lake.get_exchanges() == ["BINANCE", "BINANCE.UM"]
    assert lake.get_market_types("BINANCE") == ["SPOT"]
    assert lake.get_market_types("BINANCE.UM") == ["SWAP"]
    assert lake["BINANCE", "SPOT"].get_data_id("bar_stats") == ["BTCUSDT"]


def test_get_reader_defers_discovery(lake, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("handing out a reader must not touch the catalog")

    monkeypatch.setattr(SqlCatalog, "list_namespaces", refuse)
    monkeypatch.setattr(SqlCatalog, "load_table", refuse)
    monkeypatch.setattr(Table, "scan", refuse)
    reader = lake["BINANCE.UM", "SWAP"]
    monkeypatch.undo()

    assert set(reader.get_data_id("bar_stats")) == {"BTCUSDT", "ETHUSDT"}
    assert reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").data.num_rows == 120


def test_discovery_runs_once_and_publishes_resolved_last(catalog):
    tables = [
        decode_table(("binance_perp", "bar_stats_1m"), {"dvault.kind": "feature"}),
        decode_table(("binance_perp", "quotes"), {"dvault.kind": "raw"}),
    ]
    calls, published = [], []

    class Spy(IcebergLakeReader):
        def __setattr__(self, name, value):
            if calls:
                published.append(name)
            super().__setattr__(name, value)

    def source():
        calls.append(reader._resolved)
        return tables

    reader = Spy(catalog, "BINANCE.UM", "SWAP", source)
    assert reader.tables == tables
    assert calls == [None]
    assert published == ["_resolved"]
    reader._discover()
    assert reader.tables == tables
    assert len(calls) == 1


def test_read_single_symbol_feature(lake):
    raw = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    assert isinstance(raw, RawData)
    df = raw.to_pd()
    assert len(df) == 120
    assert "symbol" not in df.columns
    assert "buy_volume" in df.columns


def test_read_all_symbols_and_resample(lake):
    multi = lake["BINANCE.UM", "SWAP"].read([], "bar_stats(1h)", "2026-08-10", "2026-08-12")
    assert isinstance(multi, RawMultiData)
    df = multi.to_pd(id_in_index=True)
    assert len(df) == 2 * 2 * 2  # 2 symbols x 2 days x 2 hours of 120 minutes
    assert df.index.get_level_values("symbol").nunique() == 2


def test_resample_applies_the_table_aggregations(lake):
    df = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats(1h)", "2026-08-10", "2026-08-11").to_pd()
    first_hour = df.iloc[0]
    assert first_hour["buy_volume"] == sum(range(60))  # sum
    assert first_hour["mean_score"] == pytest.approx(sum(range(60)) / 60)  # avg


def test_read_raw_quotes_presents_ts_event_as_timestamp_and_keeps_ts_recv(lake):
    df = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "quotes", "2026-08-10", "2026-08-11").to_pd()
    assert len(df) == 10
    assert list(df.columns) == ["ts_recv", "bid_price", "bid_amount", "ask_price", "ask_amount"]
    assert df.index.name == "timestamp"
    assert (df["ts_recv"].to_numpy() == df.index.to_numpy()).all()


def test_time_range(lake):
    s, e = lake["BINANCE.UM", "SWAP"].get_time_range("BTCUSDT", "bar_stats")
    assert str(s)[:10] == "2026-08-10" and str(e)[:10] == "2026-08-11"


def test_time_range_raw_comes_from_file_bounds(lake):
    s, e = lake["BINANCE.UM", "SWAP"].get_time_range("BTCUSDT", "quotes")
    assert (str(s), str(e)) == ("2026-08-10T00:00:00.000000", "2026-08-10T00:00:09.000000")


def test_prefixed_table_hidden_without_the_prefix(scratch_lake):
    assert IcebergLakeStorage.from_catalog(scratch_lake).get_exchanges() == []


def test_prefixed_table_discovered_with_the_prefix(scratch_lake):
    store = IcebergLakeStorage.from_catalog(scratch_lake, namespace_prefix="scratch__")
    assert store.get_exchanges() == ["BINANCE.UM"]
    assert store["BINANCE.UM", "SWAP"].get_data_id("bar_stats") == ["BTCUSDT"]


def test_namespace_prefix_env_fallback_is_honoured(monkeypatch):
    monkeypatch.setattr("qubx.data.storages.iceberg._qubx_account", lambda account: {})
    monkeypatch.setenv("DVAULT_ICEBERG_NAMESPACE_PREFIX", "scratch__")
    assert _resolve_namespace_prefix("r2", "") == "scratch__"


def test_namespace_prefix_explicit_arg_wins_over_env(monkeypatch):
    monkeypatch.setattr("qubx.data.storages.iceberg._qubx_account", lambda account: {})
    monkeypatch.setenv("DVAULT_ICEBERG_NAMESPACE_PREFIX", "scratch__")
    assert _resolve_namespace_prefix("r2", "explicit__") == "explicit__"


def test_namespace_prefix_defaults_to_empty_with_nothing_configured(monkeypatch):
    monkeypatch.setattr("qubx.data.storages.iceberg._qubx_account", lambda account: {})
    monkeypatch.delenv("DVAULT_ICEBERG_NAMESPACE_PREFIX", raising=False)
    assert _resolve_namespace_prefix("r2", "") == ""


def test_from_catalog_honours_the_env_var_when_the_kwarg_is_omitted(scratch_lake, monkeypatch):
    monkeypatch.setenv("DVAULT_ICEBERG_NAMESPACE_PREFIX", "scratch__")
    assert IcebergLakeStorage.from_catalog(scratch_lake).get_exchanges() == ["BINANCE.UM"]


def test_from_catalog_explicit_kwarg_overrides_the_env_var(scratch_lake, monkeypatch):
    monkeypatch.setenv("DVAULT_ICEBERG_NAMESPACE_PREFIX", "scratch__")
    assert IcebergLakeStorage.from_catalog(scratch_lake, namespace_prefix="").get_exchanges() == []


def test_chunked_read_yields_one_block_per_window(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    chunks = list(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-10T04:00", chunksize=60))
    assert [len(c) for c in chunks] == [60, 60, 0, 0]


def _count_loads(reader, monkeypatch):
    loads = []
    load = reader._files.catalog.load_table
    monkeypatch.setattr(
        reader._files.catalog,
        "load_table",
        lambda identifier, *a, **k: loads.append(tuple(identifier)) or load(identifier, *a, **k),
    )
    return loads


def test_repeated_reads_load_the_table_once(lake, monkeypatch):
    reader = lake["BINANCE.UM", "SWAP"]
    reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    loads = _count_loads(reader, monkeypatch)
    for _ in range(5):
        reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
        list(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-10T04:00", chunksize=60))
    assert loads.count(("binance_perp", "bar_stats_1m")) == 0


def test_a_table_older_than_the_ttl_is_loaded_again(lake, monkeypatch):
    reader = lake["BINANCE.UM", "SWAP"]
    reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    monkeypatch.setattr(lake._files, "TABLE_TTL_SECONDS", 0.0)
    loads = _count_loads(reader, monkeypatch)
    for _ in range(3):
        reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    assert loads.count(("binance_perp", "bar_stats_1m")) == 3


def test_chunked_raw_read_walks_the_files_in_time_order(raw_lake):
    reader = raw_lake["BINANCE.UM", "SWAP"]
    chunks = list(reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=4000))
    assert [len(c) for c in chunks] == [4000, 4000, 2000]
    whole = reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12")
    pd.testing.assert_frame_equal(pd.concat([c.to_pd() for c in chunks]), whole.to_pd())


def test_chunked_raw_read_orders_files_the_writer_appended_out_of_order(shuffled_raw_lake):
    reader = shuffled_raw_lake["BINANCE.UM", "SWAP"]
    chunks = list(reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=4000))
    frame = pd.concat([c.to_pd() for c in chunks])
    assert frame.index.is_monotonic_increasing
    whole = reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12")
    pd.testing.assert_frame_equal(frame, whole.to_pd().sort_index())


def test_entry_order_keys_on_the_lower_bound_and_sorts_a_missing_one_last():
    micros = int(dt.datetime(2026, 8, 10, tzinfo=dt.UTC).timestamp() * 1_000_000)
    early = _FileEntry(SimpleNamespace(), micros, None, None, None)
    late = _FileEntry(SimpleNamespace(), micros + 1, None, None, None)
    unbounded = _FileEntry(SimpleNamespace(), None, None, None, None)
    assert _entry_order(early) == (0, micros)
    assert _entry_order(unbounded) == (1, 0)
    assert sorted([unbounded, late, early], key=_entry_order) == [early, late, unbounded]


@pytest.fixture
def grouped_raw_lake(catalog):
    """The `raw_lake` files of BTCUSDT, written in 1000-row groups."""
    props = {"dvault.kind": "raw", "dvault.provider": "vendor", "write.parquet.row-group-limit": "1000"}
    table = _create(catalog, ("binance_perp", "quotes"), QUOTES_SCHEMA, props, ("symbol", None))
    for t0, rows in QUOTE_FILES:
        table.append(_quotes(t0, rows, "BTCUSDT", 100.0))
    return IcebergLakeStorage.from_catalog(catalog)


def test_a_chunked_raw_read_holds_one_row_group_at_a_time(grouped_raw_lake, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a chunked raw read must not read a whole file at once")

    reads: list[int] = []
    read_groups = LakeFiles._read_groups

    def spy(self, *args):
        data = read_groups(self, *args)
        reads.append(data.num_rows)
        return data

    monkeypatch.setattr(LakeFiles, "read_file", refuse)
    monkeypatch.setattr(LakeFiles, "_read_groups", spy)
    chunks = grouped_raw_lake["BINANCE.UM", "SWAP"].read(
        "BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=1500
    )
    first = next(chunks)
    assert len(first) == 1500 and reads == [1000, 1000]
    assert [len(c) for c in chunks] == [1500] * 5 + [1000]
    assert reads == [1000] * 10


def test_chunked_raw_read_of_several_symbols_yields_multi_data(raw_lake):
    reader = raw_lake["BINANCE.UM", "SWAP"]
    chunks = list(reader.read(["BTCUSDT", "ETHUSDT"], "quotes", "2026-08-10", "2026-08-12", chunksize=6000))
    assert all(isinstance(c, RawMultiData) for c in chunks)
    assert [sum(len(r) for r in c) for c in chunks] == [6000, 6000, 6000, 2000]
    assert {s for c in chunks for s in c.raws} == set(QUOTE_SYMBOLS)


def test_chunked_raw_read_of_an_empty_range_yields_nothing(raw_lake):
    assert (
        list(raw_lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "quotes", "2026-09-01", "2026-09-02", chunksize=4000)) == []
    )


def test_rollup_table_answers_the_coarse_request(catalog, lake):
    _rollup(catalog, "binance_perp", "1h")
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    assert set(reader.get_data_types("BTCUSDT")) == {"bar_stats(1m)", "quote"}
    multi = reader.read([], "bar_stats(1h)", "2026-08-10", "2026-08-12")
    assert {s: len(r) for s, r in multi.raws.items()} == {"BTCUSDT": 4, "ETHUSDT": 4}


@pytest.mark.parametrize("timeframe", ["7m", "100m", "2d"])
def test_a_timeframe_that_does_not_divide_a_day_is_rejected(lake, timeframe):
    with pytest.raises(ValueError, match=timeframe):
        lake["BINANCE.UM", "SWAP"].read("BTCUSDT", f"bar_stats({timeframe})", "2026-08-10", "2026-08-11")


@pytest.mark.parametrize(
    "timeframe, minutes, bars_per_day",
    [("5m", 5, 24), ("15Min", 15, 8), ("30m", 30, 4), ("4h", 240, 1), ("1440Min", 1440, 1)],
)
def test_any_timeframe_that_divides_a_day_is_resampled_from_the_minutes(lake, timeframe, minutes, bars_per_day):
    df = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", f"bar_stats({timeframe})", "2026-08-10", "2026-08-12").to_pd()
    assert len(df) == 2 * bars_per_day
    step = pd.Timedelta(minutes=minutes)
    assert all(t == t.floor("D") + ((t - t.floor("D")) // step) * step for t in df.index)
    n = min(minutes, 120)
    assert df["buy_volume"].iloc[0] == sum(range(n))
    assert df["mean_score"].iloc[0] == pytest.approx(sum(range(n)) / n)


def test_a_whole_day_in_minutes_answers_from_the_daily_rollup(daily_lake, monkeypatch):
    reader = daily_lake["BINANCE.UM", "SWAP"]
    monkeypatch.setattr("qubx.data.storages.iceberg.aggregate", lambda *a: pytest.fail("resampled"))
    df = reader.read("BTCUSDT", "bar_stats(1440Min)", "2026-08-10", "2026-08-12").to_pd()
    assert df["buy_volume"].tolist() == [sum(range(120))] * 2


def test_aggregate_skips_a_nan_minute_in_sum_avg_min_max_and_keeps_it_in_first_last():
    t0 = dt.datetime(2026, 8, 10)
    nan = float("nan")
    data = pa.table(
        {
            "timestamp": pa.array([t0 + dt.timedelta(minutes=m) for m in range(3)], pa.timestamp("us")),
            "symbol": ["BTCUSDT"] * 3,
            **{c: pa.array([nan, 2.0, nan]) for c in ("s", "a", "lo", "hi", "f", "l")},
        }
    )
    aggs = {"s": "sum", "a": "avg", "lo": "min", "hi": "max", "f": "first", "l": "last"}
    row = aggregate(data, aggs, "5m").to_pylist()[0]
    assert (row["s"], row["a"], row["lo"], row["hi"]) == (2.0, 2.0, 2.0, 2.0)
    assert np.isnan(row["f"]) and np.isnan(row["l"])


def test_aggregate_keeps_each_columns_type():
    t0 = dt.datetime(2026, 8, 10)
    data = pa.table(
        {
            "timestamp": pa.array([t0 + dt.timedelta(minutes=m) for m in range(4)], pa.timestamp("us")),
            "symbol": ["BTCUSDT"] * 4,
            "volume": pa.array([1.5] * 4, pa.float32()),
            "count": pa.array([3] * 4, pa.int32()),
            "twap": pa.array([1.0, 2.0, 3.0, 4.0], pa.float64()),
        }
    )
    out = aggregate(data, {"volume": "sum", "count": "sum", "twap": "avg"}, "1h")
    assert out.schema.equals(data.schema)
    assert out.to_pylist() == [{"timestamp": t0, "symbol": "BTCUSDT", "volume": 6.0, "count": 12, "twap": 2.5}]


def test_aggregate_with_no_column_gives_the_bar_stamps():
    t0 = dt.datetime(2026, 8, 10)
    stamps = pa.array([t0 + dt.timedelta(minutes=m) for m in (0, 3, 7)], pa.timestamp("us"))
    out = aggregate(pa.table({"timestamp": stamps, "symbol": ["BTCUSDT"] * 3}), {}, "5m")
    assert out.column("timestamp").to_pylist() == [t0, t0 + dt.timedelta(minutes=5)]


@pytest.mark.parametrize("timeframe", ["0m", "30s", "7m", "25h", "nope"])
def test_aggregate_refuses_a_timeframe_that_does_not_divide_a_day(timeframe):
    data = pa.table({"timestamp": pa.array([], pa.timestamp("us")), "symbol": pa.array([], pa.string())})
    with pytest.raises(ValueError, match="divides a day"):
        aggregate(data, {}, timeframe)


def test_schema_is_the_read_columns_without_symbol(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    for dtype in ("bar_stats", "bar_stats(1m)", "bar_stats(4h)"):
        schema = reader.schema(dtype)
        assert schema.names == ["timestamp", *STATS_AGGS]
        assert schema.types == [pa.timestamp("us"), *[pa.float64()] * len(STATS_AGGS)]
        got = reader.read("BTCUSDT", dtype, "2026-08-10", "2026-08-11")
        assert pa.Table.from_batches([got.data]).schema.equals(schema), dtype


def test_schema_of_a_raw_table_presents_ts_event_as_timestamp(lake):
    assert lake["BINANCE.UM", "SWAP"].schema("quote").names == [
        "timestamp",
        "ts_recv",
        "bid_price",
        "bid_amount",
        "ask_price",
        "ask_amount",
    ]


def test_answers_names_what_a_read_resolves(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    assert reader.answers("bar_stats(1m)") and reader.answers("bar_stats(4h)") and reader.answers("quote")
    assert not reader.answers("bar_stats(7m)") and not reader.answers("trade_flow(1m)")


def test_aggregations_are_the_tables_policy_for_every_timeframe(daily_lake):
    reader = daily_lake["BINANCE.UM", "SWAP"]
    for dtype in ("bar_stats(1m)", "bar_stats(5m)", "bar_stats(1d)"):
        assert reader.aggregations(dtype) == STATS_AGGS


def test_read_venues_concatenates_in_the_given_order(two_venue_lake):
    df = two_venue_lake.read_venues(
        ["bybit.f", "BINANCE.UM"], "SWAP", "BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11"
    )
    assert list(df.columns)[0] == "venue"
    assert list(df["venue"].unique()) == ["BYBIT.F", "BINANCE.UM"]
    assert len(df) == 120 + 120


def test_read_venues_over_all_symbols_keeps_the_symbol_index(two_venue_lake):
    df = two_venue_lake.read_venues(["BINANCE.UM", "BYBIT.F"], "SWAP", [], "bar_stats", "2026-08-10", "2026-08-11")
    assert list(df.index.names) == ["timestamp", "symbol"]
    assert df.groupby("venue").size().to_dict() == {"BINANCE.UM": 240, "BYBIT.F": 120}


def test_read_venues_skips_a_venue_with_no_rows(two_venue_lake):
    df = two_venue_lake.read_venues(
        ["BINANCE.UM", "BYBIT.F"], "SWAP", "ETHUSDT", "bar_stats", "2026-08-10", "2026-08-11"
    )
    assert list(df["venue"].unique()) == ["BINANCE.UM"]
    assert len(df) == 120


def test_read_venues_with_no_rows_anywhere_is_an_empty_frame(two_venue_lake):
    df = two_venue_lake.read_venues(
        ["BINANCE.UM", "BYBIT.F"], "SWAP", "SOLUSDT", "bar_stats", "2026-08-10", "2026-08-11"
    )
    assert df.empty
    assert list(df.columns) == ["venue"]


def _scan_spy(monkeypatch) -> list[tuple[str, ...]]:
    seen: list[tuple[str, ...]] = []
    original = IcebergLakeReader._read

    def record(self, identifier, *args, **kwargs):
        seen.append(tuple(identifier))
        return original(self, identifier, *args, **kwargs)

    monkeypatch.setattr(IcebergLakeReader, "_read", record)
    return seen


def test_feature_discovery_comes_from_the_daily_rollup(daily_lake):
    reader = daily_lake["BINANCE.UM", "SWAP"]
    assert reader.get_data_id("bar_stats") == ["BTCUSDT", "ETHUSDT"]
    s, e = reader.get_time_range("BTCUSDT", "bar_stats")
    assert (str(s), str(e)) == ("2026-08-10T00:00:00.000000", "2026-08-11T23:59:00.000000")


def test_coarse_requests_discover_through_the_same_daily_rollup(daily_lake, monkeypatch):
    reader = daily_lake["BINANCE.UM", "SWAP"]
    expected = reader.get_time_range("BTCUSDT", "bar_stats")
    seen = _scan_spy(monkeypatch)
    for request in ("bar_stats(1h)", "bar_stats(1d)"):
        assert reader.get_data_id(request) == ["BTCUSDT", "ETHUSDT"]
        assert reader.get_time_range("ETHUSDT", request) == expected
    assert seen == []


def test_feature_discovery_never_scans_the_minute_table(daily_lake, monkeypatch):
    reader = daily_lake["BINANCE.UM", "SWAP"]
    seen = _scan_spy(monkeypatch)
    assert reader.get_data_id("bar_stats") == ["BTCUSDT", "ETHUSDT"]
    reader.get_time_range("BTCUSDT", "bar_stats")
    reader.get_time_range("ETHUSDT", "bar_stats")
    assert set(reader.get_data_types("BTCUSDT")) == {"bar_stats(1m)", "quote"}
    assert seen == [("binance_perp", "bar_stats_1d")]


def test_a_symbol_absent_from_the_daily_rollup_is_an_error(daily_lake):
    with pytest.raises(ValueError, match="bar_stats_1d has no data for SOLUSDT"):
        daily_lake["BINANCE.UM", "SWAP"].get_time_range("SOLUSDT", "bar_stats")


def test_feature_discovery_falls_back_to_a_data_scan_without_a_daily_rollup(lake, monkeypatch):
    reader = lake["BINANCE.UM", "SWAP"]
    seen = _scan_spy(monkeypatch)
    assert reader.get_data_id("bar_stats") == ["BTCUSDT", "ETHUSDT"]
    s, e = reader.get_time_range("BTCUSDT", "bar_stats")
    assert (str(s), str(e)) == ("2026-08-10T00:00:00.000000", "2026-08-11T01:59:00.000000")
    assert seen == [("binance_perp", "bar_stats_1m")] * 2


def test_columns_project_a_direct_read(lake):
    df = (
        lake["BINANCE.UM", "SWAP"]
        .read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11", columns=["buy_volume"])
        .to_pd()
    )
    assert list(df.columns) == ["buy_volume"]
    assert len(df) == 120


def test_columns_project_a_rollup_read(catalog, lake):
    _rollup(catalog, "binance_perp", "1d")
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    df = reader.read("BTCUSDT", "bar_stats(1d)", "2026-08-10", "2026-08-12", columns=["mean_score"]).to_pd()
    assert list(df.columns) == ["mean_score"]
    assert len(df) == 2


def test_columns_project_a_resample_and_aggregate_only_what_was_read(lake):
    df = (
        lake["BINANCE.UM", "SWAP"]
        .read([], "bar_stats(1h)", "2026-08-10", "2026-08-12", columns=["sell_volume"])
        .to_pd(id_in_index=True)
    )
    assert list(df.columns) == ["sell_volume"]
    assert len(df) == 8


def test_columns_project_a_streamed_raw_read(raw_lake):
    chunks = list(
        raw_lake["BINANCE.UM", "SWAP"].read(
            "BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=4000, columns=["bid_price"]
        )
    )
    frames = [c.to_pd() for c in chunks]
    assert all(list(f.columns) == ["bid_price"] for f in frames)
    assert pd.concat(frames).index.is_monotonic_increasing
    assert [len(f) for f in frames] == [4000, 4000, 2000]


def test_a_single_column_name_projects_like_a_one_item_list(lake):
    df = (
        lake["BINANCE.UM", "SWAP"]
        .read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11", columns="buy_volume")
        .to_pd()
    )
    assert list(df.columns) == ["buy_volume"]
    assert len(df) == 120


def test_an_unknown_column_is_named_in_the_error(lake):
    with pytest.raises(ValueError, match=r"binance_perp.bar_stats_1m has no column\(s\) \['nope'\]"):
        lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11", columns=["nope"])


def test_no_columns_argument_reads_every_data_column(lake):
    df = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").to_pd()
    assert list(df.columns) == list(STATS_AGGS)


FUNDAMENTAL_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("asset", pa.string()),
        pa.field("metric", pa.string()),
        pa.field("value", pa.float64()),
    ]
)


@pytest.fixture
def coingecko_lake(catalog):
    _fundamental_table(catalog)
    return IcebergLakeStorage.from_catalog(catalog)


def _fundamental_table(catalog):
    table = _create(
        catalog,
        ("global_crypto", "fundamental"),
        FUNDAMENTAL_SCHEMA,
        {"dvault.kind": "event", "dvault.kernel": "fundamental", "dvault.provider": "coingecko"},
        ("timestamp", MonthTransform()),
    )
    rows = {n: [] for n in FUNDAMENTAL_SCHEMA.names}
    for day in (dt.datetime(2026, 7, 31), dt.datetime(2026, 8, 1)):
        for asset, cap in (("BTC", 1.5e12), ("ETH", 4.0e11)):
            for metric, value in (("market_cap", cap), ("price", cap / 1e7), ("total_volume", cap / 50)):
                rows["timestamp"].append(day)
                rows["symbol"].append(asset)
                rows["asset"].append(asset)
                rows["metric"].append(metric)
                rows["value"].append(value)
    table.append(pa.Table.from_pydict(rows, schema=FUNDAMENTAL_SCHEMA))
    return table


def test_coingecko_is_addressed_like_the_questdb_storage_addresses_it(coingecko_lake):
    assert coingecko_lake.get_exchanges() == ["COINGECKO"]
    assert coingecko_lake.get_market_types("COINGECKO") == ["FUNDAMENTAL"]


def test_fundamental_request_resolves_through_the_data_type(coingecko_lake):
    reader = coingecko_lake["COINGECKO", "FUNDAMENTAL"]
    assert reader.get_data_id("fundamental") == ["BTC", "ETH"]
    multi = reader.read(["BTC", "ETH"], "fundamental", "2026-07-31", "2026-08-02", columns=["metric", "value"])
    df = multi.to_pd(id_in_index=True)
    assert list(df.columns) == ["metric", "value"]
    caps = df[df["metric"] == "market_cap"]["value"]
    assert len(caps) == 4
    assert caps.xs("BTC", level="symbol").iloc[0] == 1.5e12


def test_fundamental_time_range_crosses_a_month_partition(coingecko_lake):
    s, e = coingecko_lake["COINGECKO", "FUNDAMENTAL"].get_time_range("ETH", "fundamental")
    assert (str(s)[:10], str(e)[:10]) == ("2026-07-31", "2026-08-01")


# - `coingecko.market_chart` as the lake writes it: one row per (coin id, UTC day)
MARKET_CHART_SCHEMA = pa.schema(
    [
        pa.field("ts_event", pa.timestamp("us"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("coin_symbol", pa.string()),
        pa.field("coin_name", pa.string()),
        pa.field("price", pa.float64()),
        pa.field("market_cap", pa.float64()),
        pa.field("total_volume", pa.float64()),
    ]
)
MARKET_CHART_COINS = {"bitcoin": ("btc", "Bitcoin", 1.5e12), "ethereum": ("eth", "Ethereum", 4.0e11), "solana": ("sol", "Solana", 8.0e10)}  # fmt: skip


def _market_chart_table(catalog):
    table = _create(
        catalog,
        ("coingecko", "market_chart"),
        MARKET_CHART_SCHEMA,
        {"dvault.kind": "raw", "dvault.provider": "coingecko"},
        ("ts_event", MonthTransform()),
    )
    rows = []
    for day, scale in ((dt.datetime(2026, 7, 31), 1.0), (dt.datetime(2026, 8, 1), 2.0)):
        for coin, (coin_symbol, coin_name, cap) in MARKET_CHART_COINS.items():
            values = (day, coin, coin_symbol, coin_name, cap * scale / 1e7, cap * scale, cap * scale / 50)
            rows.append(dict(zip(MARKET_CHART_SCHEMA.names, values)))
    table.append(pa.Table.from_pylist(rows, schema=MARKET_CHART_SCHEMA))


@pytest.fixture
def market_lake(catalog):
    _fundamental_table(catalog)
    _market_chart_table(catalog)
    return IcebergLakeStorage.from_catalog(catalog)


def test_the_coingecko_namespace_is_the_market_venue_beside_fundamental(market_lake):
    assert market_lake.get_exchanges() == ["COINGECKO"]
    assert market_lake.get_market_types("COINGECKO") == ["FUNDAMENTAL", "MARKET"]
    assert market_lake["COINGECKO", "FUNDAMENTAL"].get_data_id("fundamental") == ["BTC", "ETH"]
    assert market_lake["COINGECKO", "MARKET"].get_data_id("market_chart") == ["bitcoin", "ethereum", "solana"]


def test_market_chart_reads_the_named_coins(market_lake):
    reader = market_lake["COINGECKO", "MARKET"]
    df = reader.read(["bitcoin", "ethereum"], "market_chart", "2026-07-31", "2026-08-02").to_pd(id_in_index=True)
    assert df.index.names == ["timestamp", "symbol"]
    assert {"price", "market_cap", "total_volume"} <= set(df.columns)
    assert sorted(set(df.index.get_level_values("symbol"))) == ["bitcoin", "ethereum"]
    assert len(df) == 4
    btc = df.xs("bitcoin", level="symbol")
    assert [str(t)[:10] for t in btc.index] == ["2026-07-31", "2026-08-01"]
    assert btc["market_cap"].tolist() == [1.5e12, 3.0e12]
    assert btc["total_volume"].tolist() == [3.0e10, 6.0e10]
    assert df.xs("ethereum", level="symbol")["price"].tolist() == [4.0e4, 8.0e4]


def test_market_chart_reads_the_market_columns_alone(market_lake):
    reader = market_lake["COINGECKO", "MARKET"]
    columns = ["price", "market_cap", "total_volume"]
    data = reader.read(["bitcoin", "ethereum"], "market_chart", "2026-08-01", "2026-08-02", columns=columns)
    df = data.to_pd(id_in_index=True)
    assert list(df.columns) == columns
    assert sorted(df.index.get_level_values("symbol")) == ["bitcoin", "ethereum"]


def test_two_tables_answering_one_request_are_refused(catalog):
    props = {"dvault.kind": "feature", "dvault.kernel": "spread", "dvault.interval": "1m"}
    spread_schema = pa.schema(
        [
            pa.field("timestamp", pa.timestamp("us"), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("spread", pa.float64()),
        ]
    )
    _create(catalog, ("binance_perp", "spread"), spread_schema, props)
    _create(catalog, ("binance_perp", "spread_1m"), spread_schema, props)
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    with pytest.raises(ValueError, match=r"both answer spread\(1m\)"):
        reader.get_data_id("spread")


def test_exchanges_come_from_namespace_names_without_loading_tables(lake, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("listing exchanges must not load tables")

    monkeypatch.setattr(SqlCatalog, "load_table", refuse)
    assert lake.get_exchanges() == ["BINANCE.UM"]
    assert lake.get_market_types("binance.um") == ["SWAP"]


def test_an_empty_lake_namespace_is_not_an_exchange(catalog):
    catalog.create_namespace("okx_perp")
    assert IcebergLakeStorage.from_catalog(catalog).get_exchanges() == []


def test_a_reader_loads_only_its_own_namespace(two_venue_lake, monkeypatch):
    loaded: list[tuple[str, ...]] = []
    original = SqlCatalog.load_table

    def spy(self, identifier):
        loaded.append(tuple(identifier))
        return original(self, identifier)

    monkeypatch.setattr(SqlCatalog, "load_table", spy)
    assert two_venue_lake["BYBIT.F", "SWAP"].get_data_id("bar_stats") == ["BTCUSDT"]
    assert loaded and {i[0] for i in loaded} == {"bybit_perp"}


def test_discovery_loads_a_namespace_concurrently(lake, monkeypatch):
    """binance_perp holds two tables; a barrier of two passes only if both loads are in flight at once."""
    barrier = threading.Barrier(2, timeout=5)
    original = SqlCatalog.load_table
    in_discovery = {"on": True}

    def gated(self, identifier):
        if in_discovery["on"]:
            barrier.wait()
        return original(self, identifier)

    monkeypatch.setattr(SqlCatalog, "load_table", gated)
    tables = lake._tables_for("BINANCE.UM", "SWAP")
    in_discovery["on"] = False
    assert {t.identifier[1] for t in tables} == {"bar_stats_1m", "quotes"}


def test_loads_of_different_tables_overlap(lake, monkeypatch):
    """A catalog whose load passes only once two are in flight: loads that wait for each other never finish."""
    barrier = threading.Barrier(2, timeout=5)
    original = SqlCatalog.load_table

    def slow(self, identifier):
        barrier.wait()
        return original(self, identifier)

    monkeypatch.setattr(SqlCatalog, "load_table", slow)
    reader = lake["BINANCE.UM", "SWAP"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        stats = pool.submit(reader.read, "BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
        quotes = pool.submit(reader.read, "BTCUSDT", "quote", "2026-08-10", "2026-08-11")
        assert (len(stats.result()), len(quotes.result())) == (120, 10)


def test_a_table_two_threads_ask_for_first_is_loaded_and_decoded_once(lake, monkeypatch):
    loaded, decoded = [], []
    load, decode = SqlCatalog.load_table, iceberg.decode_table

    def slow(self, identifier):
        loaded.append(tuple(identifier))
        time.sleep(0.3)
        return load(self, identifier)

    def counted(identifier, *args, **kwargs):
        decoded.append(identifier)
        return decode(identifier, *args, **kwargs)

    monkeypatch.setattr(SqlCatalog, "load_table", slow)
    monkeypatch.setattr(iceberg, "decode_table", counted)
    reader, start = lake["BINANCE.UM", "SWAP"], threading.Barrier(2, timeout=5)

    def read():
        start.wait()
        return reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").to_pd()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [f.result() for f in [pool.submit(read), pool.submit(read)]]
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 120
    assert loaded == decoded == [("binance_perp", "bar_stats_1m")]


def test_a_namespace_without_lake_tables_raises(catalog):
    _create(catalog, ("okx_perp", "bar_stats_1m"), STATS_SCHEMA, {"dvault.agg.buy_volume": "sum"})
    reader = IcebergLakeStorage.from_catalog(catalog)["OKX.F", "SWAP"]
    with pytest.raises(ValueError, match="no lake tables for exchange 'OKX.F' and market type 'SWAP'"):
        reader.get_data_id("bar_stats")


def _load_spy(monkeypatch) -> list[tuple[str, ...]]:
    loaded: list[tuple[str, ...]] = []
    original = SqlCatalog.load_table

    def spy(self, identifier):
        loaded.append(tuple(identifier))
        return original(self, identifier)

    monkeypatch.setattr(SqlCatalog, "load_table", spy)
    return loaded


def test_a_read_loads_only_the_table_it_reads(daily_lake, monkeypatch):
    loaded = _load_spy(monkeypatch)
    reader = daily_lake["BINANCE.UM", "SWAP"]
    df = reader.read("BTCUSDT", "bar_stats(1d)", "2026-08-10", "2026-08-12", columns=["buy_volume"]).to_pd()
    assert len(df) == 2
    assert set(loaded) == {("binance_perp", "bar_stats_1d")}


def test_a_minute_read_never_touches_rollups_or_raw_tables(daily_lake, monkeypatch):
    loaded = _load_spy(monkeypatch)
    daily_lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    assert set(loaded) == {("binance_perp", "bar_stats_1m")}


def test_a_data_type_request_resolves_through_its_stem_alias(lake, monkeypatch):
    loaded = _load_spy(monkeypatch)
    df = lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "quote", "2026-08-10", "2026-08-11").to_pd()
    assert len(df) == 10
    assert set(loaded) == {("binance_perp", "quotes")}


def test_fundamental_loads_one_table(coingecko_lake, monkeypatch):
    loaded = _load_spy(monkeypatch)
    coingecko_lake["COINGECKO", "FUNDAMENTAL"].read(
        ["BTC"], "fundamental", "2026-07-31", "2026-08-02", columns=["value"]
    )
    assert set(loaded) == {("global_crypto", "fundamental")}


def test_a_bare_and_a_suffixed_table_with_one_timeframe_still_clash(catalog):
    props = {"dvault.kind": "feature", "dvault.kernel": "spread", "dvault.interval": "1m"}
    spread_schema = pa.schema(
        [
            pa.field("timestamp", pa.timestamp("us"), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("spread", pa.float64()),
        ]
    )
    _create(catalog, ("binance_perp", "spread"), spread_schema, props)
    _create(catalog, ("binance_perp", "spread_1m"), spread_schema, props)
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    with pytest.raises(ValueError, match=r"both answer spread\(1m\)"):
        reader.read("BTCUSDT", "spread(1m)", "2026-08-10", "2026-08-11")


def test_two_stems_answering_one_alias_request_clash(catalog):
    schema = pa.schema(
        [
            pa.field("timestamp", pa.timestamp("us"), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("close", pa.float64()),
        ]
    )
    for name in ("candles_1m", "ohlc_1m"):
        _create(catalog, ("binance_perp", name), schema, {"dvault.kind": "feature", "dvault.interval": "1m"})
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    with pytest.raises(ValueError, match=r"both answer"):
        reader.read("BTCUSDT", "ohlc(1m)", "2026-08-10", "2026-08-11")


def test_a_raw_table_never_borrows_a_same_stem_feature_familys_rollups(catalog, lake):
    """Raw quotes hold BTCUSDT on 2026-08-10; the `quotes` kernel family holds both symbols on 2026-07-01 only."""
    _create(catalog, ("binance_perp", "quotes_1m"), STATS_SCHEMA, _feature_props("quotes", "1m"))
    rollup = _create(
        catalog,
        ("binance_perp", "quotes_1d"),
        STATS_SCHEMA,
        _feature_props("quotes", "1d", kind="rollup", rollup_of="binance_perp.quotes_1m"),
    )
    rollup.append(_feature_day(dt.date(2026, 7, 1), ["BTCUSDT", "ETHUSDT"], minutes=1))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    assert reader.get_data_id("quote") == ["BTCUSDT"]
    s, e = reader.get_time_range("BTCUSDT", "quote")
    assert (str(s), str(e)) == ("2026-08-10T00:00:00.000000", "2026-08-10T00:00:09.000000")


def test_a_resample_inside_one_rollup_interval_aggregates_the_base_table(catalog, lake):
    """With `_1m` and `_1h` present and no `_1d`, half an hour of minutes sums to 0..29, the 00:00 hour to 0..59."""
    _rollup(catalog, "binance_perp", "1h")
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    df = reader.read("BTCUSDT", "bar_stats(1d)", "2026-08-10", "2026-08-10T00:30", columns=["buy_volume"])
    assert df.to_pd()["buy_volume"].tolist() == [sum(range(30))]


def test_a_read_after_enumeration_loads_nothing_again(lake, monkeypatch):
    """The storage's enumeration load is the one the reader reads with."""
    reader = lake["BINANCE.UM", "SWAP"]
    reader.tables
    loaded = _load_spy(monkeypatch)
    reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    assert loaded == []


def test_table_names_refill_after_a_concurrent_close(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    lake._lake_namespaces()
    lake._names.clear()
    assert reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").data.num_rows == 120


def test_symbol_and_range_discovery_load_only_the_table_and_its_daily_rollup(daily_lake, monkeypatch):
    loaded = _load_spy(monkeypatch)
    reader = daily_lake["BINANCE.UM", "SWAP"]
    assert reader.get_data_id("bar_stats") == ["BTCUSDT", "ETHUSDT"]
    reader.get_time_range("BTCUSDT", "bar_stats")
    assert set(loaded) == {("binance_perp", "bar_stats_1m"), ("binance_perp", "bar_stats_1d")}


def _list_spy(monkeypatch) -> list[str]:
    listed: list[str] = []
    original = SqlCatalog.list_tables

    def spy(self, namespace):
        listed.append(namespace if isinstance(namespace, str) else ".".join(namespace))
        return original(self, namespace)

    monkeypatch.setattr(SqlCatalog, "list_tables", spy)
    return listed


def test_a_readers_first_read_lists_only_its_own_namespace(two_venue_lake, monkeypatch):
    listed = _list_spy(monkeypatch)
    df = two_venue_lake["BYBIT.F", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").to_pd()
    assert len(df) == 120
    assert listed == ["bybit_perp"]


def test_exchanges_list_every_namespace_concurrently(two_venue_lake, monkeypatch):
    """Two lake namespaces; a barrier of two passes only if both listings are in flight at once."""
    barrier = threading.Barrier(2, timeout=5)
    original = SqlCatalog.list_tables

    def gated(self, namespace):
        barrier.wait()
        return original(self, namespace)

    monkeypatch.setattr(SqlCatalog, "list_tables", gated)
    assert two_venue_lake.get_exchanges() == ["BINANCE.UM", "BYBIT.F"]


def test_an_empty_namespace_reader_raises_the_storages_own_error(catalog):
    catalog.create_namespace("okx_perp")
    reader = IcebergLakeStorage.from_catalog(catalog)["OKX.F", "SWAP"]
    with pytest.raises(ValueError, match="no lake tables for exchange 'OKX.F' and market type 'SWAP'"):
        reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")


def test_a_suffix_that_is_not_an_interval_is_no_timeframe(catalog, lake):
    """`bar_stats_20lvl` is a name of its own, not a `20lvl` timeframe of `bar_stats`."""
    _create(catalog, ("binance_perp", "bar_stats_20lvl"), STATS_SCHEMA, {"dvault.kind": "event"})
    _create(catalog, ("binance_perp", "depth_1mo"), STATS_SCHEMA, {"dvault.kind": "event"})
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    assert reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").data.num_rows == 120
    assert reader.read("BTCUSDT", "bar_stats(1h)", "2026-08-10", "2026-08-11").data.num_rows == 2
    with pytest.raises(ValueError, match=r"no lake table for 'depth' in BINANCE.UM/SWAP"):
        reader.read("BTCUSDT", "depth", "2026-08-10", "2026-08-11")


def test_a_feature_table_with_a_non_interval_suffix_reads_under_its_own_name(catalog):
    """Without `dvault.interval`, `stats_20lvl` is a kernel of its own, never a `20lvl` timeframe."""
    table = _create(catalog, ("binance_perp", "stats_20lvl"), STATS_SCHEMA, {"dvault.kind": "feature"})
    table.append(_feature_day(dt.date(2026, 8, 10), ["BTCUSDT"]))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    assert reader.read("BTCUSDT", "stats_20lvl", "2026-08-10", "2026-08-11").data.num_rows == 120


@pytest.fixture
def qubx_settings(tmp_path, monkeypatch):
    """`~/.qubx/config.json` at a tmp path, no QUBX_*/DVAULT_ICEBERG_* env; settings cache cleared around the test."""
    from qubx.config import _QubxJsonConfigSource, get_settings

    path = tmp_path / "config.json"
    monkeypatch.setattr(_QubxJsonConfigSource, "_CONFIG_PATH", path)
    for name in list(os.environ):
        if name.startswith(("QUBX_", "DVAULT_ICEBERG_")):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


def test_config_and_prefix_resolve_from_qubx_settings(qubx_settings):
    qubx_settings.write_text(
        json.dumps({"iceberg": {"r2": {"uri": "u", "warehouse": "w", "token": "t", "namespace_prefix": "scratch__"}}})
    )
    assert _resolve_config("r2", None, None, None) == IcebergConfig("u", "w", "t")
    assert _resolve_config("r2", "explicit", None, None).uri == "explicit"
    assert _resolve_namespace_prefix("r2", "") == "scratch__"


def test_settings_env_vars_configure_an_iceberg_account(qubx_settings, monkeypatch):
    monkeypatch.setenv("QUBX_ICEBERG__R2__URI", "u")
    monkeypatch.setenv("QUBX_ICEBERG__R2__WAREHOUSE", "w")
    monkeypatch.setenv("QUBX_ICEBERG__R2__TOKEN", "t")
    monkeypatch.setenv("DVAULT_ICEBERG_TOKEN", "dvault")
    assert _resolve_config("r2", None, None, None) == IcebergConfig("u", "w", "t")


def test_dvault_env_fills_what_settings_lack(qubx_settings, monkeypatch):
    qubx_settings.write_text(json.dumps({"iceberg": {"r2": {"uri": "u"}}}))
    monkeypatch.setenv("DVAULT_ICEBERG_WAREHOUSE", "w")
    monkeypatch.setenv("DVAULT_ICEBERG_TOKEN", "t")
    assert _resolve_config("r2", None, None, None) == IcebergConfig("u", "w", "t")
    with pytest.raises(ValueError, match=r"iceberg account 'other': missing uri"):
        _resolve_config("other", None, None, None)


def test_file_cache_drops_the_least_recently_used_file_past_its_cap():
    cache = FileBytesCache(max_bytes=10)
    cache.put("a", pa.py_buffer(b"aaaa"))
    cache.put("b", pa.py_buffer(b"bbbb"))
    cache.get("a")
    cache.put("c", pa.py_buffer(b"cccc"))
    cache.put("big", pa.py_buffer(b"x" * 11))
    assert cache.get("b") is None and cache.get("big") is None
    assert cache.get("a").to_pybytes() == b"aaaa" and cache.get("c").to_pybytes() == b"cccc"
    assert cache.size == 8


def test_a_repeated_read_fetches_nothing_again(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    first = reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12").to_pd()
    requests = lake._files.requests
    again = reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12").to_pd()
    assert lake._files.requests == requests
    pd.testing.assert_frame_equal(first, again)


def test_a_repeated_chunked_raw_read_fetches_nothing_again(raw_lake):
    reader = raw_lake["BINANCE.UM", "SWAP"]
    first = [c.to_pd() for c in reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=3000)]
    requests = raw_lake._files.requests
    again = [c.to_pd() for c in reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=3000)]
    assert raw_lake._files.requests == requests
    for a, b in zip(first, again, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_reads_with_the_file_cache_off_match_reads_with_it_on(catalog, lake):
    off = IcebergLakeStorage.from_catalog(catalog, file_cache_mb=0, disk_cache_mb=0)
    assert off._files.memory is None and off._files.disk is None
    on_df = lake["BINANCE.UM", "SWAP"].read([], "bar_stats", "2026-08-10", "2026-08-12").to_pd(id_in_index=True)
    off_df = off["BINANCE.UM", "SWAP"].read([], "bar_stats", "2026-08-10", "2026-08-12").to_pd(id_in_index=True)
    pd.testing.assert_frame_equal(on_df, off_df)


# - a lake whose files hold several row groups, sorted by symbol then time as the lake writes them
WIDE_SYMBOLS = [f"S{i:02d}USDT" for i in range(25)]
ROW_GROUP_ROWS = {"write.parquet.row-group-limit": "500"}


def _wide_day(day, symbols, minutes=120):
    rows = {n: [] for n in STATS_SCHEMA.names}
    t0 = dt.datetime(day.year, day.month, day.day)
    for k, s in enumerate(symbols):
        for m in range(minutes):
            rows["timestamp"].append(t0 + dt.timedelta(minutes=m))
            rows["symbol"].append(s)
            for i, c in enumerate(STATS_AGGS):
                rows[c].append(float(1000 * k + 10 * m + i))
    return pa.Table.from_pydict(rows, schema=STATS_SCHEMA)


@pytest.fixture
def wide_lake(catalog):
    table = _create(
        catalog,
        ("binance_perp", "bar_stats_1m"),
        STATS_SCHEMA,
        _feature_props("bar_stats", "1m") | ROW_GROUP_ROWS,
        ("timestamp", DayTransform()),
    )
    for day in DAYS:
        table.append(_wide_day(day, WIDE_SYMBOLS))
    _rollup(catalog, "binance_perp", "1d")
    _quotes_table(catalog).append(_quotes(dt.datetime(2026, 8, 10), 10, "BTCUSDT", 1.0))
    _fundamental_table(catalog)
    return IcebergLakeStorage.from_catalog(catalog)


def _today(catalog, identifier, time_column, symbols, start, stop, columns=None) -> pa.Table:
    """What the reader returned before range reads: pyiceberg's own scan, shaped."""
    table = catalog.load_table(identifier)
    names = table.schema().column_names
    keep = set(names) if columns is None else {time_column, "symbol", *columns}
    predicates = []
    if start is not None:
        predicates.append(f"{time_column} >= '{pd.Timestamp(start).isoformat()}'")
    if stop is not None:
        predicates.append(f"{time_column} < '{pd.Timestamp(stop).isoformat()}'")
    if symbols:
        predicates.append(f"symbol in ({', '.join(repr(s) for s in symbols)})")
    data = table.scan(
        row_filter=" and ".join(predicates) if predicates else AlwaysTrue(),
        selected_fields=tuple(n for n in names if n in keep),
    ).to_arrow()
    return _shape(data, time_column)


def _ordered(data: pa.Table) -> pa.Table:
    return data.sort_by([("symbol", "ascending"), ("timestamp", "ascending")])


@pytest.mark.parametrize(
    "identifier, time_column, symbols, start, stop, columns",
    [
        pytest.param(
            ("binance_perp", "bar_stats_1m"),
            "timestamp",
            ["S03USDT"],
            "2026-08-10T00:17",
            "2026-08-11T01:03",
            None,
            id="one symbol",
        ),
        pytest.param(
            ("binance_perp", "bar_stats_1m"),
            "timestamp",
            WIDE_SYMBOLS[2:22],
            "2026-08-10",
            "2026-08-12",
            None,
            id="20 symbols",
        ),
        pytest.param(
            ("binance_perp", "bar_stats_1d"), "timestamp", None, "2026-08-11", "2026-08-12", None, id="1d universe"
        ),
        pytest.param(
            ("global_crypto", "fundamental"), "timestamp", None, "2026-07-31", "2026-08-02", None, id="fundamental"
        ),
        pytest.param(
            ("binance_perp", "bar_stats_1m"),
            "timestamp",
            None,
            "2026-08-10T01:00",
            None,
            ["mean_score"],
            id="feature table",
        ),
        pytest.param(("binance_perp", "quotes"), "ts_event", ["BTCUSDT"], None, None, None, id="raw quotes"),
    ],
)
def test_range_reads_return_what_a_whole_table_scan_returns(
    catalog, wide_lake, identifier, time_column, symbols, start, stop, columns
):
    reader = wide_lake["BINANCE.UM", "SWAP"]
    got = reader._read(
        identifier,
        time_column,
        symbols,
        pd.Timestamp(start) if start else None,
        pd.Timestamp(stop) if stop else None,
        columns,
    )
    expected = _today(catalog, identifier, time_column, symbols, start, stop, columns)
    assert expected.num_rows > 0
    assert _ordered(got).equals(_ordered(expected))
    assert got.schema.equals(expected.schema)


def _whole_files_filtered(reader, identifier, symbols, start, stop) -> pa.Table:
    """Each admitted file read whole and filtered, in the reader's file order: what a block read returned when it
    decoded a file's row groups together."""
    _, plan, entries = reader._plan(identifier, "timestamp", symbols, start, stop)
    parts = []
    for entry in entries:
        data = pq.read_table(entry.data_file.file_path.removeprefix("file://"), columns=plan.schema.names)
        stamps = data.column("timestamp")
        mask = pc.is_in(data.column("symbol"), value_set=pa.array(symbols)) if symbols else None
        for bound, op in ((start, pc.greater_equal), (stop, pc.less)):
            if bound is not None:
                m = op(stamps, pa.scalar(bound, stamps.type))
                mask = m if mask is None else pc.and_(mask, m)
        parts.append(data if mask is None else data.filter(mask))
    return _shape(pa.concat_tables(parts).cast(plan.schema), "timestamp")


@pytest.mark.parametrize(
    "symbols, start, stop",
    [
        pytest.param(["S03USDT", "S11USDT", "S17USDT"], "2026-08-10T00:17", "2026-08-11T01:03", id="cut groups"),
        pytest.param(WIDE_SYMBOLS[2:22], "2026-08-10", "2026-08-12", id="groups inside the range"),
        pytest.param(WIDE_SYMBOLS[::3], "2026-08-10T00:30", "2026-08-12", id="first day cut, second inside"),
        pytest.param(None, "2026-08-10T01:00", None, id="every symbol, open stop"),
        pytest.param(["S24USDT"], None, None, id="one symbol, no bounds"),
    ],
)
def test_a_block_read_returns_the_rows_of_whole_files_filtered_in_their_order(wide_lake, symbols, start, stop):
    reader = wide_lake["BINANCE.UM", "SWAP"]
    identifier = ("binance_perp", "bar_stats_1m")
    start, stop = (pd.Timestamp(t) if t else None for t in (start, stop))
    got = reader._read(identifier, "timestamp", symbols, start, stop)
    expected = _whole_files_filtered(reader, identifier, symbols, start, stop)
    assert got.num_rows > 0
    assert got.equals(expected) and got.schema.equals(expected.schema)


def test_a_block_read_decodes_one_row_group_at_a_time(wide_lake, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a block read must not decode several row groups at once")

    decoded: list[int] = []
    read_row_group = pq.ParquetFile.read_row_group

    def spy(self, i, *args, **kwargs):
        decoded.append(i)
        return read_row_group(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", refuse)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    df = wide_lake["BINANCE.UM", "SWAP"].read(WIDE_SYMBOLS[:10], "bar_stats", "2026-08-10", "2026-08-12")
    # - 10 of 25 symbols in 500-row groups of a 3000-row day file: the first 3 of 6 groups of each of the 2 files,
    # - which are read concurrently
    assert sum(len(r) for r in df) == 10 * 240
    assert sorted(decoded) == [0, 0, 1, 1, 2, 2]


def test_a_one_symbol_read_fetches_only_its_row_groups_and_caches_chunks(wide_lake, monkeypatch):
    admitted = []
    group_admits = iceberg._group_admits
    monkeypatch.setattr(iceberg, "_group_admits", lambda *a: admitted.append(group_admits(*a)) or admitted[-1])
    df = wide_lake["BINANCE.UM", "SWAP"].read("S03USDT", "bar_stats", "2026-08-10", "2026-08-12").to_pd()
    assert len(df) == 240
    # - 25 symbols x 120 minutes a day file, 500-row groups: one symbol lies in one or two of six
    assert len(admitted) == 12 and 2 <= sum(admitted) <= 4
    cached = {k: v for k, v in wide_lake._files.memory._files.items() if ".parquet#" in k}
    assert cached and all(re.search(r"#(footer|\d+-\d+)$", k) for k in cached)
    # - a cached part holds no larger request it was cut from
    assert all(v.parent is None for v in cached.values())


def _data_reads(monkeypatch) -> list[tuple[str, int]]:
    reads: list[tuple[str, int]] = []
    read_range = iceberg._LakeIO.read_range

    def spy(self, location, offset, length):
        reads.append((location, length))
        return read_range(self, location, offset, length)

    monkeypatch.setattr(iceberg._LakeIO, "read_range", spy)
    return reads


def test_a_one_symbol_read_fetches_a_fraction_of_the_files(catalog, wide_lake, monkeypatch):
    monkeypatch.setattr(iceberg, "FOOTER_READ_BYTES", 64)
    reads = _data_reads(monkeypatch)
    wide_lake["BINANCE.UM", "SWAP"].read("S03USDT", "bar_stats", "2026-08-10", "2026-08-12")
    files = catalog.load_table(("binance_perp", "bar_stats_1m")).inspect.files().to_pylist()
    assert {loc for loc, _ in reads} == {f["file_path"] for f in files}
    assert sum(n for _, n in reads) < sum(f["file_size_in_bytes"] for f in files) / 2


def test_a_file_smaller_than_the_footer_read_is_fetched_in_one_request(lake, monkeypatch):
    reads = _data_reads(monkeypatch)
    lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12")
    locations = [loc for loc, _ in reads]
    assert len(locations) == 2 and len(set(locations)) == 2


def test_a_column_added_or_renamed_later_reads_as_a_whole_table_scan_reads_it(catalog, lake):
    table = catalog.load_table(("binance_perp", "bar_stats_1m"))
    with table.update_schema() as update:
        update.add_column("extra", DoubleType())
        update.rename_column("sell_volume", "sold_volume")
    newer = _feature_day(dt.date(2026, 8, 12), ["BTCUSDT"]).rename_columns(
        ["timestamp", "symbol", "buy_volume", "sold_volume", "mean_score"]
    )
    table.append(newer.append_column("extra", pa.array([1.5] * newer.num_rows, pa.float64())))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    identifier = ("binance_perp", "bar_stats_1m")
    got = reader._read(identifier, "timestamp", None, None, None)
    expected = _today(catalog, identifier, "timestamp", None, None, None)
    assert "sold_volume" in got.column_names and got.column_names[-1] == "extra"
    assert got.column("extra").null_count == 480 and got.num_rows == 600
    assert _ordered(got).equals(_ordered(expected))


def test_manifests_are_decoded_once_per_table_snapshot(catalog, lake, monkeypatch):
    decoded = []
    fetch = ManifestFile.fetch_manifest_entry
    monkeypatch.setattr(
        ManifestFile,
        "fetch_manifest_entry",
        lambda self, io, discard_deleted=True: decoded.append(self.manifest_path) or fetch(self, io, discard_deleted),
    )
    reader = lake["BINANCE.UM", "SWAP"]
    for symbol in ("BTCUSDT", "ETHUSDT", "BTCUSDT"):
        reader.read(symbol, "bar_stats", "2026-08-10", "2026-08-12")
        list(reader.read(symbol, "bar_stats", "2026-08-10", "2026-08-11", chunksize=30))
    once = len(decoded)
    assert once > 0
    catalog.load_table(("binance_perp", "bar_stats_1m")).append(_feature_day(dt.date(2026, 8, 12), ["BTCUSDT"]))
    monkeypatch.setattr(lake._files, "TABLE_TTL_SECONDS", 0.0)
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-12", "2026-08-13")) == 120
    assert len(decoded) > once


def test_the_disk_cache_deletes_the_least_recently_read_past_its_cap(tmp_path):
    # - 92 bytes and the 8-byte length: 100 on disk
    store = DiskCache(str(tmp_path), max_bytes=1000)
    for i in range(9):
        store.put("s3://lake/file", f"{i}", pa.py_buffer(bytes(92)))
        os.utime(store._path("s3://lake/file", f"{i}"), (i, i))
    assert store.get("s3://lake/file", "0").to_pybytes() == bytes(92)  # read: now the most recent
    store.put("s3://lake/file", "9", pa.py_buffer(bytes(92)))
    assert store.evicted == 0
    store.put("s3://lake/file", "10", pa.py_buffer(bytes(92)))
    kept = {n for n in map(str, range(11)) if os.path.exists(store._path("s3://lake/file", n))}
    assert kept == {"0", "4", "5", "6", "7", "8", "9", "10"}
    assert store.evicted == 3


def _parts_on_disk(root) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(root) for f in files if d != str(root))


def test_processes_sharing_a_disk_cache_keep_it_under_the_cap_together(tmp_path):
    caches = [DiskCache(str(tmp_path), max_bytes=1000) for _ in range(2)]
    for i in range(20):
        caches[i % 2].put(f"s3://lake/{i % 2}", f"{i}", pa.py_buffer(bytes(90)))
        assert _parts_on_disk(tmp_path) <= 1000
    # - each counts the other's writes: alone, neither would have passed its cap
    assert sum(c.evicted for c in caches) > 0


def test_an_eviction_leaves_no_empty_folders(tmp_path):
    store = DiskCache(str(tmp_path), max_bytes=1000)
    for i in range(12):
        store.put(f"s3://lake/{i}", "0", pa.py_buffer(bytes(100)))
    folders = [d for d, subdirs, files in os.walk(tmp_path) if not subdirs and not files]
    assert store.evicted > 0 and folders == []


def test_a_memory_hit_stamps_the_part_on_disk(catalog, lake, tmp_path):
    storage = IcebergLakeStorage.from_catalog(catalog, disk_cache_dir=str(tmp_path / "stamped"))
    reader = storage["BINANCE.UM", "SWAP"]
    reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12")
    parts = [os.path.join(d, f) for d, _, files in os.walk(tmp_path / "stamped") for f in files if f[0] != "."]
    for path in parts:
        os.utime(path, (0, 0))
    reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12")
    assert storage._files.memory.hits > 0
    assert any(os.path.getmtime(p) > 0 for p in parts)


def test_a_disk_cache_part_cut_short_is_deleted_on_read(tmp_path):
    store = DiskCache(str(tmp_path), max_bytes=10_000)
    store.put("s3://lake/file", "footer", pa.py_buffer(b"0123456789"))
    path = store._path("s3://lake/file", "footer")
    with open(path, "r+b") as f:
        f.truncate(12)
    assert store.get("s3://lake/file", "footer") is None and not os.path.exists(path)
    store.put("s3://lake/file", "footer", pa.py_buffer(b"0123456789"))
    assert store.get("s3://lake/file", "footer").to_pybytes() == b"0123456789"


def test_a_disk_cache_part_is_synced_before_it_is_named(tmp_path, monkeypatch):
    store = DiskCache(str(tmp_path), max_bytes=10_000)
    path = store._path("s3://lake/file", "footer")
    named_when_synced = []
    fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: named_when_synced.append(os.path.exists(path)) or fsync(fd))
    store.put("s3://lake/file", "footer", pa.py_buffer(b"0123456789"))
    assert named_when_synced == [False] and os.path.exists(path)


def test_footers_cut_short_on_disk_are_read_from_the_lake_again(catalog, lake, tmp_path, monkeypatch):
    options = {"disk_cache_dir": str(tmp_path / "cut"), "file_cache_mb": 0}
    first = IcebergLakeStorage.from_catalog(catalog, **options)
    expected = first["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12").to_pd()
    footers = [os.path.join(d, f) for d, _, files in os.walk(tmp_path / "cut") for f in files if f == "footer"]
    assert footers
    for path in footers:
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) // 2)
    reads = _data_reads(monkeypatch)
    second = IcebergLakeStorage.from_catalog(catalog, **options)
    got = second["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12").to_pd()
    pd.testing.assert_frame_equal(got, expected)
    assert len(reads) == len(footers)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_fork_during_a_disk_cache_write_leaves_the_parent_free_to_write(tmp_path, monkeypatch):
    store = DiskCache(str(tmp_path), max_bytes=10_000)
    inside, release = threading.Event(), threading.Event()
    stored_size = DiskCache._stored_size

    def held(self):
        # - the first write stops here, holding the file lock
        if not inside.is_set():
            inside.set()
            release.wait(10)
        return stored_size(self)

    monkeypatch.setattr(DiskCache, "_stored_size", held)
    first = threading.Thread(target=store.put, args=("s3://lake/a", "0", pa.py_buffer(bytes(10))))
    first.start()
    assert inside.wait(5)
    threading.Timer(0.5, release.set).start()
    child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(60,))
    child.start()
    first.join(10)
    second = threading.Thread(target=store.put, args=("s3://lake/b", "0", pa.py_buffer(bytes(10))))
    second.start()
    second.join(10)
    blocked = second.is_alive()
    child.kill()
    child.join()
    second.join()
    assert not first.is_alive() and not blocked


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_reads_after_its_parent_read(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")) == 120
    context = multiprocessing.get_context("fork")
    rows = context.Queue()
    child = context.Process(
        target=lambda: rows.put(len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12")))
    )
    child.start()
    child.join(30)
    hung = child.is_alive()
    if hung:
        child.kill()
    assert not hung and rows.get(timeout=5) == 120


def _in_forked_child(target, timeout=30.0):
    """`("ok", what target returned)` in a forked child, `("error", what it raised)`, or None if it hung."""
    context = multiprocessing.get_context("fork")
    out = context.Queue()

    def run():
        try:
            out.put(("ok", target()))
        except BaseException as e:
            out.put(("error", repr(e)))

    child = context.Process(target=run)
    child.start()
    try:
        return out.get(timeout=timeout)
    except queue.Empty:
        return None
    finally:
        child.join(5)
        if child.is_alive():
            child.kill()
            child.join()


class _Handle:
    """A file handle stamped with the process that opened it."""

    def __init__(self, inner):
        self.inner, self.opened_in = inner, os.getpid()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.inner.close()

    def read_at(self, n, offset):
        _assert_opened_here(self)
        return self.inner.read_at(n, offset)


def _assert_opened_here(owner):
    if owner.opened_in != os.getpid():
        raise AssertionError(f"a {type(owner).__name__} opened by {owner.opened_in} is used by {os.getpid()}")


def _stamp_what_processes_open(monkeypatch, catalog):
    """Catalogs, FileIOs and file handles carry the process that opened them, and refuse to work in another."""
    catalog.opened_in = os.getpid()
    for cls in (SqlCatalog, PyArrowFileIO):
        init = cls.__init__

        def stamped(self, *args, _init=init, **kwargs):
            _init(self, *args, **kwargs)
            self.opened_in = os.getpid()

        monkeypatch.setattr(cls, "__init__", stamped)
    for cls, name in [(SqlCatalog, "load_table"), (SqlCatalog, "list_tables"), (PyArrowFileIO, "new_input")]:
        method = getattr(cls, name)

        def checked(self, *args, _method=method, **kwargs):
            _assert_opened_here(self)
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, checked)
    open_file = PyArrowFile.open
    monkeypatch.setattr(
        PyArrowFile,
        "open",
        lambda self, seekable=True: _Handle(open_file(self, seekable)) if seekable else open_file(self, seekable),
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_mid_read_reads_only_through_what_it_opened(catalog, grouped_raw_lake, monkeypatch):
    _stamp_what_processes_open(monkeypatch, catalog)
    reader = IcebergLakeStorage.from_catalog(catalog, disk_cache_mb=0)["BINANCE.UM", "SWAP"]
    chunks = reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12", chunksize=1500)
    first = next(chunks).to_pd()
    got = _in_forked_child(
        lambda: ([c.to_pd() for c in chunks], reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12").to_pd())
    )
    rest = [c.to_pd() for c in chunks]
    whole = reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-12").to_pd()
    assert got is not None and got[0] == "ok", got
    child_rest, child_whole = got[1]
    assert len(whole) == 10_000 and len(first) + sum(map(len, rest)) == 10_000
    for a, b in zip(child_rest, rest, strict=True):
        pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(child_whole, whole)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_while_its_parent_holds_the_lake_locks_reads(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")) == 120
    files = lake._files
    locks = [lake._lock, lake._table_lock, files._lock, files.memory._lock, iceberg._POOLS_LOCK]
    locks += [table.io._lock for table, _ in files._tables.values()]
    held, release = threading.Event(), threading.Event()

    def hold():
        with contextlib.ExitStack() as stack:
            for lock in locks:
                stack.enter_context(lock)
            held.set()
            release.wait(60)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    try:
        got = _in_forked_child(lambda: len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12")))
    finally:
        release.set()
        holder.join()
    assert got == ("ok", 120)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_while_its_parent_loads_a_table_loads_it(lake, monkeypatch):
    """The parent's load holds the table's lock across the fork; the child loads the table itself."""
    parent, decoding, release = os.getpid(), threading.Event(), threading.Event()
    decode = iceberg.decode_table

    def gated(identifier, *args, **kwargs):
        if os.getpid() == parent and identifier[-1] == "quotes":
            decoding.set()
            release.wait(60)
        return decode(identifier, *args, **kwargs)

    monkeypatch.setattr(iceberg, "decode_table", gated)
    reader = lake["BINANCE.UM", "SWAP"]
    loader = threading.Thread(target=lake._load_table, args=(("binance_perp", "quotes"),))
    loader.start()
    assert decoding.wait(5)
    try:
        got = _in_forked_child(lambda: len(reader.read("BTCUSDT", "quote", "2026-08-10", "2026-08-11")), 20.0)
    finally:
        release.set()
        loader.join()
    assert got == ("ok", 10)


class _S3Handler(BaseHTTPRequestHandler):
    """A read-only S3 endpoint over a folder: HEAD and ranged GET. With `server.stall` set, the next GET signals
    `server.stalled` and takes a second."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status, path=None, length=0, headers=()):
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        if path is not None:
            self.send_header("Last-Modified", email.utils.formatdate(os.path.getmtime(path), usegmt=True))
            self.send_header("ETag", '"0"')
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()

    def _path(self):
        path = os.path.join(self.server.root, self.path.split("?")[0].lstrip("/"))
        return path if os.path.isfile(path) else None

    def do_HEAD(self):
        path = self._path()
        self._send(404) if path is None else self._send(200, path, os.path.getsize(path))

    def do_GET(self):
        path = self._path()
        if path is None:
            return self._send(404)
        if self.server.stall.is_set():
            self.server.stall.clear()
            self.server.stalled.set()
            time.sleep(1.0)
        size = os.path.getsize(path)
        first, last = 0, size - 1
        if self.headers.get("Range"):
            low, high = self.headers["Range"].removeprefix("bytes=").split("-")
            first, last = int(low), min(int(high), size - 1)
        with open(path, "rb") as f:
            f.seek(first)
            data = f.read(last - first + 1)
        if self.headers.get("Range"):
            self._send(206, path, len(data), [("Content-Range", f"bytes {first}-{last}/{size}")])
        else:
            self._send(200, path, len(data))
        self.wfile.write(data)


@pytest.fixture
def s3_lake(tmp_path):
    """The `lake` feature table with its data files on a local S3 endpoint, and the endpoint."""
    root = tmp_path / "s3"
    (root / "lake").mkdir(parents=True)
    for day in DAYS:
        pq.write_table(_feature_day(day, ["BTCUSDT", "ETHUSDT"]), root / "lake" / f"{day}.parquet")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _S3Handler)
    server.daemon_threads = True
    server.root, server.stall, server.stalled = str(root), threading.Event(), threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    s3 = {
        "s3.endpoint": f"http://127.0.0.1:{server.server_port}",
        "s3.access-key-id": "key",
        "s3.secret-access-key": "secret",
        "s3.region": "us-east-1",
    }
    catalog = SqlCatalog("s3", uri=f"sqlite:///{tmp_path}/s3.db", warehouse=f"file://{tmp_path}", **s3)
    table = _create(catalog, ("binance_perp", "bar_stats_1m"), STATS_SCHEMA, _feature_props("bar_stats", "1m"))
    table.add_files([f"s3://lake/{day}.parquet" for day in DAYS])
    yield catalog, server
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_during_an_s3_request_reads_from_s3(s3_lake):
    catalog, server = s3_lake
    reader = IcebergLakeStorage.from_catalog(catalog, file_cache_mb=0, disk_cache_mb=0)["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")) == 120
    # - a parent thread's request stays in flight across the fork, holding Arrow's S3 client lock
    server.stall.set()
    parent_rows = []
    busy = threading.Thread(
        target=lambda: parent_rows.append(len(reader.read("ETHUSDT", "bar_stats", "2026-08-11", "2026-08-12")))
    )
    busy.start()
    assert server.stalled.wait(5)
    got = _in_forked_child(lambda: reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12").to_pd(), 20.0)
    busy.join()
    assert parent_rows == [120]
    assert got is not None, "the child hung"
    assert got[0] == "ok", got
    expected = reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12").to_pd()
    assert len(expected) == 120
    pd.testing.assert_frame_equal(got[1], expected)


@pytest.mark.skipif(not hasattr(os, "fork") or not hasattr(signal, "setitimer"), reason="needs fork and setitimer")
def test_a_fork_interrupted_while_it_waits_for_a_request_leaves_the_parent_reading(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")) == 120
    inside, release = threading.Event(), threading.Event()

    def in_flight():
        with iceberg._REQUESTS.request():
            inside.set()
            release.wait(30)

    holder = threading.Thread(target=in_flight)
    holder.start()
    assert inside.wait(5)

    def interrupt(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        # - lands while the fork waits for the request in flight; CPython prints it and forks anyway
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        got = _in_forked_child(lambda: len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12")), 20.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        release.set()
        holder.join()
    assert got is not None, "the child hung"
    assert got[0] == "error" and "forked during a lake request" in got[1], got
    rows = []
    later = threading.Thread(
        target=lambda: rows.append(len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12"))), daemon=True
    )
    later.start()
    later.join(10)
    assert rows == [120]


def test_the_lake_file_io_opens_no_data_file_whole(lake):
    lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")
    table = lake._files.table(("binance_perp", "bar_stats_1m"))
    data_file = table.inspect.files().to_pylist()[0]["file_path"]
    with pytest.raises(ValueError, match="by range only"):
        table.io.new_input(data_file)


def test_a_reader_needs_a_catalog_or_the_files_of_its_storage():
    with pytest.raises(ValueError, match="needs a catalog or the files"):
        IcebergLakeReader(None, "BINANCE.UM", "SWAP", [])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_gets_a_reader_without_a_catalog_and_reads_through_connect(catalog, lake):
    opened = []

    def connect():
        opened.append(os.getpid())
        return SqlCatalog("test", **catalog.properties)

    storage = IcebergLakeStorage.from_catalog(catalog, connect=connect)
    assert len(storage["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")) == 120

    def child():
        reader = storage["BINANCE.UM", "SWAP"]
        before_read = len(opened)
        rows = len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-12"))
        return before_read, rows, opened == [os.getpid()]

    assert _in_forked_child(child) == ("ok", (0, 120, True))
    assert opened == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_of_an_in_memory_catalog_reads_through_the_one_it_inherited(tmp_path):
    memory = InMemoryCatalog("memory", warehouse=f"file://{tmp_path}")
    _stats_table(memory, "binance_perp", [(DAYS[0], ["BTCUSDT"])])
    reader = IcebergLakeStorage.from_catalog(memory, connect=lambda: memory)["BINANCE.UM", "SWAP"]
    got = _in_forked_child(lambda: len(reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11")))
    assert got == ("ok", 120)


def test_a_second_run_over_the_disk_cache_makes_no_lake_requests(catalog, lake):
    def run(storage):
        reader = storage["BINANCE.UM", "SWAP"]
        ids = reader.get_data_id("bar_stats")
        block = reader.read(ids, "bar_stats(1h)", "2026-08-10", "2026-08-12").to_pd(id_in_index=True)
        chunks = [c.to_pd() for c in reader.read("BTCUSDT", "quote", "2026-08-10", "2026-08-11", chunksize=4)]
        return ids, block, chunks

    first = IcebergLakeStorage.from_catalog(catalog, file_cache_mb=0)
    expected = run(first)
    assert first._files.requests > 0
    second = IcebergLakeStorage.from_catalog(catalog)
    got = run(second)
    assert second._files.requests == 0 and second._files.fetched == 0
    assert got[0] == expected[0]
    pd.testing.assert_frame_equal(got[1], expected[1])
    for a, b in zip(got[2], expected[2], strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_a_disk_cache_below_the_working_set_still_answers_reads(catalog, lake, tmp_path):
    options = {"disk_cache_mb": 0.002, "disk_cache_dir": str(tmp_path / "small"), "file_cache_mb": 0}
    expected = lake["BINANCE.UM", "SWAP"].read([], "bar_stats", "2026-08-10", "2026-08-12").to_pd(id_in_index=True)
    for _ in range(2):
        storage = IcebergLakeStorage.from_catalog(catalog, **options)
        got = storage["BINANCE.UM", "SWAP"].read([], "bar_stats", "2026-08-10", "2026-08-12")
        pd.testing.assert_frame_equal(got.to_pd(id_in_index=True), expected)
        assert storage._files.disk.evicted > 0


CANDLES_SCHEMA = pa.schema(
    [pa.field("timestamp", pa.timestamp("us"), nullable=False), pa.field("symbol", pa.string(), nullable=False)]
    + [pa.field(c, pa.float64()) for c in ("open", "high", "low", "close", "volume")]
)


def _candles_day(day, minutes=120):
    t0 = dt.datetime(day.year, day.month, day.day)
    prices = [100.0 + m for m in range(minutes)]
    return pa.Table.from_pydict(
        {
            "timestamp": [t0 + dt.timedelta(minutes=m) for m in range(minutes)],
            "symbol": ["BTCUSDT"] * minutes,
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": [p + 0.25 for p in prices],
            "volume": [1.0] * minutes,
        },
        schema=CANDLES_SCHEMA,
    )


@pytest.fixture
def candles_lake(catalog):
    props = {"dvault.kind": "feature", "dvault.kernel": "candles", "dvault.interval": "1m"}
    base = _create(catalog, ("binance_perp", "candles_1m"), CANDLES_SCHEMA, props, ("timestamp", DayTransform()))
    for day in DAYS:
        base.append(_candles_day(day))
    for interval in ("1h", "1d"):
        rolled = aggregate(base.scan().to_arrow(), OHLC_AGGS, interval).cast(CANDLES_SCHEMA)
        rollup_props = props | {
            "dvault.kind": "rollup",
            "dvault.interval": interval,
            "dvault.rollup_of": "binance_perp.candles_1m",
        }
        _create(catalog, ("binance_perp", f"candles_{interval}"), CANDLES_SCHEMA, rollup_props).append(rolled)
    return IcebergLakeStorage.from_catalog(catalog)


def test_ohlc_1h_with_a_stop_at_half_past_returns_nothing_at_or_after_the_stop(candles_lake):
    reader = candles_lake["BINANCE.UM", "SWAP"]
    df = reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10", "2026-08-10T01:30").to_pd()
    assert list(df.index) == [pd.Timestamp("2026-08-10T00:00"), pd.Timestamp("2026-08-10T01:00")]
    # - the 00:00 bar whole from the rollup, the 01:00 bar from the minutes 01:00-01:29
    assert df.iloc[0][["open", "high", "close", "volume"]].tolist() == [100.0, 159.5, 159.25, 60.0]
    assert df.iloc[1][["open", "high", "low", "close", "volume"]].tolist() == [160.0, 189.5, 159.5, 189.25, 30.0]
    half = reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10", "2026-08-10T00:30").to_pd()
    assert half[["high", "close", "volume"]].values.tolist() == [[129.5, 129.25, 30.0]]
    assert len(reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10T00:10", "2026-08-10T00:30")) == 0


def test_ohlc_1d_with_a_stop_inside_the_day_aggregates_the_minutes_up_to_it(candles_lake):
    reader = candles_lake["BINANCE.UM", "SWAP"]
    df = reader.read("BTCUSDT", "ohlc(1d)", "2026-08-10", "2026-08-11T00:30").to_pd()
    assert df[["high", "close", "volume"]].values.tolist() == [[219.5, 219.25, 120.0], [129.5, 129.25, 30.0]]


def test_a_stop_on_the_rollup_grid_reads_the_rollup_alone(candles_lake, monkeypatch):
    seen = _scan_spy(monkeypatch)
    reader = candles_lake["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10", "2026-08-11T01:00")) == 3
    assert {i[-1] for i in seen} == {"candles_1h"}


def test_a_chunked_rollup_read_ends_on_the_stop_like_a_block(candles_lake):
    reader = candles_lake["BINANCE.UM", "SWAP"]
    whole = reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10T00:20", "2026-08-11T01:45").to_pd()
    chunks = [
        c.to_pd() for c in reader.read("BTCUSDT", "ohlc(1h)", "2026-08-10T00:20", "2026-08-11T01:45", chunksize=1)
    ]
    joined = pd.concat([c for c in chunks if len(c)])
    pd.testing.assert_frame_equal(joined, whole)
    assert whole.index[-1] == pd.Timestamp("2026-08-11T01:00") and whole["volume"].iloc[-1] == 45.0


def test_bar_windows_are_sized_by_the_table_read_and_cut_on_the_bar_grid():
    t = pd.Timestamp
    assert bar_windows(t("2026-08-10T00:20"), t("2026-08-10T13:00"), "1m", "4h", 600) == [
        (t("2026-08-10T00:20"), t("2026-08-10T08:00")),
        (t("2026-08-10T08:00"), t("2026-08-10T13:00")),
    ]
    assert bar_windows(t("2026-08-10T00:20"), t("2026-08-10T02:00"), "1m", "1h", 10) == [
        (t("2026-08-10T00:20"), t("2026-08-10T01:00")),
        (t("2026-08-10T01:00"), t("2026-08-10T02:00")),
    ]
    assert bar_windows(t("2026-08-10"), t("2026-08-10T04:00"), "1m", "1m", 60)[1] == (
        t("2026-08-10T01:00"),
        t("2026-08-10T02:00"),
    )
    assert bar_windows(None, t("2026-08-10"), "1m", "1h", 10) == []


def test_chunked_resample_windows_never_split_a_bar(lake):
    reader = lake["BINANCE.UM", "SWAP"]
    whole = reader.read("BTCUSDT", "bar_stats(1h)", "2026-08-10T00:20", "2026-08-12").to_pd()
    chunks = [
        c.to_pd() for c in reader.read("BTCUSDT", "bar_stats(1h)", "2026-08-10T00:20", "2026-08-12", chunksize=90)
    ]
    assert len(chunks) == 48
    joined = pd.concat([c for c in chunks if len(c)])
    assert joined.index.is_unique
    pd.testing.assert_frame_equal(joined, whole)


def test_time_span_comes_from_the_manifests_without_a_data_read(lake, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a time span reads no data file")

    monkeypatch.setattr(LakeFiles, "read_file", refuse)
    monkeypatch.setattr(LakeFiles, "footer", refuse)
    reader = lake["BINANCE.UM", "SWAP"]
    assert reader.time_span("bar_stats") == (np.datetime64("2026-08-10T00:00"), np.datetime64("2026-08-11T01:59"))
    assert reader.time_span("bar_stats(4h)") == reader.time_span("bar_stats(1m)")
    assert reader.time_span("quote") == (np.datetime64("2026-08-10T00:00:00"), np.datetime64("2026-08-10T00:00:09"))


def test_time_span_of_an_empty_table_is_an_error(catalog):
    _create(catalog, ("binance_perp", "bar_stats_1m"), STATS_SCHEMA, _feature_props("bar_stats", "1m"))
    with pytest.raises(ValueError, match="bar_stats_1m has no rows"):
        IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"].time_span("bar_stats")


# - a 1m candles table as the lake holds one: float32 volumes, an int32 count, and the two averages
LAKE_CANDLE_AGGS = OHLC_AGGS | {
    "quote_volume": "sum",
    "taker_buy_volume": "sum",
    "taker_buy_quote_volume": "sum",
    "count": "sum",
    "vwap": "avg",
    "twap": "avg",
}
LAKE_CANDLES_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        *(pa.field(c, pa.float64(), nullable=False) for c in ("open", "high", "low", "close")),
        pa.field("volume", pa.float32(), nullable=False),
        pa.field("quote_volume", pa.float32(), nullable=False),
        pa.field("taker_buy_volume", pa.float64(), nullable=False),
        pa.field("taker_buy_quote_volume", pa.float64(), nullable=False),
        pa.field("count", pa.int32(), nullable=False),
        pa.field("vwap", pa.float64()),
        pa.field("twap", pa.float64()),
    ]
)
COMPOSED_COLUMNS = [c for c, op in LAKE_CANDLE_AGGS.items() if op != "avg"]
EXACT_COLUMNS = ("timestamp", "open", "high", "low", "close", "count")


def _minute_candles(symbols: list[str], first: dt.date, days: int, seed: int = 0) -> pa.Table:
    """Random-walk minutes of each symbol, about 2 % of them missing, ordered as the lake's day files are (day,
    symbol, time). The first symbol lists a third of the way in, the last delists two thirds of the way."""
    rng = np.random.default_rng(seed)
    total = days * 1440
    parts = []
    for i, symbol in enumerate(symbols):
        minutes = np.arange(total)
        keep = rng.random(total) > 0.02
        if i == 0:
            keep &= minutes >= total // 3
        if i == len(symbols) - 1 and i > 0:
            keep &= minutes < 2 * total // 3
        minutes = minutes[keep]
        n = len(minutes)
        close = 10.0 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
        open_ = close * np.exp(rng.normal(0, 5e-4, n))
        high = np.maximum(open_, close) * (1 + rng.random(n) * 1e-3)
        low = np.minimum(open_, close) * (1 - rng.random(n) * 1e-3)
        volume = rng.gamma(2.0, 50.0, n)
        taker = volume * rng.random(n)
        parts.append(
            {
                "minute": minutes,
                "symbol": np.full(n, i),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume.astype(np.float32),
                "quote_volume": (volume * close).astype(np.float32),
                "taker_buy_volume": taker,
                "taker_buy_quote_volume": taker * close,
                "count": rng.integers(1, 500, n).astype(np.int32),
                "vwap": (high + low + close) / 3,
                "twap": (open_ + close) / 2,
            }
        )
    columns = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((columns["minute"], columns["symbol"], columns["minute"] // 1440))
    stamps = np.datetime64(first, "us") + columns.pop("minute")[order].astype("timedelta64[m]")
    names = np.array(symbols)[columns.pop("symbol")[order]]
    data = {"timestamp": stamps, "symbol": names} | {k: v[order] for k, v in columns.items()}
    return pa.Table.from_pydict(data, schema=LAKE_CANDLES_SCHEMA)


def _lake_candles(catalog, minutes: pa.Table, rolled_from: pa.Table | None = None) -> None:
    """`candles_1m` holding `minutes`, and its `_1h` rollup built from `rolled_from` (the minutes by default) as the
    lake builds it."""
    props = {"dvault.kind": "feature", "dvault.kernel": "candles", "dvault.interval": "1m"}
    props |= {f"dvault.agg.{c}": op for c, op in LAKE_CANDLE_AGGS.items()}
    base = _create(catalog, ("binance_perp", "candles_1m"), LAKE_CANDLES_SCHEMA, props, ("timestamp", DayTransform()))
    base.append(minutes)
    rollup_props = props | {
        "dvault.kind": "rollup",
        "dvault.interval": "1h",
        "dvault.rollup_of": "binance_perp.candles_1m",
    }
    rollup = _create(
        catalog, ("binance_perp", "candles_1h"), LAKE_CANDLES_SCHEMA, rollup_props, ("timestamp", MonthTransform())
    )
    source = minutes if rolled_from is None else rolled_from
    if source.num_rows:
        rollup.append(aggregate(source, LAKE_CANDLE_AGGS, "1h").cast(LAKE_CANDLES_SCHEMA))


def _between(minutes: pa.Table, start, stop) -> pa.Table:
    t = minutes.column("timestamp")
    return minutes.filter(
        pc.and_(
            pc.greater_equal(t, pa.scalar(pd.Timestamp(start), t.type)),
            pc.less(t, pa.scalar(pd.Timestamp(stop), t.type)),
        )
    )


def _minute_resample(minutes: pa.Table, start, stop, timeframe: str, columns: list[str]) -> pa.Table:
    """The bars of [start, stop) resampled from the minutes alone."""
    rows = _between(minutes, start, stop).select(["timestamp", "symbol", *columns])
    return aggregate(rows, {c: LAKE_CANDLE_AGGS[c] for c in columns}, timeframe)


def _by_symbol(blocks) -> dict[str, pa.Table]:
    """One table per symbol of one or more read results."""
    parts: dict[str, list[pa.Table]] = {}
    for block in blocks:
        for raw in block if isinstance(block, RawMultiData) else [block]:
            if len(raw):
                parts.setdefault(raw.data_id, []).append(pa.Table.from_batches([raw.data]))
    return {s: pa.concat_tables(p) for s, p in parts.items()}


def _assert_bars_equal(got: dict[str, pa.Table], expected: pa.Table) -> None:
    """Stamps, prices and counts identical; float32 sums within float32 precision, float64 sums within float64's."""
    want = {
        s: expected.filter(pc.equal(expected.column("symbol"), s)).drop_columns(["symbol"])
        for s in pc.unique(expected.column("symbol")).to_pylist()
    }
    assert sorted(got) == sorted(want)
    for symbol, bars in want.items():
        mine = got[symbol]
        assert mine.schema == bars.schema, symbol
        for name in bars.column_names:
            if name in EXACT_COLUMNS:
                assert mine.column(name).equals(bars.column(name)), (symbol, name)
            else:
                rtol = 4 * np.finfo(np.float32).eps if bars.schema.field(name).type == pa.float32() else 1e-12
                np.testing.assert_allclose(mine.column(name).to_numpy(), bars.column(name).to_numpy(), rtol=rtol)


def _read_spy(monkeypatch) -> list[tuple[str, pd.Timestamp | None, pd.Timestamp | None]]:
    """Every table read a reader makes: the table's name and the range read."""
    seen: list[tuple[str, pd.Timestamp | None, pd.Timestamp | None]] = []
    original = IcebergLakeReader._read

    def record(self, identifier, time_column, symbols, start, stop, columns=None):
        seen.append((identifier[-1], start, stop))
        return original(self, identifier, time_column, symbols, start, stop, columns)

    monkeypatch.setattr(IcebergLakeReader, "_read", record)
    return seen


def _inside(seen, start, stop) -> bool:
    return all(lo is not None and hi is not None and start <= lo and hi <= stop for _, lo, hi in seen)


TWENTY = [f"S{i:02d}USDT" for i in range(20)]
QUARTER_START = dt.date(2026, 8, 1)
QUARTER_DAYS = 92


@pytest.fixture(scope="module")
def quarter_candles(tmp_path_factory):
    """20 symbols x 3 months of 1m candles and their `_1h` rollup."""
    root = tmp_path_factory.mktemp("quarter")
    catalog = SqlCatalog("quarter", **{"uri": f"sqlite:///{root}/cat.db", "warehouse": f"file://{root}"})
    minutes = _minute_candles(TWENTY, QUARTER_START, QUARTER_DAYS)
    _lake_candles(catalog, minutes)
    return catalog, minutes


def test_ohlc_4h_from_the_rollup_equals_the_minute_resample_over_20_symbols_and_3_months(quarter_candles, monkeypatch):
    catalog, minutes = quarter_candles
    reader = IcebergLakeStorage.from_catalog(catalog, disk_cache_mb=0)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    start, stop = pd.Timestamp("2026-08-01T00:20:05"), pd.Timestamp("2026-10-31T13:37:05")
    expected = _minute_resample(minutes, start, stop, "4h", COMPOSED_COLUMNS)
    assert expected.num_rows > 10_000

    _assert_bars_equal(_by_symbol([reader.read([], "ohlc(4h)", start, stop)]), expected)
    assert sorted(seen) == [
        ("candles_1h", pd.Timestamp("2026-08-01T01:00"), pd.Timestamp("2026-10-31T13:00")),
        ("candles_1m", start, pd.Timestamp("2026-08-01T01:00")),
        ("candles_1m", pd.Timestamp("2026-10-31T13:00"), stop),
    ]

    seen.clear()
    chunks = list(reader.read([], "ohlc(4h)", start, stop, chunksize=500))
    assert len(chunks) > 1
    _assert_bars_equal(_by_symbol(chunks), expected)
    assert _inside(seen, start, stop) and {name for name, _, _ in seen} == {"candles_1h", "candles_1m"}

    # - minute-aligned and :05-second ranges, some inside one hour, over every timeframe the `_1h` rollup divides
    rng = np.random.default_rng(7)
    first = pd.Timestamp(QUARTER_START)
    for _ in range(40):
        timeframe = str(rng.choice(["2h", "3h", "4h", "6h", "12h", "1d"]))
        low = first + pd.Timedelta(minutes=int(rng.integers(0, (QUARTER_DAYS - 10) * 1440)))
        low += pd.Timedelta(seconds=int(rng.choice([0, 5])))
        high = low + pd.Timedelta(minutes=int(rng.choice([rng.integers(1, 60), rng.integers(60, 10 * 1440)])))
        symbols = sorted(rng.choice(TWENTY, size=3, replace=False).tolist())
        seen.clear()
        got = _by_symbol([reader.read(symbols, f"ohlc({timeframe})", low, high)])
        want = _minute_resample(minutes, low, high, timeframe, COMPOSED_COLUMNS)
        want = want.filter(pc.is_in(want.column("symbol"), pa.array(symbols)))
        _assert_bars_equal(got, want)
        assert _inside(seen, low, high), (timeframe, low, high, seen)


THREE = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
THREE_DAYS = (dt.date(2026, 8, 10), 3)


@pytest.fixture
def hourly_candles(catalog):
    """Three days of 1m candles of three symbols and their `_1h` rollup; the minutes are returned."""
    minutes = _minute_candles(THREE, *THREE_DAYS, seed=1)
    _lake_candles(catalog, minutes)
    return minutes


def test_a_resampled_ohlc_read_of_every_column_leaves_out_vwap_and_twap(catalog, hourly_candles):
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    for timeframe in ("4h", "5m"):
        df = reader.read("BTCUSDT", f"ohlc({timeframe})", "2026-08-10T00:20", "2026-08-12T13:30").to_pd()
        assert list(df.columns) == COMPOSED_COLUMNS
        assert reader.schema(f"ohlc({timeframe})").names == ["timestamp", *COMPOSED_COLUMNS]
        assert set(reader.aggregations(f"ohlc({timeframe})")) == set(COMPOSED_COLUMNS)
    # - a rollup's own timeframe and the minutes are no resample: they keep the averages
    every = [c for c in LAKE_CANDLES_SCHEMA.names if c not in ("timestamp", "symbol")]
    for request in ("ohlc(1h)", "ohlc(1m)", "ohlc"):
        df = reader.read("BTCUSDT", request, "2026-08-10T00:20", "2026-08-12T13:30").to_pd()
        assert list(df.columns) == every
        assert reader.schema(request).names == ["timestamp", *every]


def test_a_resampled_ohlc_read_naming_vwap_reads_the_minutes_alone(catalog, hourly_candles, monkeypatch):
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    start, stop = pd.Timestamp("2026-08-10T00:20"), pd.Timestamp("2026-08-12T13:30")
    got = _by_symbol([reader.read(THREE, "ohlc(4h)", start, stop, columns=["close", "vwap"])])
    assert seen == [("candles_1m", start, stop)]
    _assert_bars_equal(got, _minute_resample(hourly_candles, start, stop, "4h", ["close", "vwap"]))

    seen.clear()
    reader.read(THREE, "ohlc(4h)", start, stop, columns=["close", "volume"])
    assert {name for name, _, _ in seen} == {"candles_1h", "candles_1m"}


def test_a_resample_reads_the_minutes_outside_the_rollups_span(catalog, monkeypatch):
    """The rollup holds only the middle day: the first and the last day come from the minutes."""
    minutes = _minute_candles(THREE, *THREE_DAYS, seed=2)
    _lake_candles(catalog, minutes, rolled_from=_between(minutes, "2026-08-11", "2026-08-12"))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    start, stop = pd.Timestamp("2026-08-10T00:20:05"), pd.Timestamp("2026-08-12T21:10")
    got = _by_symbol([reader.read([], "ohlc(4h)", start, stop)])
    _assert_bars_equal(got, _minute_resample(minutes, start, stop, "4h", COMPOSED_COLUMNS))
    assert sorted(seen) == [
        ("candles_1h", pd.Timestamp("2026-08-11"), pd.Timestamp("2026-08-12")),
        ("candles_1m", start, pd.Timestamp("2026-08-11")),
        ("candles_1m", pd.Timestamp("2026-08-12"), stop),
    ]


def test_a_resample_over_an_empty_rollup_reads_the_minutes(catalog, monkeypatch):
    minutes = _minute_candles(THREE, *THREE_DAYS, seed=3)
    _lake_candles(catalog, minutes, rolled_from=minutes.slice(0, 0))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    start, stop = pd.Timestamp("2026-08-10T00:20"), pd.Timestamp("2026-08-12T13:30")
    got = _by_symbol([reader.read([], "ohlc(4h)", start, stop)])
    _assert_bars_equal(got, _minute_resample(minutes, start, stop, "4h", COMPOSED_COLUMNS))
    assert seen == [("candles_1m", start, stop)]


def test_a_resample_with_zoned_bounds_reads_as_one_with_utc_bounds(catalog, hourly_candles):
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    naive = reader.read("ETHUSDT", "ohlc(4h)", "2026-08-10T00:20", "2026-08-12T13:30").to_pd()
    zoned = reader.read(
        "ETHUSDT",
        "ohlc(4h)",
        pd.Timestamp("2026-08-10T03:20", tz="Europe/Kyiv"),
        pd.Timestamp("2026-08-12T16:30", tz="Europe/Kyiv"),
    ).to_pd()
    pd.testing.assert_frame_equal(zoned, naive)


def test_a_feature_resample_takes_the_rollup_only_when_every_column_composes(catalog, lake, monkeypatch):
    _rollup(catalog, "binance_perp", "1h")
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    df = reader.read("BTCUSDT", "bar_stats(2h)", "2026-08-10T00:20", "2026-08-11T01:30").to_pd()
    # - `mean_score` averages: a feature family keeps it and reads the minutes alone
    assert list(df.columns) == list(STATS_AGGS)
    assert {name for name, _, _ in seen} == {"bar_stats_1m"}

    seen.clear()
    df = reader.read("BTCUSDT", "bar_stats(2h)", "2026-08-10T00:20", "2026-08-11T01:30", columns=["buy_volume"])
    assert df.to_pd()["buy_volume"].tolist() == [sum(range(20, 120)), sum(range(90))]
    assert sorted(seen) == [
        ("bar_stats_1h", pd.Timestamp("2026-08-10T01:00"), pd.Timestamp("2026-08-11T01:00")),
        ("bar_stats_1m", pd.Timestamp("2026-08-10T00:20"), pd.Timestamp("2026-08-10T01:00")),
        ("bar_stats_1m", pd.Timestamp("2026-08-11T01:00"), pd.Timestamp("2026-08-11T01:30")),
    ]


@pytest.mark.parametrize("rolled", [None, ("2026-08-11", "2026-08-12"), ("2026-08-10", "2026-08-13")])
def test_a_chunked_resample_window_holds_chunksize_rows_of_the_table_it_reads(catalog, monkeypatch, rolled):
    """With no rollup rows, the middle day's or all three days': a window inside the rollup's span holds `chunksize`
    of its hours, any other `chunksize` minutes."""
    minutes = _minute_candles(THREE, *THREE_DAYS, seed=4)
    _lake_candles(catalog, minutes, rolled_from=_between(minutes, *rolled) if rolled else minutes.slice(0, 0))
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    seen = _read_spy(monkeypatch)
    start, stop = pd.Timestamp("2026-08-10T00:20:05"), pd.Timestamp("2026-08-12T21:10")
    chunks = list(reader.read([], "ohlc(4h)", start, stop, chunksize=480))
    _assert_bars_equal(_by_symbol(chunks), _minute_resample(minutes, start, stop, "4h", COMPOSED_COLUMNS))
    longest = {"candles_1m": pd.Timedelta(minutes=480), "candles_1h": pd.Timedelta(hours=480)}
    assert all(high - low <= longest[name] for name, low, high in seen), seen
    assert ("candles_1h" in {name for name, _, _ in seen}) == (rolled is not None)


def test_a_read_outside_the_planned_column_chunks_is_an_error(lake, monkeypatch):
    chunk_range = iceberg._chunk_range

    def one_byte_short(chunk):
        offset, length = chunk_range(chunk)
        return offset, length - 1

    monkeypatch.setattr(iceberg, "_chunk_range", one_byte_short)
    with pytest.raises(OSError, match="outside the column chunks"):
        lake["BINANCE.UM", "SWAP"].read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-12")


def test_an_empty_range_reads_nothing(lake, monkeypatch):
    reads = _data_reads(monkeypatch)
    reader = lake["BINANCE.UM", "SWAP"]
    assert len(reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-11")) == 0
    assert sum(map(len, reader.read("BTCUSDT", "bar_stats", "2026-08-11", "2026-08-11", chunksize=30))) == 0
    assert sum(map(len, reader.read("BTCUSDT", "quotes", "2026-08-10", "2026-08-10", chunksize=4))) == 0
    assert reads == []


def test_a_range_past_the_end_of_the_table_reads_nothing(lake, monkeypatch):
    reads = _data_reads(monkeypatch)
    reader = lake["BINANCE.UM", "SWAP"]
    past = reader.read("BTCUSDT", "bar_stats", "2026-09-01", "2026-09-02").to_pd()
    assert len(past) == 0
    assert sum(map(len, reader.read("BTCUSDT", "bar_stats", "2026-09-01", "2026-09-02", chunksize=30))) == 0
    assert sum(map(len, reader.read("BTCUSDT", "quotes", "2026-09-01", None, chunksize=4))) == 0
    assert reads == []
    inside = reader.read("BTCUSDT", "bar_stats", "2026-08-10", "2026-08-11").to_pd()
    assert list(past.columns) == list(inside.columns)


def test_row_groups_without_statistics_read_as_a_whole_table_scan_reads_them(catalog, tmp_path):
    table = _create(catalog, ("binance_perp", "bar_stats_1m"), STATS_SCHEMA, _feature_props("bar_stats", "1m"))
    path = str(tmp_path / "bare.parquet")
    pq.write_table(_wide_day(DAYS[0], WIDE_SYMBOLS[:5]), path, row_group_size=200, write_statistics=False)
    assert pq.read_metadata(path).row_group(0).column(0).statistics is None
    table.add_files([path])
    reader = IcebergLakeStorage.from_catalog(catalog)["BINANCE.UM", "SWAP"]
    identifier = ("binance_perp", "bar_stats_1m")
    start, stop = pd.Timestamp("2026-08-10T00:30"), pd.Timestamp("2026-08-10T01:10")
    got = reader._read(identifier, "timestamp", ["S03USDT"], start, stop)
    expected = _today(catalog, identifier, "timestamp", ["S03USDT"], start, stop)
    assert got.num_rows == 40 and _ordered(got).equals(_ordered(expected))
