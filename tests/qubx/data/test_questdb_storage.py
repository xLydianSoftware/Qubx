import inspect
import re
import weakref
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal

import pandas as pd
import psycopg as pg
import pyarrow as pa
import pytest

from qubx.core.basics import DataType
from qubx.data.containers import RawData
from qubx.data.storages.questdb import (
    PGConnectionHelper,
    QuestDBReader,
    QuestDBStorage,
    SymbolsManifestManager,
    xLTableMetaInfo,
)
from qubx.data.storages.utils import find_column_index_in_list

FUNDING_TABLE = "binance.umswap.funding_payment"


class _StreamsRows:
    """
    ``execute_chunked`` over the fake's ``execute``: its rows handed over ``size`` at a time, no column names for an
    empty result, as a streamed query gives.
    """

    def execute_chunked(self, query: str, size: int, consume):
        names, rows = self.execute(query)
        return consume(names if rows else None, (rows[i : i + size] for i in range(0, len(rows), size)))


class FakePGC(_StreamsRows):
    """Answers exactly the SQL QuestDBReader/SymbolsManifestManager issue, honoring symbol filters.

    ``funding_rows``: (timestamp, symbol, funding_rate, funding_interval_hours) tuples — the table.
    ``manifest_rows``: (table_name, symbol, last_updated) tuples — pre-existing manifest state.
    """

    def __init__(self, funding_rows=(), manifest_rows=()):
        self.funding_rows = sorted(funding_rows)
        self.manifest_rows = list(manifest_rows)
        self.queries: list[str] = []

    @staticmethod
    def _symbol_filter(ql: str) -> set[str] | None:
        m = re.search(r"symbol\s*(?:=\s*'([^']+)'|in \(([^)]*)\))", ql)
        if m is None:
            return None
        if m.group(1):
            return {m.group(1).upper()}
        return {s.strip().strip("'").upper() for s in m.group(2).split(",")}

    def execute(self, query: str):
        self.queries.append(query)
        ql = " ".join(query.split()).lower()
        if "from tables()" in ql:
            return ["table_name"], [["_qubx_symbols_manifest"], [FUNDING_TABLE]]
        if "_qubx_symbols_manifest" in ql:
            return ["table_name", "symbol", "last_updated"], [list(r) for r in self.manifest_rows]
        if "distinct" in ql:
            m = re.search(r"where timestamp > '([^']+)'", ql)
            rows = self.funding_rows
            if m:
                floor = pd.Timestamp(m.group(1))
                rows = [r for r in rows if pd.Timestamp(r[0]) > floor]
            return ["symbol"], [[s] for s in sorted({r[1] for r in rows})]
        if f'from "{FUNDING_TABLE}"' in ql:
            wanted = self._symbol_filter(ql)
            rows = [r for r in self.funding_rows if wanted is None or r[1].upper() in wanted]
            if "limit 1" in ql:  # get_time_range's min/max UNION probe (UNION dedups equal rows)
                if not rows:
                    return ["timestamp"], []
                ts = sorted(r[0] for r in rows)
                return ["timestamp"], [[ts[0]]] if ts[0] == ts[-1] else [[ts[0]], [ts[-1]]]
            return ["timestamp", "symbol", "funding_rate", "funding_interval_hours"], [list(r) for r in rows]
        raise AssertionError(f"unexpected query: {query}")

    def execute_no_result(self, query: str) -> None:
        self.queries.append(query)


def _reader(pgc: FakePGC, manifest_symbols: set[str], threshold: int | None = None) -> QuestDBReader:
    meta = xLTableMetaInfo.decode_table_metadata(FUNDING_TABLE)
    assert meta is not None
    return QuestDBReader(
        "BINANCE.UM",
        "SWAP",
        [meta],
        pgc,
        synthetic_ohlc_timeframes_types=False,
        min_symbols_for_all_data_request=threshold,
        symbols_by_table={FUNDING_TABLE: set(manifest_symbols)},
        manifest_manager=None,  # never consulted: refresh interval far exceeds the test
        lookup_refresh_interval=timedelta(days=365),
    )


_ROWS = [
    (pd.Timestamp("2025-11-01 00:00"), "BTCUSDT", 0.0001, 8.0),
    (pd.Timestamp("2025-11-01 08:00"), "BTCUSDT", 0.0002, 8.0),
    (pd.Timestamp("2025-11-01 00:00"), "BNBUSDT", 0.0003, 8.0),
]


class TestManifestIsNotAuthority:
    """The symbols manifest is a lookup cache; a stale one must never hide rows the table holds."""

    def test_read_returns_symbols_missing_from_manifest(self):
        pgc = FakePGC(funding_rows=_ROWS)
        reader = _reader(pgc, manifest_symbols={"BNBUSDT"})  # stale: BTCUSDT not registered
        res = reader.read(["BTCUSDT", "BNBUSDT"], "funding_payment", start="2025-11-01", stop="2025-11-02")
        assert {k: len(v) for k, v in res.raws.items()} == {"BTCUSDT": 2, "BNBUSDT": 1}
        data_queries = [q for q in pgc.queries if "funding_rate" in q]
        assert any("BTCUSDT" in q and "BNBUSDT" in q for q in data_queries), "both symbols must be in the WHERE"

    def test_read_of_unknown_symbol_stays_filtered(self):
        # pre-fix an empty manifest intersection dropped the WHERE clause and scanned the whole table
        pgc = FakePGC(funding_rows=_ROWS)
        reader = _reader(pgc, manifest_symbols={"BNBUSDT"})
        res = reader.read(["BTCUSDT"], "funding_payment", start="2025-11-01", stop="2025-11-02")
        assert set(res.raws) == {"BTCUSDT"}
        data_queries = [q for q in pgc.queries if "funding_rate" in q]
        assert all("BNBUSDT" not in q for q in data_queries), "unfiltered all-data scan leaked other symbols"

    def test_get_time_range_probes_table_not_manifest(self):
        reader = _reader(FakePGC(funding_rows=_ROWS), manifest_symbols={"BNBUSDT"})
        t0, t1 = reader.get_time_range("BTCUSDT", "funding_payment")
        assert pd.Timestamp(t0) == pd.Timestamp("2025-11-01 00:00")
        assert pd.Timestamp(t1) == pd.Timestamp("2025-11-01 08:00")

    def test_get_time_range_single_row_table(self):
        reader = _reader(FakePGC(funding_rows=_ROWS[2:]), manifest_symbols={"BNBUSDT"})
        t0, t1 = reader.get_time_range("BNBUSDT", "funding_payment")
        assert pd.Timestamp(t0) == pd.Timestamp(t1) == pd.Timestamp("2025-11-01 00:00")

    def test_get_time_range_absent_symbol_raises(self):
        reader = _reader(FakePGC(funding_rows=_ROWS), manifest_symbols={"BNBUSDT"})
        with pytest.raises(ValueError, match="NOPEUSDT"):
            reader.get_time_range("NOPEUSDT", "funding_payment")


class TestManifestRefreshSeesBackfills:
    def test_stale_refresh_discovers_backfilled_symbols(self):
        # BTCUSDT rows were backfilled: their DATA timestamps predate the manifest watermark,
        # so the old incremental refresh (WHERE timestamp > last_updated) could never see them.
        watermark = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=3)
        rows = [
            (watermark - pd.Timedelta(days=300), "BTCUSDT", 0.0001, 8.0),
            (watermark - pd.Timedelta(days=1), "ETHUSDT", 0.0001, 8.0),
        ]
        pgc = FakePGC(funding_rows=rows, manifest_rows=[(FUNDING_TABLE, "ETHUSDT", watermark.to_pydatetime())])
        mgr = SymbolsManifestManager(pgc, cache_ttl=timedelta(hours=24))
        meta = xLTableMetaInfo.decode_table_metadata(FUNDING_TABLE)
        assert meta is not None
        out = mgr.get_symbols_for_tables([meta])
        assert out[FUNDING_TABLE] == {"BTCUSDT", "ETHUSDT"}
        inserts = [q for q in pgc.queries if q.startswith("INSERT")]
        assert any("BTCUSDT" in q for q in inserts), "discovered symbol must be persisted to the manifest"


class TestQuestDbStorages:
    def test_xldecoding(self):
        x1 = xLTableMetaInfo.decode_table_metadata("gateio.swap.candles_1m")
        assert x1 is not None
        assert x1.exchange == "GATEIO.F"
        assert x1.market_type == "SWAP"
        assert x1.dtype == DataType.OHLC
        assert x1.data_timeframe == "1m"

        x2 = xLTableMetaInfo.decode_table_metadata("any_custom_table")
        assert x2 is None

        x3 = xLTableMetaInfo.decode_table_metadata("binance.umswap.funding_payment")
        assert x3 is not None
        assert x3.exchange == "BINANCE.UM"
        assert x3.market_type == "SWAP"
        assert x3.dtype == DataType.FUNDING_PAYMENT
        assert x3.data_timeframe is None

        x4 = xLTableMetaInfo.decode_table_metadata("test1.universe.factors")
        assert x4 is not None
        assert x4.exchange == "TEST1"
        assert x4.market_type == "UNIVERSE"
        assert x4.dtype == DataType.RECORD
        assert x4.alias_for_record_type == "factors"


class _OhlcPGC(_StreamsRows):
    """Answers the OHLC aggregation and column probe; records which table each data query hit."""

    def __init__(self, columns: dict[str, list[str]]):
        self.columns = columns
        self.queries: list[str] = []

    def execute(self, query: str):
        self.queries.append(query)
        m = re.search(r'from "([^"]+)"', query, re.IGNORECASE)
        assert m is not None, query
        if "limit 0" in query.lower():
            return self.columns[m.group(1)], []
        return ["timestamp", "symbol", "open", "high", "low", "close", "volume"], []


_UMSWAP_BARS = {
    "binance.umswap.ohlc_1m": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "volume_notional"],
    "binance.umswap.ohlc_1d": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "volume_notional"],
    "binance.umswap.ohlc_1h": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "volume_notional"],
    "binance.umswap.candles_1m": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "quote_volume"],
    "binance.umswap.ohlc_15m": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "volume_notional"],
    "binance.umswap.candles_1h": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "quote_volume"],
    "binance.umswap.candles_1d": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "quote_volume"],
    "binance.umswap.candles_15m": ["timestamp", "symbol", "open", "high", "low", "close", "volume", "quote_volume"],
}


def _bar_reader(tables: list[str], synthetic: bool = True, pgc=None) -> QuestDBReader:
    metas = [xLTableMetaInfo.decode_table_metadata(t) for t in tables]
    return QuestDBReader(
        "BINANCE.UM",
        "SWAP",
        metas,  # type: ignore[arg-type]
        pgc or _OhlcPGC(_UMSWAP_BARS),
        synthetic_ohlc_timeframes_types=synthetic,
        min_symbols_for_all_data_request=50,
        symbols_by_table={t: {"BTCUSDT"} for t in tables},
        manifest_manager=None,
        lookup_refresh_interval=timedelta(days=365),
    )


def _picked(reader: QuestDBReader, dtype: str) -> str:
    return reader._dtype_lookup[dtype][1].table_name


class TestBarTableSelection:
    # - the order QuantLab's tables() returned in production: candles_15m last
    _PROD_ORDER = list(_UMSWAP_BARS)

    @pytest.mark.parametrize("order", [_PROD_ORDER, list(reversed(_PROD_ORDER)), sorted(_PROD_ORDER)])
    def test_exact_timeframe_candles_table_wins_in_any_order(self, order):
        reader = _bar_reader(order)
        assert _picked(reader, "ohlc(1min)") == "binance.umswap.candles_1m"
        assert _picked(reader, "ohlc(15min)") == "binance.umswap.candles_15m"
        assert _picked(reader, "ohlc(1h)") == "binance.umswap.candles_1h"
        assert _picked(reader, "ohlc(1d)") == "binance.umswap.candles_1d"

    @pytest.mark.parametrize("order", [_PROD_ORDER, list(reversed(_PROD_ORDER))])
    def test_resampled_timeframe_uses_finest_dividing_table(self, order):
        reader = _bar_reader(order)
        assert _picked(reader, "ohlc(5min)") == "binance.umswap.candles_1m"
        assert _picked(reader, "ohlc(30min)") == "binance.umswap.candles_1m"
        assert _picked(reader, "ohlc(4h)") == "binance.umswap.candles_1m"
        assert _picked(reader, "ohlc(1w)") == "binance.umswap.candles_1m"

    def test_xdata_like_tables_resample_from_1m(self):
        # - only ohlc_1m/ohlc_15m: exact 15min hits ohlc_15m, coarser frames resample the finest table
        reader = _bar_reader(["binance.umswap.ohlc_15m", "binance.umswap.ohlc_1m"])
        assert _picked(reader, "ohlc(15min)") == "binance.umswap.ohlc_15m"
        assert _picked(reader, "ohlc(1h)") == "binance.umswap.ohlc_1m"
        assert _picked(reader, "ohlc(1d)") == "binance.umswap.ohlc_1m"

    def test_divisor_preferred_over_non_divisor(self):
        tables = ["binance.umswap.candles_1m", "binance.umswap.candles_2h"]
        reader = _bar_reader(tables, pgc=_OhlcPGC({t: _UMSWAP_BARS["binance.umswap.candles_1m"] for t in tables}))
        assert _picked(reader, "ohlc(3h)") == "binance.umswap.candles_1m"
        assert _picked(reader, "ohlc(4h)") == "binance.umswap.candles_1m"
        reader = _bar_reader(
            ["binance.umswap.candles_2h", "binance.umswap.candles_3h"],
            pgc=_OhlcPGC(
                {
                    t: _UMSWAP_BARS["binance.umswap.candles_1m"]
                    for t in ["binance.umswap.candles_2h", "binance.umswap.candles_3h"]
                }
            ),
        )
        assert _picked(reader, "ohlc(4h)") == "binance.umswap.candles_2h"

    def test_candles_preferred_over_ohlc_kernel_tables(self):
        # - only ohlc_1h at the exact timeframe: candles_15m still serves ohlc(1h), keeping quote_volume
        tables = ["binance.umswap.candles_15m", "binance.umswap.ohlc_1h"]
        for order in (tables, list(reversed(tables))):
            assert _picked(_bar_reader(order), "ohlc(1h)") == "binance.umswap.candles_15m"

    def test_ohlc_kernel_tables_used_when_no_candles(self):
        reader = _bar_reader(["binance.umswap.ohlc_1m", "binance.umswap.ohlc_1h"])
        assert _picked(reader, "ohlc(1h)") == "binance.umswap.ohlc_1h"
        assert _picked(reader, "ohlc(4h)") == "binance.umswap.ohlc_1m"

    def test_symbols_lookup_follows_same_rule(self):
        reader = _bar_reader(self._PROD_ORDER)
        assert reader._symbols_lookup["BTCUSDT"]["ohlc(1h)"].table_name == "binance.umswap.candles_1h"

    def test_non_synthetic_mode_exact_keys_prefer_candles(self):
        reader = _bar_reader(["binance.umswap.candles_1h", "binance.umswap.ohlc_1h"], synthetic=False)
        assert _picked(reader, "ohlc(1h)") == "binance.umswap.candles_1h"

    def test_read_queries_chosen_table(self):
        pgc = _OhlcPGC(_UMSWAP_BARS)
        reader = _bar_reader(self._PROD_ORDER, pgc=pgc)
        reader.read(["BTCUSDT"], "ohlc(1h)", start="2026-10-01", stop="2026-10-02")
        data_q = [q for q in pgc.queries if "limit 0" not in q.lower()]
        assert len(data_q) == 1 and 'from "binance.umswap.candles_1h"' in data_q[0]
        assert "SAMPLE by 1h" in data_q[0]


class _IntervalTablePGC(_StreamsRows):
    """
    Answers SELECT * on one table of 1-minute rows, honoring the timestamp bounds and the symbol filter.
    """

    def __init__(self, table: str, rows: list[tuple]):
        self.table = table
        self.rows = rows
        self.queries: list[str] = []

    def execute(self, query: str):
        self.queries.append(query)
        assert f'from "{self.table}"' in query.lower(), query
        lo = re.search(r"timestamp >= '([^']+)'", query)
        hi = re.search(r"timestamp < '([^']+)'", query)
        wanted = FakePGC._symbol_filter(query.lower())
        rows = [
            list(r)
            for r in self.rows
            if (lo is None or r[0] >= pd.Timestamp(lo.group(1)))
            and (hi is None or r[0] < pd.Timestamp(hi.group(1)))
            and (wanted is None or r[1] in wanted)
        ]
        return ["timestamp", "symbol", "value"], rows


class TestChunkedReadOfIntervalType:
    _TABLE = "binance.umswap.basis_1m"

    def _reader(self) -> QuestDBReader:
        times = pd.date_range("2024-01-01", "2024-01-04", freq="1min", inclusive="left")
        rows = [(t, s, float(i)) for i, t in enumerate(times) for s in ("BTCUSDT", "ETHUSDT")]
        return QuestDBReader(
            "BINANCE.UM",
            "SWAP",
            [xLTableMetaInfo.decode_table_metadata(self._TABLE)],  # type: ignore[list-item]
            _IntervalTablePGC(self._TABLE, rows),
            synthetic_ohlc_timeframes_types=False,
            min_symbols_for_all_data_request=50,
            symbols_by_table={self._TABLE: {"BTCUSDT", "ETHUSDT"}},
            manifest_manager=None,
            lookup_refresh_interval=timedelta(days=365),
        )

    @staticmethod
    def _rows(raws) -> list[tuple]:
        return sorted((raw.data_id, *row.values()) for raw in raws for row in raw.data.to_pylist())

    def test_chunked_read_is_cut_by_the_interval_and_returns_the_same_rows(self):
        reader = self._reader()
        ids, start, stop = ["BTCUSDT", "ETHUSDT"], "2024-01-01", "2024-01-04"

        whole = self._rows(reader.read(ids, "basis(1min)", start, stop))
        chunks = list(reader.read(ids, "basis(1min)", start, stop, chunksize=1000))

        # - 4320 minutes in windows of 1000 minutes, the short tail merged into the last one
        assert len(chunks) == 4
        assert len(whole) == 2 * 4320
        assert self._rows(raw for chunk in chunks for raw in chunk) == whole


_MANY = [f"S{i:03d}USDT" for i in range(600)]


class TestNamedSymbolsFilteredInSql:
    _ROWS = [(pd.Timestamp("2025-11-01"), s, 0.0001, 8.0) for s in _MANY]

    def _read(self, ids: list[str], threshold: int | None) -> tuple[set[str], set[str] | None]:
        pgc = FakePGC(funding_rows=self._ROWS)
        res = _reader(pgc, set(_MANY), threshold=threshold).read(ids, "funding_payment", "2025-11-01", "2025-11-02")
        (query,) = [q for q in pgc.queries if "funding_rate" in q]
        return set(res.raws), FakePGC._symbol_filter(" ".join(query.split()).lower())

    @pytest.mark.parametrize("n", [1, 10, 49, 50, 100, 500, 600])
    def test_named_list_of_any_length_is_filtered_in_sql(self, n):
        got, in_sql = self._read(_MANY[:n], threshold=None)
        assert got == set(_MANY[:n])
        assert in_sql == set(_MANY[:n])

    def test_empty_list_reads_every_symbol_unfiltered(self):
        got, in_sql = self._read([], threshold=None)
        assert got == set(_MANY)
        assert in_sql is None

    @pytest.mark.parametrize("n, filtered", [(1, True), (49, True), (50, False), (100, False), (600, False)])
    def test_threshold_when_set_reads_every_symbol_and_keeps_the_named(self, n, filtered):
        got, in_sql = self._read(_MANY[:n], threshold=50)
        assert got == set(_MANY[:n])
        assert in_sql == (set(_MANY[:n]) if filtered else None)

    def test_storage_sets_no_threshold_by_default(self):
        param = inspect.signature(QuestDBStorage.__init__).parameters["min_symbols_for_all_data_request"]
        assert param.default is None


def _converted_at_once(columns: list[str], rows: list, symbols: set[str], data_id) -> dict:
    """What the reader returned before it streamed: every row converted at once, one conversion per symbol."""
    idx = find_column_index_in_list(columns, "symbol", "asset")
    split = defaultdict(list)
    for r in rows:
        if not symbols or r[idx] in symbols:
            split[r[idx]].append(r)

    def _batch(rs):
        if not rs:
            return pa.RecordBatch.from_pydict({c: [] for c in columns})
        return pa.RecordBatch.from_pydict(dict(zip(columns, zip(*rs))))

    if isinstance(data_id, str):
        return {data_id: _batch(split.get(data_id, []))}
    return {k: _batch(v) for k, v in split.items()}


class _TablePGC(_StreamsRows):
    """One table's rows in arrival order: answers its data query, honoring a symbol or asset filter."""

    def __init__(self, columns: list[str], rows: list[tuple]):
        self.columns, self.rows = columns, rows
        self.queries: list[str] = []

    def execute(self, query: str):
        self.queries.append(query)
        if "limit 0" in query.lower():
            return self.columns, []
        m = re.search(r"(?:symbol|asset) in \(([^)]*)\)", query)
        wanted = {s.strip().strip("'") for s in m.group(1).split(",")} if m else None
        idx = find_column_index_in_list(self.columns, "symbol", "asset")
        return self.columns, [r for r in self.rows if wanted is None or r[idx] in wanted]


def _arrival(symbols: list[str], n_times: int) -> list[tuple]:
    """
    (time, symbol, t, k) in the order a parallel SAMPLE BY returns rows: time by time, the symbols of a time in a
    different order each time, the last symbol only from half way.
    """
    rows = []
    for t in range(n_times):
        for j in range(len(symbols)):
            k = (j + t) % len(symbols)
            if not (k == len(symbols) - 1 and t < n_times // 2):
                rows.append((pd.Timestamp("2025-11-01") + pd.Timedelta(minutes=t), symbols[k], t, k))
    return rows


# - not in alphabetical order: a read keeps the order symbols first arrive in
_SYMBS = ["SOLUSDT", "BTCUSDT", "XRPUSDT", "ETHUSDT"]


def _ohlc_row(ts, s, t, k):
    # - quote_volume is null before t=5 (a chunk that infers null) and always null for SOLUSDT
    qv = None if t < 5 or s == "SOLUSDT" else 1e6 + t
    return (ts, s, 1.0 + t, 2.0 + t, 0.5 + t, 1.5 + t, 10.0 * k, qv, t * 3, 0.1 * t, 0.2 * t)


def _orderbook_row(ts, s, t, k):
    return (ts, s, (t % 5) - 2, 100.0 + t + k, None if (t + k) % 7 == 0 else 1.0 + k)


def _fundamental_row(ts, s, t, k):
    return (ts, s.removesuffix("USDT"), ["market_cap", "volume"][t % 2], None if s == "XRPUSDT" else 1e9 * (k + 1) + t)


def _generic_row(ts, s, t, k):
    return (
        ts,
        s,
        None if t % 3 == 0 else float(t),  # - sparse doubles
        t * 10 + k,  # - long
        f"v{t % 4}",  # - string
        t % 2 == 0,  # - boolean
        None if s == "ETHUSDT" else Decimal(f"{k + 1}{t}.25") if k else Decimal("1.50"),  # - decimal: digits per symbol
        [] if s == "XRPUSDT" else [float(t), float(k)],  # - array; XRPUSDT's only empty ones
        None,  # - never a value
    )


_DATA_TYPES = {
    "ohlc": (
        "binance.umswap.candles_1m",
        "ohlc(1m)",
        "symbol",
        ["timestamp", "symbol", "open", "high", "low", "close", "volume", "quote_volume", "count"]
        + ["taker_buy_volume", "taker_buy_quote_volume"],
        _ohlc_row,
    ),
    "orderbook": (
        "binance.umswap.orderbooks",
        "orderbook",
        "symbol",
        ["timestamp", "symbol", "level", "price", "size"],
        _orderbook_row,
    ),
    "fundamental": (
        "coingecko.fundamental.fundamental",
        "fundamental",
        "asset",
        ["timestamp", "asset", "metric", "value"],
        _fundamental_row,
    ),
    "generic": (
        "binance.umswap.flow_1m",
        "flow(1m)",
        "symbol",
        ["timestamp", "symbol", "f", "n", "tag", "flag", "dec", "arr", "empty"],
        _generic_row,
    ),
}


class TestChunkedReadReturnsWhatOneConversionDid:
    """Rows streamed and converted chunk by chunk give the columns, Arrow types and values of one conversion of all."""

    def _setup(self, kind: str, chunk: int, threshold: int | None = None):
        table, dtype, col, columns, row = _DATA_TYPES[kind]
        symbols = [s.removesuffix("USDT") for s in _SYMBS] if col == "asset" else _SYMBS
        rows = [row(*a) for a in _arrival(_SYMBS, 40)]
        meta = xLTableMetaInfo.decode_table_metadata(table)
        assert meta is not None
        pgc = _TablePGC(columns, rows)
        reader = QuestDBReader(
            meta.exchange,
            meta.market_type,
            [meta],
            pgc,  # type: ignore[arg-type]
            synthetic_ohlc_timeframes_types=False,
            min_symbols_for_all_data_request=threshold,
            symbols_by_table={table: set(symbols)},
            manifest_manager=None,  # type: ignore[arg-type]
            lookup_refresh_interval=timedelta(days=365),
            symbol_column_name=col,
        )
        reader._fetch_chunk_rows = chunk
        return reader, dtype, columns, rows, symbols

    @staticmethod
    def _got(res) -> dict:
        if isinstance(res, RawData):
            return {res.data_id: res.data}
        return {k: v.data for k, v in res.raws.items()}

    @pytest.mark.parametrize("kind", list(_DATA_TYPES))
    @pytest.mark.parametrize("chunk", [1, 7, 50, 10_000])
    @pytest.mark.parametrize("threshold", [None, 2])
    def test_same_symbols_order_columns_types_and_values(self, kind, chunk, threshold):
        reader, dtype, columns, rows, symbols = self._setup(kind, chunk, threshold)
        for ids in [symbols[0], symbols[-1], symbols[0].lower(), "NOPE", [symbols[1]], symbols[1:3], symbols, []]:
            req = {s.upper() for s in ([ids] if isinstance(ids, str) else ids)}
            in_sql = req and (threshold is None or len(req) < threshold)
            got = self._got(reader.read(ids, dtype, "2025-11-01", "2025-11-02"))
            want = _converted_at_once(columns, [r for r in rows if not in_sql or r[1] in req], req, ids)
            assert list(got) == list(want), (kind, ids)
            for k in want:
                assert got[k].schema == want[k].schema, (kind, ids, k)
                assert got[k].equals(want[k]), (kind, ids, k)


class TestEmptyRead:
    def _read(self, ids):
        reader, dtype, columns, _, _ = TestChunkedReadReturnsWhatOneConversionDid()._setup("ohlc", 7)
        res = reader.read(ids, dtype, "2025-11-01", "2025-11-02")
        data_queries = [q for q in reader.pgc.queries if "limit 0" not in q.lower()]  # type: ignore[attr-defined]
        return res, data_queries, columns

    def test_single_symbol_runs_the_query_again_for_its_columns(self):
        res, queries, columns = self._read("ADAUSDT")
        assert isinstance(res, RawData) and len(res) == 0
        assert res.data.schema.names == columns
        assert len(queries) == 2 and queries[0] == queries[1]

    def test_list_of_symbols_runs_the_query_once(self):
        res, queries, _ = self._read(["ADAUSDT", "DOGEUSDT"])
        assert res.raws == {}
        assert len(queries) == 1


class TestSymbolBatchHoldsItsOwnRows:
    @staticmethod
    def _spans(batch: pa.RecordBatch) -> list[tuple[int, int]]:
        return [(b.address, b.address + b.size) for c in batch.columns for b in c.buffers() if b is not None and b.size]

    @pytest.mark.parametrize("kind", list(_DATA_TYPES))
    def test_batch_of_rows_from_several_chunks_shares_no_memory_with_another_symbol(self, kind):
        reader, dtype, _, rows, _ = TestChunkedReadReturnsWhatOneConversionDid()._setup(kind, 7)
        res = reader.read([], dtype, "2025-11-01", "2025-11-02")
        assert sum(len(r) for r in res.raws.values()) == len(rows)
        spans = {k: self._spans(r.data) for k, r in res.raws.items()}
        for a in spans:
            for b in spans:
                if a < b:
                    assert not any(s0 < e1 and s1 < e0 for s0, e0 in spans[a] for s1, e1 in spans[b]), (kind, a, b)


class _Rows(list):
    """A chunk of rows whose release a test can watch."""

    __slots__ = ("__weakref__",)


class _WatchedPGC(_TablePGC):
    """Streams the table's rows and records the most chunks the reader held at once."""

    held_most = 0
    chunks = 0

    def execute_chunked(self, query: str, size: int, consume):
        names, rows = self.execute(query)
        refs: list[weakref.ref] = []

        def _chunks():
            for i in range(0, len(rows), size):
                self.held_most = max(self.held_most, sum(r() is not None for r in refs))
                chunk = _Rows(rows[i : i + size])
                refs.append(weakref.ref(chunk))
                self.chunks += 1
                yield chunk
                del chunk

        return consume(names if rows else None, _chunks())


class TestReadHoldsOneChunkOfRows:
    def test_reader_frees_each_chunk_of_rows_before_the_next(self):
        table, dtype, _, columns, row = _DATA_TYPES["ohlc"]
        pgc = _WatchedPGC(columns, [row(*a) for a in _arrival(_SYMBS, 200)])
        meta = xLTableMetaInfo.decode_table_metadata(table)
        reader = QuestDBReader(
            "BINANCE.UM",
            "SWAP",
            [meta],  # type: ignore[list-item]
            pgc,  # type: ignore[arg-type]
            synthetic_ohlc_timeframes_types=False,
            min_symbols_for_all_data_request=None,
            symbols_by_table={table: set(_SYMBS)},
            manifest_manager=None,  # type: ignore[arg-type]
            lookup_refresh_interval=timedelta(days=365),
        )
        reader._fetch_chunk_rows = 10
        res = reader.read([], dtype, "2025-11-01", "2025-11-02")
        assert sum(len(r) for r in res.raws.values()) == len(pgc.rows)
        assert pgc.chunks == 70
        # - the chunk being converted is the only one the reader still holds when the next arrives
        assert pgc.held_most <= 1


class _Col:
    def __init__(self, name: str):
        self.name = name


class _Row:
    """A streamed row whose release a test can watch."""

    __slots__ = ("values", "__weakref__")

    def __init__(self, values: tuple):
        self.values = values


class _FakeConnection:
    """psycopg connection serving one result. ``drops``: per query run, the row at which the connection is lost."""

    def __init__(self, names: list[str], rows: list[tuple], drops: list[int | None] | None = None):
        self.names, self.rows, self.drops = names, rows, list(drops or [])
        self.streams = self.closed_streams = self.executes = 0
        self.stream_sizes: list[int] = []
        self.make_row = lambda r: r

    def cursor(self):
        return _FakeCursor(self)

    def close(self):
        pass


class _FakeCursor:
    def __init__(self, conn: _FakeConnection):
        self.conn, self.description, self._rows = conn, None, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def stream(self, query: str, size: int):
        # - like psycopg: names only once a row arrives
        conn = self.conn
        conn.streams += 1
        conn.stream_sizes.append(size)
        drop = conn.drops.pop(0) if conn.drops else None
        try:
            for i, r in enumerate(conn.rows):
                if i == drop:
                    raise pg.OperationalError("server closed the connection unexpectedly")
                self.description = [_Col(n) for n in conn.names]
                yield conn.make_row(r)
        finally:
            conn.closed_streams += 1

    def execute(self, query: str):
        self.conn.executes += 1
        self.description = [_Col(n) for n in self.conn.names]
        self._rows = list(self.conn.rows)

    def fetchall(self):
        return self._rows


def _helper(conn: _FakeConnection) -> PGConnectionHelper:
    # - unconnected, as after unpickling: connects on first use
    helper = PGConnectionHelper.__new__(PGConnectionHelper)
    helper._connection = None
    helper.connects = 0  # type: ignore[attr-defined]

    def _connect():
        helper.connects += 1  # type: ignore[attr-defined]
        helper._connection = conn  # type: ignore[assignment]

    helper._connect = _connect  # type: ignore[method-assign]
    return helper


class TestExecuteChunked:
    _NAMES = ["timestamp", "symbol", "value"]
    _ROWS = [(pd.Timestamp("2025-11-01") + pd.Timedelta(minutes=i), "BTCUSDT", float(i)) for i in range(10)]

    @staticmethod
    def _collect(names, chunks):
        return names, [list(c) for c in chunks]

    def test_rows_come_in_chunks_of_size_with_their_names(self, monkeypatch):
        monkeypatch.setattr(pg.capabilities, "has_stream_chunked", lambda check=False: True)
        conn = _FakeConnection(self._NAMES, self._ROWS)
        helper = _helper(conn)
        names, chunks = helper.execute_chunked("q", 4, self._collect)
        assert names == self._NAMES
        assert [len(c) for c in chunks] == [4, 4, 2]
        assert [r for c in chunks for r in c] == self._ROWS
        assert conn.stream_sizes == [4]
        assert helper.connects == 1  # type: ignore[attr-defined]

    def test_libpq_without_chunked_rows_streams_row_by_row(self, monkeypatch):
        # - libpq before 17, as psycopg-binary's Windows wheels bundle: the server's rows come one at a time
        monkeypatch.setattr(pg.capabilities, "has_stream_chunked", lambda check=False: False)
        conn = _FakeConnection(self._NAMES, self._ROWS)
        names, chunks = _helper(conn).execute_chunked("q", 4, self._collect)
        assert conn.stream_sizes == [1]
        assert [len(c) for c in chunks] == [4, 4, 2]
        assert [r for c in chunks for r in c] == self._ROWS

    def test_empty_result_runs_once_and_has_no_column_names(self):
        conn = _FakeConnection(self._NAMES, [])
        names, chunks = _helper(conn).execute_chunked("q", 4, self._collect)
        assert names is None and chunks == []
        assert conn.streams == 1 and conn.executes == 0

    def test_a_chunk_is_freed_once_handed_over(self, monkeypatch):
        monkeypatch.setattr(pg.capabilities, "has_stream_chunked", lambda check=False: True)
        conn = _FakeConnection(self._NAMES, self._ROWS)
        conn.make_row = _Row

        def _consume(names, chunks):
            alive, refs = [], []
            for chunk in chunks:
                alive.append(sum(r() is not None for r in refs))
                refs = [weakref.ref(r) for r in chunk]
            return alive

        # - the first chunk too: nothing but the reader holds a chunk once it is handed over
        assert _helper(conn).execute_chunked("q", 4, _consume) == [0, 0, 0]

    def test_lost_connection_reruns_the_query_and_consume(self):
        conn = _FakeConnection(self._NAMES, self._ROWS, drops=[6])
        helper = _helper(conn)
        calls = []

        def _consume(names, chunks):
            calls.append(1)
            return [r for c in chunks for r in c]

        assert helper.execute_chunked("q", 4, _consume) == self._ROWS
        assert len(calls) == 2 and conn.streams == 2
        assert helper.connects == 2  # type: ignore[attr-defined]

    def test_error_in_consume_ends_the_stream_and_is_not_retried(self):
        conn = _FakeConnection(self._NAMES, self._ROWS)

        def _consume(names, chunks):
            next(chunks)
            raise ValueError("bad row")

        with pytest.raises(ValueError, match="bad row") as err:
            _helper(conn).execute_chunked("q", 4, _consume)
        # - ``err`` keeps the traceback's frames, and so the stream, alive: it was closed, not dropped
        assert err.traceback
        assert conn.streams == 1 and conn.closed_streams == 1

    def test_gives_up_after_the_reconnect_tries(self):
        conn = _FakeConnection(self._NAMES, self._ROWS, drops=[0] * 10)
        with pytest.raises(pg.OperationalError, match="failed 5 times"):
            _helper(conn).execute_chunked("q", 4, self._collect)
        assert conn.streams == 5
