"""
Dukascopy storage: FX, metals, indices and CFDs from the free `.bi5` feed.

Bars come from the candle files, quotes from the tick files. Both are cached to parquet.

    storage = StorageRegistry.get("dukascopy::~/data/dukas/")
    reader = storage["DUKASCOPY", "FX"]
    reader.read("EURUSD", "ohlc(1h)", "2024-01-01", "2024-02-01").to_pd()             # - mid
    reader.read("EURUSD", "ohlc(1h)", "2024-01-01", "2024-02-01", side="bid")
    reader.read("EURUSD", "quote", "2024-03-05", "2024-03-06").to_pd()                # - ticks

`side` is "mid" by default, or "bid" / "ask". `StorageRegistry.get("dukascopy::<path>", side="bid")`
changes the default for that storage; a `side` given to `read()` wins over it.

Mid is the average of the bid and ask candles, which costs two requests per file and two cached
copies; bid and ask are each cached once and the mid is computed from them. The average is an
approximation: a true mid high needs the ticks, because the bid high and the ask high can fall on
different ticks within the bar. Volume is the sum of the two sides.

Feed layout. All times UTC. The month in the path is 0-indexed.

    {SYM}/{Y}/{M}/{D}/{H}h_ticks.bi5           one hour of ticks, 20 bytes each, >3i2f
    {SYM}/{Y}/{M}/{D}/BID_candles_min_1.bi5    one day of 1-minute bars, 24 bytes each, >5if
    {SYM}/{Y}/{M}/BID_candles_hour_1.bi5       one month of hourly bars
    {SYM}/{Y}/BID_candles_day_1.bi5            one year of daily bars

Candle record: offset, open, close, low, high, volume. Close is the second field, not the fourth.
Tick record: offset, ask, bid, ask volume, bid volume. Ask is the second field.
Prices are integers scaled by the instrument's point.

Bars use the candle files because a year of 1-minute bars is 365 requests there against 8,760 from
ticks; one day of EURUSD ticks measured 117 seconds. Ticks are fetched only for a `quote` read.

The feed limits requests the way a token bucket does. Measured 2026-09-21: after 300 seconds idle,
60 files 8 at a time were served clean in 68 seconds (0.88 req/s), so the allowance is at least 60;
600 requests at 0.176 req/s ran clean and 40 requests at 0.25 req/s ran clean for 158 seconds only,
so the refill rate is between those two. Spending the allowance gets every further request refused
with 503 until it recovers; one block cleared in 109 seconds. `requests_per_second` defaults to 0.2
and `burst` to 60. A higher rate does not make a wide read faster - it spends the time in backoff
pauses instead.

Files are fetched several at a time. One file takes 4 to 10 seconds and 8 concurrent requests are
answered in parallel, so workers cover that wait while the shared `TokenBucketRateLimiter` holds the
average at `requests_per_second`. A 429 or 503 starts one `cooldown` pause that every thread waits
out, counted once however many workers are refused at the same instant. A file the feed keeps
refusing raises `FeedRefused` instead of being skipped, so a frame with a hole never reaches the
cache.

Requests carry a browser User-Agent. Without one the feed answers 429 after 45 to 60 requests. A
Referer or an Accept instead of it makes no difference; the User-Agent alone ran 200 requests clean
and all three headers ran 600.

Bars the market never traded are dropped at decode time: the feed pads a closed session with the
last price at zero volume. The FX week runs Sunday 21:00 UTC to Friday 21:00 UTC, so a 1-minute
month arrives about a third shorter than 1440 rows a day, with a gap over every weekend.

The point is 1e-5 for FX, 1e-3 for JPY crosses and metals. Other instruments raise unless passed
`point=` or added to POINTS. A wrong point scales every price by 100.
"""

from __future__ import annotations

import json
import lzma
import os
import struct
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qubx import logger
from qubx.core.basics import DataType
from qubx.data.cache import CachedReader, ParquetCache
from qubx.data.containers import RawData, RawMultiData
from qubx.data.registry import storage
from qubx.data.storage import IReader, IStorage, Transformable
from qubx.utils.misc import get_local_data_cache_folder
from qubx.utils.rate_limiter import TokenBucketRateLimiter

# - the direct host. www.dukascopy.com/datafeed answers with a 302 to this one, so going through it
# - costs an extra request per file and has been seen to time out; https on this host does not serve.
BASE_URL = "http://datafeed.dukascopy.com/datafeed"

# - Measured 2026-09-20, one header at a time, 0.5s spacing after a quiet period: no headers 429 at
# - request 45, Referer only 429 at 74, Accept only 429 at 60, User-Agent only 200 requests clean.
# - The throttle keys on the User-Agent, not on a rate. Referer is kept because the catalogue
# - endpoint 403s without it.
DATAFEED_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.dukascopy.com/",
}

TICK_FMT, TICK_SIZE = ">3i2f", 20
CANDLE_FMT, CANDLE_SIZE = ">5if", 24

EXCHANGE = "DUKASCOPY"

# - default price point per market type; None means it must be given explicitly
MARKET_POINTS: dict[str, float | None] = {"FX": 1e-5, "METAL": 1e-3, "INDEX": None, "STOCK": None, "CFD": None}
MARKET_TYPES = tuple(MARKET_POINTS)

# - per-symbol overrides. EURUSD and USDJPY checked back to 2004: the feed has no 4-digit era, so
# - one value per symbol covers the whole history.
POINTS: dict[str, float] = {
    "USDJPY": 1e-3,
    "EURJPY": 1e-3,
    "GBPJPY": 1e-3,
    "AUDJPY": 1e-3,
    "CADJPY": 1e-3,
    "CHFJPY": 1e-3,
    "NZDJPY": 1e-3,
    "XAUUSD": 1e-3,
    "XAGUSD": 1e-3,
}

# - timeframes published as candle files, and the period each file covers
NATIVE: dict[str, tuple[str, str]] = {
    "1Min": ("candles_min_1", "day"),
    "1h": ("candles_hour_1", "month"),
    "1d": ("candles_day_1", "year"),
}
NATIVE_STEP = {"1Min": timedelta(minutes=1), "1h": timedelta(hours=1), "1d": timedelta(days=1)}

# - what to rebuild a period from when its own file is not published yet
FINER = {"1d": "1h", "1h": "1Min"}


CATALOGUE_URL = "https://freeserv.dukascopy.com/2.0/index.php?path=common/instruments"
CATALOGUE_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.dukascopy.com/"}


class _DukasInstruments:
    """
    Dukascopy's instrument catalogue: 1,604 entries keyed by the datafeed symbol.

    Fetched once and kept as JSON next to the parquet cache. Each entry carries `description`,
    `pipValue` and `history_start_tick` (epoch ms).

    `point` is `pipValue / 10`. That holds for EURUSD, USDJPY and XAUUSD, checked against prices
    decoded from the tick files; it is not checked on an index or a stock. POINTS still wins.
    """

    def __init__(self, path: Path, ttl_days: int = 30) -> None:
        self._file = path / "instruments.json"
        self._ttl = ttl_days * 86400
        self._by_symbol: dict[str, dict] | None = None

    def load(self) -> dict[str, dict]:
        if self._by_symbol is not None:
            return self._by_symbol
        raw = self._from_disk() or self._from_feed()
        self._by_symbol = {}
        for entry in (raw or {}).get("instruments", {}).values():
            name = entry.get("historical_filename")
            if name:
                self._by_symbol[name.upper()] = entry
        return self._by_symbol

    def _from_disk(self) -> dict | None:
        try:
            if time.time() - self._file.stat().st_mtime < self._ttl:
                return json.loads(self._file.read_text())
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def _from_feed(self) -> dict | None:
        try:
            request = urllib.request.Request(CATALOGUE_URL, headers=CATALOGUE_HEADERS)
            with urllib.request.urlopen(request, timeout=30) as response:
                text = response.read().decode()
            body = json.loads(text[text.index("(") + 1 : text.rindex(")")])
        except Exception as e:
            logger.warning(f"[Dukascopy] instrument catalogue unavailable: {e}")
            return None
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(json.dumps(body))
        except OSError:
            pass
        return body

    def symbols(self) -> list[str]:
        return sorted(self.load())

    def point(self, symbol: str) -> float | None:
        # - pipValue arrives as a string for some instruments
        entry = self.load().get(symbol.upper())
        try:
            pip = float(entry["pipValue"]) if entry and entry.get("pipValue") else 0.0
        except (TypeError, ValueError):
            return None
        return pip / 10.0 if pip else None

    def history_start(self, symbol: str) -> datetime | None:
        entry = self.load().get(symbol.upper())
        try:
            ms = int(entry["history_start_tick"]) if entry and entry.get("history_start_tick") else 0
        except (TypeError, ValueError):
            return None
        return datetime.fromtimestamp(ms / 1000, timezone.utc) if ms else None


class FeedRefused(RuntimeError):
    """
    The feed kept refusing a file. Raised so a partial frame never reaches the cache, which would
    otherwise record the whole window as covered and serve the hole forever.
    """


class DukascopyFetcher:
    """
    Downloads and decompresses one `.bi5` file per call.
    """

    def __init__(
        self,
        timeout: float = 30.0,
        retries: int = 6,
        requests_per_second: float = 0.2,
        burst: float = 60.0,
        cooldown: float = 120.0,
    ) -> None:
        self._timeout = timeout
        self._retries = retries
        self._cooldown = cooldown
        self._limiter = TokenBucketRateLimiter(capacity=burst, refill_rate=requests_per_second, name="dukascopy")
        self._block_lock = threading.Lock()
        self._blocked_until = 0.0

    def get(self, path: str) -> bytes | None:
        """
        Decompressed bytes, or None when the file is not there or the feed kept refusing.

        404 means no file: a bogus symbol or a date past the end of the history. A weekend or a
        pre-listing date answers 200 with a padding body instead, which decodes to no rows.

        429 and 5xx mean the feed has stopped answering; every thread sharing this fetcher waits the
        block out, then the request is retried. Running out of retries raises FeedRefused rather
        than returning None: a skipped file would leave a hole in the frame, and the cache would
        then record the window as covered and serve that hole from then on.
        """
        request = urllib.request.Request(f"{BASE_URL}/{path}", headers=DATAFEED_HEADERS)
        for attempt in range(self._retries):
            self._wait_out_block()
            self._limiter.acquire_blocking()
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    raw = response.read()
                return lzma.decompress(raw) if raw else None
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code == 429 or e.code >= 500:
                    self._back_off(e.code)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionResetError, lzma.LZMAError) as e:
                if attempt == self._retries - 1:
                    logger.error(f"[Dukascopy] {path} failed after {self._retries} attempts: {e}")
                    return None
                time.sleep(2**attempt)
        raise FeedRefused(f"{path} still refused after {self._retries} attempts")

    def _back_off(self, code: int) -> None:
        """
        Start one pause that every thread waits out.

        A measured block cleared in 109 seconds, so `cooldown` covers one. Every retry waits that
        same length, and a thread refused inside a pause already running does not restart it, so
        several workers meeting one block wait it out once between them.

        The bucket is emptied rather than driven negative, so the next request after the pause goes
        at the refill rate instead of opening a fresh burst into a feed that has just recovered.
        """
        with self._block_lock:
            if time.monotonic() < self._blocked_until:
                return
            self._blocked_until = time.monotonic() + self._cooldown
        self._limiter.set_tokens(0.0)
        logger.warning(f"[Dukascopy] HTTP {code} — feed blocked, waiting {self._cooldown:.0f}s")

    def _wait_out_block(self) -> None:
        """
        Hold until the pause started by `_back_off` has run out.
        """
        while True:
            with self._block_lock:
                left = self._blocked_until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 1.0))


class DukascopyFetchReader(IReader):
    """
    Downloads and decodes. Bars from the candle files, ticks only for a `quote` read.
    """

    def __init__(
        self,
        fetcher: DukascopyFetcher | None = None,
        market: str = "FX",
        catalogue: _DukasInstruments | None = None,
        workers: int = 8,
    ) -> None:
        self._fetcher = fetcher or DukascopyFetcher()
        self._market = market.upper()
        self._catalogue = catalogue
        self._workers = max(1, workers)
        self._seen: set[str] = set()

    def _read_one(self, data_id: str, dtype: DataType | str, start: str | None, stop: str | None, **kwargs) -> RawData:
        symbol = data_id.upper()
        point = self.point_of(symbol, self._market, kwargs.get("point"), self._catalogue)
        side = str(kwargs.get("side", "bid")).lower()
        if side not in ("bid", "ask"):
            raise ValueError(f"the fetch reader serves 'bid' or 'ask', not '{side}'")
        t0 = self._as_utc(start, datetime(2003, 1, 1, tzinfo=timezone.utc))
        t1 = self._as_utc(stop, datetime.now(timezone.utc))
        if self._catalogue is not None:
            # - clamp to the first tick Dukascopy has, else the walk requests years of 404s
            first = self._catalogue.history_start(symbol)
            if first is not None and first > t0:
                t0 = first

        kind, params = DataType.from_str(dtype)
        if kind == DataType.OHLC:
            frame = self._bars(symbol, params.get("timeframe", "1d"), t0, t1, point, side)
        elif kind == DataType.QUOTE:
            frame = self._ticks(symbol, t0, t1, point)
        else:
            raise ValueError(f"Dukascopy serves OHLC and quotes, not '{dtype}'")

        if len(frame):
            self._seen.add(symbol)
            frame = frame[(frame.index >= t0.replace(tzinfo=None)) & (frame.index < t1.replace(tzinfo=None))]
        return RawData.from_pandas(data_id, dtype, frame)  # type: ignore[arg-type]

    def _bars(self, symbol: str, tf: str, t0: datetime, t1: datetime, point: float, side: str) -> pd.DataFrame:
        # - a non-native timeframe is built from the finest native one that divides it
        native = tf if tf in NATIVE else self._nearest_native(tf)
        frame = self._native_bars(symbol, native, t0, t1, point, side)
        if not len(frame):
            return self._empty_ohlc()
        return frame if native == tf else self._resample(frame, tf)

    def _native_bars(
        self, symbol: str, native: str, t0: datetime, t1: datetime, point: float, side: str
    ) -> pd.DataFrame:
        """
        Bars at one of the feed's own resolutions, rebuilding any period whose file is absent.

        A file covers a whole period and is published once that period has ended: the hourly file
        holds a month and appears when the month is over, the daily file holds a year and appears
        when the year is over. So the running month has no hourly file and the running year no
        daily file, and both read as empty without this. A period that answers 404 is rebuilt from
        the next finer resolution and resampled. 1-minute files are per day and have no fallback.
        """
        jobs = self._candle_paths(symbol, native, t0, t1, side)
        parts: list[pd.DataFrame] = []
        absent: list[datetime] = []
        for body, base in self._fetch_all(jobs):
            if body:
                parts.append(self.decode_candles(body, base.replace(tzinfo=None), point))
            else:
                absent.append(base)

        finer = FINER.get(native)
        for base in absent if finer else []:
            g0, g1 = max(t0, base), min(t1, self._period_end(native, base))
            if g1 <= g0:
                continue
            sub = self._native_bars(symbol, finer, g0, g1, point, side)
            if len(sub):
                parts.append(self._resample(sub, native))

        parts = [f for f in parts if len(f)]
        if not parts:
            return self._empty_ohlc()
        frame = pd.concat(parts).sort_index()
        return frame[~frame.index.duplicated(keep="last")]

    def _ticks(self, symbol: str, t0: datetime, t1: datetime, point: float) -> pd.DataFrame:
        jobs = self._tick_paths(symbol, t0, t1)
        parts = [
            self.decode_ticks(body, base.replace(tzinfo=None), point) for body, base in self._fetch_all(jobs) if body
        ]
        parts = [f for f in parts if len(f)]
        if not parts:
            return pd.DataFrame(
                columns=["bid", "ask", "bid_size", "ask_size"], index=pd.DatetimeIndex([], name="timestamp")
            )
        return pd.concat(parts).sort_index()

    def _fetch_all(self, jobs: list[tuple[str, datetime]]) -> list[tuple[bytes | None, datetime]]:
        """
        Download the files for one read, several at a time.

        One file takes 4 to 10 seconds, so one request at a time caps a read at 0.1 to 0.25 files/s.
        The server answers concurrent requests in parallel, so overlapping the waits lets the rate
        limiter set the pace instead. The bucket is shared and thread-safe, so the average rate is
        the same however many workers there are.

        The order of `jobs` is preserved, and a FeedRefused from any worker propagates: a partial
        frame must never reach the cache.
        """
        if not jobs:
            return []
        if self._workers <= 1 or len(jobs) == 1:
            return [(self._fetcher.get(path), base) for path, base in jobs]
        with ThreadPoolExecutor(max_workers=min(self._workers, len(jobs)), thread_name_prefix="dukas") as pool:
            bodies = list(pool.map(lambda job: self._fetcher.get(job[0]), jobs))
        return [(body, base) for body, (_, base) in zip(bodies, jobs)]

    @staticmethod
    def _nearest_native(tf: str) -> str:
        delta = pd.Timedelta(tf.replace("Min", "min"))
        for name in ("1d", "1h", "1Min"):
            if NATIVE_STEP[name] <= delta:
                return name
        return "1Min"

    def read(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None = None,
        stop: str | None = None,
        chunksize: int = 0,
        **kwargs,
    ) -> Iterator[Transformable] | Transformable:
        if isinstance(data_id, (list, tuple, set)):
            ids = list(data_id)
            if not ids:
                raise ValueError("Dukascopy cannot enumerate symbols; name the ones to read")
            return RawMultiData([self._read_one(i, dtype, start, stop, **kwargs) for i in ids])
        return self._read_one(data_id, dtype, start, stop, **kwargs)

    def get_data_id(self, dtype: DataType | str = DataType.ALL) -> list[str]:
        # - this process only; the cache holds the persistent answer
        return sorted(self._seen)

    def get_data_types(self, data_id: str) -> list[DataType]:
        return [DataType.OHLC[tf] for tf in NATIVE] + [DataType.QUOTE]  # type: ignore[index]

    def get_time_range(self, data_id: str, dtype: DataType | str) -> tuple[Any, Any]:
        raw = self._read_one(data_id, dtype, None, None)
        s, e = raw.get_time_interval()
        return (np.datetime64(s, "ns"), np.datetime64(e, "ns"))

    def close(self) -> None:
        pass

    @staticmethod
    def point_of(
        symbol: str, market: str, override: float | None = None, catalogue: _DukasInstruments | None = None
    ) -> float:
        """
        Price multiplier for a symbol. POINTS first, then the catalogue's pipValue / 10, then the
        market default. Raises when none of them answers.
        """
        if override is not None:
            return override
        s = symbol.upper()
        if s in POINTS:
            return POINTS[s]
        if catalogue is not None:
            from_catalogue = catalogue.point(s)
            if from_catalogue:
                return from_catalogue
        default = MARKET_POINTS.get(market.upper())
        if default is not None:
            return default
        raise ValueError(
            f"No price point known for '{symbol}' under market type '{market}'. "
            f"Pass point=... to read(), or add it to qubx.data.storages.dukascopy.POINTS."
        )

    @staticmethod
    def decode_candles(body: bytes, base: datetime, point: float) -> pd.DataFrame:
        """
        Candle file to an OHLCV frame. Record: offset in seconds, open, close, low, high, volume.

        Minutes with no volume are dropped. The feed fills a closed session with the last traded price
        repeated at zero volume, which is a third of a 1-minute FX month. Zero volume never comes with a
        price range, and a real one-price minute keeps its volume, so this drops only the closed hours.
        """
        rows = []
        for off in range(0, len(body) - CANDLE_SIZE + 1, CANDLE_SIZE):
            t, o, c, lo, hi, v = struct.unpack(CANDLE_FMT, body[off : off + CANDLE_SIZE])
            if v == 0 or (o == 0 and c == 0 and hi == 0 and lo == 0):
                continue
            rows.append((base + timedelta(seconds=t), o * point, hi * point, lo * point, c * point, float(v)))
        if not rows:
            # - a file of nothing but closed-session padding: without this the frame carries object
            #   columns and a plain Index, which then decides the dtypes of whatever it is concatenated with
            return DukascopyFetchReader._empty_ohlc()
        frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        return frame.set_index("timestamp").sort_index()

    @staticmethod
    def decode_ticks(body: bytes, base: datetime, point: float) -> pd.DataFrame:
        """
        Tick file to bid/ask quotes. Record: offset in ms, ask, bid, ask volume, bid volume.
        """
        n = len(body) // TICK_SIZE
        if n == 0:
            return pd.DataFrame(
                columns=["bid", "ask", "bid_size", "ask_size"], index=pd.DatetimeIndex([], name="timestamp")
            )
        raw = np.frombuffer(
            body[: n * TICK_SIZE],
            dtype=np.dtype([("ms", ">i4"), ("ask", ">i4"), ("bid", ">i4"), ("av", ">f4"), ("bv", ">f4")]),
        )
        frame = pd.DataFrame(
            {
                "bid": raw["bid"].astype("float64") * point,
                "ask": raw["ask"].astype("float64") * point,
                "bid_size": raw["bv"].astype("float64"),
                "ask_size": raw["av"].astype("float64"),
            },
            index=pd.DatetimeIndex(base + pd.to_timedelta(raw["ms"].astype("int64"), unit="ms"), name="timestamp"),
        )
        return frame.sort_index()

    @staticmethod
    def _candle_paths(symbol: str, tf: str, start: datetime, stop: datetime, side: str) -> list[tuple[str, datetime]]:
        """
        Candle files covering [start, stop), each with the timestamp its offsets count from.
        """
        name, period = NATIVE[tf]
        prefix = side.upper()
        out: list[tuple[str, datetime]] = []
        if period == "day":
            cur = start.replace(hour=0, minute=0, second=0, microsecond=0)
            while cur < stop:
                out.append((f"{symbol}/{cur.year}/{cur.month - 1:02d}/{cur.day:02d}/{prefix}_{name}.bi5", cur))
                cur += timedelta(days=1)
        elif period == "month":
            cur = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            while cur < stop:
                out.append((f"{symbol}/{cur.year}/{cur.month - 1:02d}/{prefix}_{name}.bi5", cur))
                cur = (cur + timedelta(days=32)).replace(day=1)
        else:
            for year in range(start.year, stop.year + 1):
                base = datetime(year, 1, 1, tzinfo=timezone.utc)
                if base < stop:
                    out.append((f"{symbol}/{year}/{prefix}_{name}.bi5", base))
        return out

    @staticmethod
    def _tick_paths(symbol: str, start: datetime, stop: datetime) -> list[tuple[str, datetime]]:
        cur = start.replace(minute=0, second=0, microsecond=0)
        out = []
        while cur < stop:
            out.append((f"{symbol}/{cur.year}/{cur.month - 1:02d}/{cur.day:02d}/{cur.hour:02d}h_ticks.bi5", cur))
            cur += timedelta(hours=1)
        return out

    @staticmethod
    def _as_utc(t: str | pd.Timestamp | None, default: datetime) -> datetime:
        if t is None:
            return default
        ts = pd.Timestamp("now", tz="UTC") if str(t).lower() in ("now", "today") else pd.Timestamp(t)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.to_pydatetime()

    @staticmethod
    def _period_end(tf: str, base: datetime) -> datetime:
        """
        First instant after the file starting at `base` at this resolution.
        """
        period = NATIVE[tf][1]
        if period == "day":
            return base + timedelta(days=1)
        if period == "month":
            return (base + timedelta(days=32)).replace(day=1)
        return base.replace(year=base.year + 1, month=1, day=1)

    @staticmethod
    def _empty_ohlc() -> pd.DataFrame:
        return pd.DataFrame(
            {c: pd.Series(dtype="float64") for c in ("open", "high", "low", "close", "volume")},
            index=pd.DatetimeIndex([], name="timestamp"),
        )

    @staticmethod
    def _resample(frame: pd.DataFrame, tf: str) -> pd.DataFrame:
        """
        Build a coarser timeframe from a finer one.

        Buckets start at UTC midnight, which is what Dukascopy's own candle files use: their daily bar
        for EURUSD 2024-03-04 (1.08417 / 1.08667 / 1.08377 / 1.08541) is reproduced exactly by hourly
        bars resampled at 00:00 UTC, and not by 21:00 or 22:00.

        That is separate from the overnight policy, which rolls positions at 21:00/22:00 GMT for swap
        (19:00/18:00 for NZD pairs, except Fridays). The rollover does not move the bar boundary.
        """
        rule = tf.replace("Min", "min")
        out = frame.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        return out.dropna(subset=["open"])


class DukascopyReader(IReader):
    """
    Reads through the parquet cache and answers `get_data_id` from it.
    """

    def __init__(
        self,
        inner: IReader,
        cache: ParquetCache | None = None,
        catalogue: _DukasInstruments | None = None,
        side: str = "mid",
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._catalogue = catalogue
        self._side = side

    def read(
        self,
        data_id: str | list[str],
        dtype: DataType | str,
        start: str | None = None,
        stop: str | None = None,
        chunksize: int = 0,
        side: str | None = None,
        **kwargs,
    ) -> Iterator[Transformable] | Transformable:
        side = str(side or self._side).lower()
        if side != "mid" or not str(dtype).lower().startswith("ohlc"):
            s = "bid" if side == "mid" else side
            return self._inner.read(data_id, dtype, start, stop, chunksize, side=s, **kwargs)
        # - both sides are read whole: a bar missing on one side would shift its chunks against the other's
        bid = self._inner.read(data_id, dtype, start, stop, side="bid", **kwargs)
        ask = self._inner.read(data_id, dtype, start, stop, side="ask", **kwargs)
        mid = self._mid(bid, ask)
        return iter([mid]) if chunksize > 0 else mid

    def get_data_id(self, dtype: DataType | str = DataType.ALL) -> list[str]:
        """
        Every symbol in Dukascopy's instrument catalogue. Falls back to what the local cache holds
        when the catalogue cannot be fetched.
        """
        if self._catalogue is not None:
            symbols = self._catalogue.symbols()
            if symbols:
                return symbols
        if self._cache is None:
            return self._inner.get_data_id(dtype)
        keys = [f"ohlc({tf})" for tf in NATIVE] + ["quote"] if str(dtype) == str(DataType.ALL) else [str(dtype)]
        found: set[str] = set()
        for k in keys:
            found.update(self._cache.get_stored_ids(k))
        return sorted(found)

    def get_data_types(self, data_id: str) -> list[DataType]:
        return self._inner.get_data_types(data_id)

    def get_time_range(self, data_id: str, dtype: DataType | str) -> tuple[Any, Any]:
        return self._inner.get_time_range(data_id, dtype)

    def close(self) -> None:
        self._inner.close()

    @staticmethod
    def _mid_one(bid: RawData, ask: RawData) -> RawData:
        """
        Average two candle frames into a mid one. Volume is summed.
        """
        b, a = bid.data.to_pandas(), ask.data.to_pandas()
        if not len(b):
            return ask
        if not len(a):
            return bid
        b, a = b.set_index("timestamp"), a.set_index("timestamp")
        common = b.index.intersection(a.index)
        b, a = b.loc[common], a.loc[common]
        out = (b[["open", "high", "low", "close"]] + a[["open", "high", "low", "close"]]) / 2.0
        out["volume"] = b["volume"] + a["volume"]
        return RawData.from_pandas(bid.data_id, bid.dtype, out)

    @staticmethod
    def _mid(bid: Any, ask: Any) -> Any:
        match bid, ask:
            case RawData(), RawData():
                return DukascopyReader._mid_one(bid, ask)
            case RawMultiData(), RawMultiData():
                return RawMultiData(
                    [DukascopyReader._mid_one(b, ask.raws[b.data_id]) for b in bid if b.data_id in ask.raws]
                )
            case _:
                raise TypeError(f"cannot average {type(bid).__name__} and {type(ask).__name__} into a mid")


@storage("dukascopy")
@storage("dukas")
class DukascopyStorage(IStorage):
    """
    Reader chain:

        DukascopyReader -> CachedReader(ParquetCache) -> DukascopyFetchReader(.bi5 over HTTP)

    The market type supplies the default price point. `side` is what its readers return when `read()`
    is not given one.
    """

    def __init__(
        self,
        path: str | None = None,
        prefetch_period: str | None = None,
        requests_per_second: float = 0.2,
        workers: int = 8,
        catalogue: _DukasInstruments | None = None,
        side: str = "mid",
        **kwargs,
    ) -> None:
        self._path = Path(os.path.expanduser(path)) if path else Path(get_local_data_cache_folder("dukascopy"))
        self._path.mkdir(parents=True, exist_ok=True)
        self._prefetch_period = prefetch_period
        self._requests_per_second = requests_per_second
        self._workers = workers
        self._side = side
        self._fetcher_kwargs = kwargs
        self._cache: ParquetCache | None = None
        self._catalogue: _DukasInstruments | None = catalogue
        self._own_catalogue = catalogue is None
        self._readers: dict[str, DukascopyReader] = {}

    def get_exchanges(self) -> list[str]:
        return [EXCHANGE]

    def get_market_types(self, exchange: str) -> list[str]:
        return list(MARKET_TYPES) if exchange.upper() == EXCHANGE else []

    def get_reader(self, exchange: str, market: str) -> IReader:
        if exchange.upper() != EXCHANGE:
            raise ValueError(f"Dukascopy storage has one exchange, '{EXCHANGE}', not '{exchange}'")
        m = market.upper()
        if m not in MARKET_TYPES:
            raise ValueError(f"Unknown market type '{market}' for Dukascopy; one of {MARKET_TYPES}")
        if self._cache is None:
            self._cache = ParquetCache(self._path)
            if self._own_catalogue:
                self._catalogue = _DukasInstruments(self._path)
        if m not in self._readers:
            fetch = DukascopyFetchReader(
                DukascopyFetcher(requests_per_second=self._requests_per_second, **self._fetcher_kwargs),
                m,
                self._catalogue,
                self._workers,
            )
            self._readers[m] = DukascopyReader(
                CachedReader(fetch, self._cache, self._prefetch_period), self._cache, self._catalogue, self._side
            )
        return self._readers[m]

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
        self._cache = None
        if self._own_catalogue:
            self._catalogue = None

    def __repr__(self) -> str:
        return f"DukascopyStorage({self._path})"
