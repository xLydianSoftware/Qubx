"""`qx.load` over a small lake of local parquet files."""

import shutil
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs
import pyarrow.parquet as pq
import pytest
import qx
from qx import Session, Stream, events
from qx.data import Catalog, fees, instruments, lake, settings, store
from qx.data.naming import interval_of
from qx.data.source import About, Part
from qx.schedule import Every

HOUR = 3600 * 10**9
DAY = 24 * HOUR
RULES = {"flow": "sum", "ratio": "avg", "level": "last", "top": "max"}


class FakeLake:
    """Tables as files, one per day or month, with a snapshot number that grows with every write."""

    def __init__(self, home):
        self.home, self.about, self.reads = home, {}, 0
        self._read, self.flow = lake.read, pd.DataFrame()

    def write(self, table: str, frame: pd.DataFrame, monthly: bool, rules: dict | None = None) -> None:
        """`symbol` says whose a row is, if there is one."""
        old = self.about.get(table)
        snapshot, key = old.version + 1 if old else 1, "symbol" if "symbol" in frame else None
        parts = {p.id.split("#")[1]: p for p in old.parts} if old else {}
        for period, rows in frame.groupby(frame.timestamp.dt.strftime("%Y-%m" if monthly else "%Y-%m-%d")):
            rows = rows.sort_values([key, "timestamp"] if key else ["timestamp"])
            path = self.home / f"{table}-{snapshot}#{period}"
            data = pa.Table.from_pandas(rows, preserve_index=False)
            pq.write_table(data, path, row_group_size=2000)
            keys = (min(rows.symbol), max(rows.symbol)) if key else None
            parts[period] = Part(str(path), len(rows), rows.timestamp.min().value, rows.timestamp.max().value, keys)
        columns = {f.name: str(f.type) for f in data.schema}
        stamps = interval_of(table) or "end"
        parts = tuple(parts.values())
        self.about[table] = About(columns, parts, snapshot, stamps, "timestamp", None, key, rules or {}, monthly)

    def record(self, table: str, symbol: str, **columns) -> None:
        """One more file of a raw table, in rows of two."""
        old = self.about.get(table)
        time, snapshot = columns["ts_event"], old.version + 1 if old else 1
        path = self.home / f"{table}-{symbol}-{snapshot}"
        frame = pd.DataFrame(columns).assign(symbol=symbol).astype({"ts_event": "M8[ns]", "ts_recv": "M8[ns]"})
        data = pa.Table.from_pandas(frame)
        pq.write_table(data, path, row_group_size=2)
        kinds = {f.name: str(f.type) for f in data.schema}
        parts = (
            *(old.parts if old else ()),
            Part(str(path), len(time), int(min(time)), int(max(time)), (symbol, symbol)),
        )
        self.about[table] = About(kinds, parts, snapshot, "end", "ts_event", "ts_recv", "symbol", {}, False)

    def read(self, *args):
        self.reads += 1
        return self._read(*args)


def listing(exchange, symbol, base, asset, coin=None, listed="2020-01-01T00:00:00Z", delisted=None, kind="SWAP"):
    version = dict(
        valid_from=listed, symbol=symbol, base=base, tick_size=0.1, lot_size=0.001, min_notional=5, contract_size=1
    )
    return dict(
        exchange=exchange, market_type=kind, underlying={"kind": "CRYPTO", "code": asset}, quote="USDT",
        inverse=False, versions=[version],
        refs=[{"scheme": "coingecko", "value": coin}] if coin else [], listed_at=listed, delisted_at=delisted,
    )  # fmt: skip


def rows(symbols, start, stop, every, seed=0, names=tuple(RULES)) -> pd.DataFrame:
    times = pd.date_range(start, stop, freq=every, inclusive="left")
    frame = pd.DataFrame({"timestamp": np.tile(times, len(symbols)), "symbol": np.repeat(symbols, len(times))})
    rng = np.random.default_rng(seed)
    for name in names:
        frame[name] = rng.normal(size=len(frame))
    return frame


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setenv("QX_CACHE", str(tmp_path / "cache"))
    files = tmp_path / "lake"
    files.mkdir()
    fake = FakeLake(files)
    monkeypatch.setattr(lake, "_files", lambda table: pyarrow.fs.LocalFileSystem())
    monkeypatch.setattr(lake, "read", fake.read)
    monkeypatch.setattr(lake, "list_tables", lambda: sorted(fake.about))
    monkeypatch.setattr(lake, "describe", lambda name, snapshot: fake.about[name])
    listings = [
        listing("BINANCE.UM", "AUSDT", "A", "A", "a-coin"),
        listing("BINANCE.UM", "1000BUSDT", "1000B", "B", "b-coin"),
        listing("BINANCE.UM", "OLDUSDT", "OLD", "OLD", delisted="2021-01-01T00:00:00Z"),
        listing("FOO.F", "A-PERP", "A", "A"),
    ]
    monkeypatch.setattr(instruments, "_snapshot", lambda: listings)
    monkeypatch.setattr(settings, "live_data", dict)  # whatever this machine has set
    bar = rows(
        ["AUSDT", "1000BUSDT"], "2024-01-30", "2024-02-03", "1min", names=("open", "high", "low", "close", "volume")
    )
    fake.write("binance_perp.candles_1m", bar, monthly=False)
    pay = rows(["AUSDT", "1000BUSDT"], "2024-01-30", "2024-02-03", "8h", names=("funding_rate",))
    fake.write("binance_perp.funding_payment", pay, monthly=True)
    fake.flow = rows(["AUSDT", "1000BUSDT"], "2024-01-30", "2024-02-03", "1min", seed=1)
    fake.flow.loc[::7, ["ratio", "flow"]] = np.nan
    fake.write("binance_perp.flow_1m", fake.flow, monthly=False, rules=RULES)
    return fake


BOTH = ["BINANCE.UM:AUSDT", "BINANCE.UM:1000BUSDT"]


def load(streams, universe=BOTH, start="2024-01-30", stop="2024-02-03", **more):
    return qx.load(streams, universe, start, stop, fills="1min", **more)


def expected(flow, every, column):
    end = (flow.timestamp + pd.Timedelta("1min")).dt.ceil(every)
    how = {"sum": lambda x: x.sum(min_count=1), "avg": "mean", "last": lambda x: x.iloc[-1], "max": "max"}[
        RULES[column]
    ]
    table = flow.groupby([end, flow.symbol])[column].agg(how).unstack()
    return table[["AUSDT", "1000BUSDT"]].to_numpy()


def test_a_row_is_stamped_with_its_end_and_the_range_leaves_out_its_start(fake):
    m = load({"f": Stream("flow", "1min")}, stop="2024-01-30 00:03")
    assert [f"{t:%H:%M}" for t in pd.DatetimeIndex(m.f.end)] == ["00:01", "00:02", "00:03"]
    first = fake.flow[(fake.flow.symbol == "AUSDT")].level.to_numpy()[:3]
    np.testing.assert_array_equal(m.f.level[:, 0], first)
    np.testing.assert_array_equal(m.f.start, m.f.end - 60 * 10**9)


@pytest.mark.parametrize("every", ["15min", "8h", "1D"])
def test_bars_follow_each_columns_rule(fake, every):
    m = load({"f": Stream("flow", every)})
    for column in RULES:
        np.testing.assert_allclose(m.f.columns[column].values, expected(fake.flow, every, column))


def test_bars_come_from_bars_and_not_from_ticks_of_the_same_name(fake):
    fake.record("binance_perp.flow", "AUSDT", ts_event=[T], ts_recv=[T], price=[1.0])
    m = load({"f": Stream("flow", "1h")})
    np.testing.assert_allclose(m.f.flow.values, expected(fake.flow, "1h", "flow"))


def test_a_rule_of_the_streams_own_goes_over_the_finest_rows(fake):
    hours = fake.flow.assign(timestamp=fake.flow.timestamp.dt.floor("1h")).groupby(
        ["timestamp", "symbol"], as_index=False
    )
    fake.write("binance_perp.flow_1h", hours[list(RULES)].last(), monthly=True, rules=RULES)
    m = load({"n": Stream("flow", "1h", how="count"), "top": Stream("flow", "1D", how="max")})
    end = (fake.flow.timestamp + pd.Timedelta("1min")).dt.ceil
    count = fake.flow.groupby([end("1h"), fake.flow.symbol]).ratio.count().unstack()[["AUSDT", "1000BUSDT"]]
    np.testing.assert_array_equal(m.n.ratio.values, count)
    most = fake.flow.groupby([end("1D"), fake.flow.symbol])["level"].max().unstack()[["AUSDT", "1000BUSDT"]]
    np.testing.assert_array_equal(m.top.level.values, most)


def test_a_panel_lives_in_a_file_when_there_is_little_room(fake, monkeypatch):
    small = load({"f": Stream("flow", "1h")}).f.level.values
    monkeypatch.setattr(store, "BIG", 0)
    for room, filed in ((1 << 40, False), (0, True)):
        monkeypatch.setattr(store, "room_for_arrays", lambda room=room: room)
        big = load({"f": Stream("flow", "1h")}).f.level.values
        np.testing.assert_array_equal(big, small)
        assert isinstance(big.base, np.memmap) == filed


def test_a_bar_can_span_two_months(fake):
    m = load({"f": Stream("flow", "2D")}, start="2024-01-30", stop="2024-02-03")
    for column in RULES:
        whole = expected(fake.flow, "2D", column)
        end = np.unique((fake.flow.timestamp + pd.Timedelta("1min")).dt.ceil("2D").to_numpy("M8[ns]")).astype("i8")
        for t, row in zip(m.f.end, m.f.columns[column].values, strict=True):
            np.testing.assert_allclose(row, whole[np.searchsorted(end, t)])


def test_a_rollup_answers_where_its_values_add_up(fake):
    hourly = fake.flow.assign(timestamp=fake.flow.timestamp.dt.floor("1h")).groupby(
        ["timestamp", "symbol"], as_index=False
    )
    fake.write("binance_perp.flow_1h", hourly[list(RULES)].sum(), monthly=True, rules=RULES)
    parts, _ = qx.data.loader._Loader(BOTH, 0, DAY * 30_000, 0, Catalog()).answers(
        Stream("flow"), np.array([0, 4 * HOUR])
    )
    of = lambda column: parts[0].table_for(column, 4 * 3600 * 10**9).name
    assert (of("flow"), of("ratio")) == ("binance_perp.flow_1h", "binance_perp.flow_1m")


def test_rows_are_read_from_the_lake_once(fake):
    load({"f": Stream("flow", "1min", ("flow",))}, BOTH[:1])
    seen = fake.reads
    load({"f": Stream("flow", "1min", ("flow",))}, BOTH[:1])
    assert fake.reads == seen
    m = load({"f": Stream("flow", "1min", ("flow", "top"))}, BOTH)
    assert fake.reads > seen
    np.testing.assert_allclose(m.f.top.values, expected(fake.flow, "1min", "top"))
    np.testing.assert_allclose(m.f.flow.values, expected(fake.flow, "1min", "flow"))


def test_a_new_snapshot_is_read_and_the_old_one_can_be_asked_for(fake):
    before = load({"f": Stream("flow", "1D")})
    old = before.f.flow.values.copy()
    changed = fake.flow[fake.flow.timestamp >= "2024-02-01"].assign(flow=1.0)
    fake.write("binance_perp.flow_1m", changed, monthly=False, rules=RULES)
    after = load({"f": Stream("flow", "1D")}, catalog=Catalog(max_age="0s"))
    np.testing.assert_allclose(after.f.flow[:2], old[:2])
    np.testing.assert_allclose(after.f.flow[2:], 1440.0)
    again = load({"f": Stream("flow", "1D")}, catalog=Catalog(snapshots=before.snapshots))
    np.testing.assert_allclose(again.f.flow.values, old)


def test_the_age_of_what_is_known_of_the_lake_is_logged(fake, caplog):
    caplog.set_level("INFO", "qx.data.lakes")
    load({"f": Stream("flow", "1D")})
    fresh = len(caplog.records)
    load({"f": Stream("flow", "1D")})
    said = [r.getMessage() for r in caplog.records[fresh:]]
    assert any("flow_1m as the lake had it 0 days 00:00" in line for line in said)


def test_funding_is_events_in_time_order(fake):
    flows = load({}).cashflows
    assert (np.diff(flows.time) >= 0).all()
    # the one at the start is out, the range's end is in; four days of three payments and two instruments
    assert len(flows.time) == (4 * 3 - 1) * 2
    assert set(flows.instrument) == {0, 1}


def test_tables_by_coin_and_by_base_reach_the_instruments_late(fake):
    caps = rows(["a-coin", "b-coin"], "2024-01-30", "2024-02-03", "1D", names=("market_cap",))
    fake.write("coingecko.market_chart", caps, monthly=True)
    long = pd.concat([caps.assign(symbol=caps.symbol.map({"a-coin": "A", "b-coin": "1000B"}), metric=m) for m in "xy"])
    fake.write("global_crypto.fundamental", long, monthly=True)
    streams = {"cap": Stream("market_chart"), "base": Stream("fundamental", where={"metric": "x"}, delay="0s")}
    m = load(streams)
    assert str(pd.Timestamp(m.cap.end[0])) == "2024-01-31 03:00:00"
    np.testing.assert_array_equal(m.cap.market_cap.values, m.base.market_cap.values)
    with pytest.raises(ValueError, match="`where`"):
        _ = load({"base": Stream("fundamental")}).base.market_cap


def test_bars_can_follow_a_session(fake):
    m = load({"f": Stream("flow", Session("XNYS"))}, start="2024-01-30 12:00", stop="2024-02-02 12:00")
    closes = pd.DatetimeIndex(["2024-01-29 21:00", "2024-01-30 21:00", "2024-01-31 21:00", "2024-02-01 21:00"])
    assert pd.DatetimeIndex(m.f.end).equals(closes[1:]) and pd.DatetimeIndex(m.f.start).equals(closes[:-1])
    end = fake.flow.timestamp + pd.Timedelta("1min")
    for k in range(3):
        rows = fake.flow[(end > closes[k]) & (end <= closes[k + 1]) & (fake.flow.symbol == "AUSDT")]
        assert m.f.flow[k, 0] == pytest.approx(rows.flow.sum())
        assert m.f.ratio[k, 0] == pytest.approx(rows.ratio.mean())
        assert m.f.level[k, 0] == rows.level.iloc[-1]


def test_a_stream_can_start_before_the_run(fake):
    m = load({"slow": Stream("flow", "1D", history="2D"), "f": Stream("flow", "1D")}, start="2024-02-01")
    assert len(m.f.end) == 2 and len(m.slow.end) == 4
    np.testing.assert_array_equal(m.slow.level[2:], m.f.level.values)
    assert m.prices.end[0] == pd.Timestamp("2024-02-01 00:01").value


def test_another_exchange_answers_for_the_same_asset(fake):
    other = rows(["A-PERP"], "2024-01-30", "2024-02-03", "1min", names=("open", "high", "low", "close", "volume"))
    fake.write("foo_perp.candles_1m", other, monthly=False)
    m = load({"foo": Stream("foo_perp.ohlc", "1min")})
    np.testing.assert_array_equal(m.foo.close[:, 0], other.close)
    assert np.isnan(m.foo.close[:, 1]).all()
    assert np.isnan(load({"foo": Stream("foo_perp.ohlc", "1min")}, BOTH[1:]).foo.close.values).all()


def test_an_exchange_stands_for_what_it_listed_in_the_streams_history_too(fake):
    slow = {"slow": Stream("flow", "1D", history="1200D")}
    assert load(slow, "BINANCE.UM").names == ("BINANCE.UM:1000BUSDT", "BINANCE.UM:AUSDT", "BINANCE.UM:OLDUSDT")


def test_first_and_last_are_known_values(fake):
    time = pd.date_range("2024-01-30", periods=120, freq="1min")
    value = np.arange(120.0)
    value[[0, 59]] = np.nan
    value[60:] = np.nan
    fake.write("binance_perp.gauge_1m", pd.DataFrame({"timestamp": time, "symbol": "AUSDT", "level": value}), False)
    streams = {how: Stream("gauge", "1h", how=how) for how in ("first", "last")}
    m = qx.load(streams, BOTH[:1], "2024-01-30", "2024-01-30 02:00", fills="1min")
    np.testing.assert_equal(m.first.level.values[:, 0], [1.0, np.nan])
    np.testing.assert_equal(m.last.level.values[:, 0], [58.0, np.nan])


def test_the_finest_bars_fill_orders(fake):
    ohlc = ("open", "high", "low", "close")
    day, hour = Stream("ohlc", "1D", ohlc), Stream("ohlc", "1h", ohlc)
    asked = lambda streams: qx.load(streams, BOTH, "2024-01-30", "2024-02-01")
    m = asked({"day": day, "px": hour})
    assert m.prices is m.px
    # bars that are known late, or put together by one rule, are not when and at what one could trade
    late, lows = replace(hour, delay="5min"), replace(hour, how="min")
    m = asked({"late": late, "lows": lows, "day": day})
    assert m.prices is m.day
    assert asked({"late": late}).prices is None


def test_bars_end_at_the_delisting(fake, monkeypatch):
    known = instruments._snapshot()
    known[0]["delisted_at"] = "2024-01-31T09:00:00Z"
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    m = load({"f": Stream("flow", "1h"), "day": Stream("flow", "1D")})
    rows = np.isfinite(m.f.level.values)
    assert rows[:, 1].all() and rows[:, 0].sum() == 33 and rows[:33, 0].all()
    assert np.isfinite(m.day.level.values[:, 0]).tolist() == [True, True, False, False]
    assert np.isfinite(m.prices.close.values[:, 0]).sum() == 33 * 60


def test_a_contract_of_unknown_size_is_refused(fake, monkeypatch):
    known = instruments._snapshot()
    known[0]["versions"][0]["contract_size"] = None
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    with pytest.raises(LookupError, match="how large a contract of"):
        load({})


class Holds(qx.Strategy):
    """Buys one of each at the first decision, and one more after the first of them is gone."""

    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        k = (book.now() - T) // 3_600_000_000_000 - 1
        if k in (0, 40):
            for i in range(2):
                orders.market(i, 1000.0 if i == 0 else 10.0)


def test_a_contract_that_is_delisted_pays_its_last_price(fake, monkeypatch):
    known = instruments._snapshot()
    known[0]["delisted_at"] = "2024-01-31T09:00:00Z"
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    m = load({})
    r = qx.simulate(Holds(), m, "2024-01-30", "2024-02-03", compile=False)
    gone, stays = m.names
    held = r.cells.qty.iloc[-1]
    assert held[gone] == 0 and held[stays] > 0
    last = r.fills[r.fills.instrument == gone].iloc[-1]
    close = m.prices.close.values[:, 0]
    assert last.time == pd.Timestamp("2024-01-31 09:00") and last.price == close[np.isfinite(close)][-1]
    assert r.refused[r.refused.instrument == gone].why.tolist() == ["expired"]


def test_an_exchange_stands_for_what_it_listed(fake):
    assert load({}, "BINANCE.UM").names == ("BINANCE.UM:1000BUSDT", "BINANCE.UM:AUSDT")


@pytest.mark.parametrize(
    ("stream", "message"),
    [
        (Stream("flw", "1h"), "near: flow"),
        (Stream("flow"), "needs an interval: set `every`; it has: 1min"),
        (Stream("flow", "1h", ("flowing",)), "no column 'flowing'; near: flow"),
        (Stream("binance_prp.flow", "1h"), "no namespace or table 'binance_prp'; near: binance_perp"),
        (Stream("binance_perp.flw", "1h"), "binance_perp has no table 'flw'; near: flow"),
        (Stream("mine:flow", "1h"), "no source 'mine'"),
        (Stream("funding_payment", "1D", ("funding_rate",)), "`how`"),
    ],
)
def test_mistakes_are_named(fake, stream, message):
    with pytest.raises(LookupError, match=message):
        load({"x": stream})


def test_fees_come_from_the_exchange_or_from_the_caller(fake):
    assert [(i.maker, i.taker) for i in load({}).instruments] == [(0.0002, 0.0005)] * 2
    mine = load({}, fees={"BINANCE.UM": qx.Fees(maker=0.0, taker=0.0003)})
    assert [(i.maker, i.taker) for i in mine.instruments] == [(0.0, 0.0003)] * 2
    with pytest.raises(LookupError, match="no fees known for FOO.F"):
        fees.of("FOO.F", {})


def test_an_instrument_says_what_is_traded_and_in_what(fake):
    assert [(i.base, i.quote) for i in load({}).instruments] == [("A", "USDT"), ("1000B", "USDT")]


def test_an_unknown_instrument_is_an_error(fake):
    with pytest.raises(LookupError, match="'BINANCE.UM:AUSD' was not listed"):
        load({}, ["BINANCE.UM:AUSD"])


def test_the_cache_keeps_to_its_limit(fake, monkeypatch):
    load({"f": Stream("flow", "1min", ("flow",))})
    monkeypatch.setenv("QX_CACHE_GB", "0")
    store.evict()
    assert not list((fake.home.parent / "cache").rglob("*.arrow"))


T = pd.Timestamp("2024-01-30").value


def rows_of(chunk):
    return list(
        zip(*(getattr(chunk, c).tolist() for c in ("time", "instrument", "kind", "side", "price")), strict=True)
    )


def test_raw_tables_become_events_in_time_order(fake):
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T + 5, T + 9, T + DAY], ts_recv=[T + 7, T + 8, T + DAY + 1],
                side=[0, 1, 0], price=[10.0, 11, 12], size=[1.0, 2, 3])  # fmt: skip
    fake.record("binance_perp.quotes", "1000BUSDT", ts_event=[T + 6], ts_recv=[T + 6],
                bid_price=[4.0], bid_amount=[7.0], ask_price=[5.0], ask_amount=[8.0])  # fmt: skip
    m = qx.load({}, BOTH, "2024-01-29 23:00", "2024-01-31 01:00", fills=("trades", "quotes"))
    one, two = m.events
    assert rows_of(one) == [
        (T + 5, 0, events.TRADE, 1, 10.0),
        (T + 6, 1, events.QUOTE, events.BID, 4.0),
        (T + 6, 1, events.QUOTE, events.ASK, 5.0),
        (T + 9, 0, events.TRADE, -1, 11.0),
    ]
    assert one.seen.tolist() == [T + 7, T + 6, T + 6, T + 9], "never seen before it happened"
    assert one.by_seen is not None and one.by_seen.tolist() == [1, 2, 0, 3]
    assert rows_of(two) == [(T + DAY, 0, events.TRADE, 1, 12.0)]


class SameMoney(qx.Strategy):
    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        for i in range(2):
            orders.target(i, 0.1 * book.total() / book.mark[i])


@pytest.mark.parametrize("contract", [0.01, 0.0001, 0.1, 1000.0])
def test_quantities_are_coins_whatever_a_venue_calls_a_contract(fake, monkeypatch, contract):
    known = instruments._snapshot()
    known[0]["versions"][0] |= dict(lot_size=3 * contract, contract_size=1)
    known[1]["versions"][0] |= dict(lot_size=3, contract_size=contract)
    monkeypatch.setattr(instruments, "_snapshot", lambda: known)
    for symbol, unit in ("AUSDT", contract), ("1000BUSDT", 1.0):
        fake.record("binance_perp.quotes", symbol, ts_event=[T, T + DAY // 2], ts_recv=[T, T + DAY // 2],
                    bid_price=[9.0, 8.0], bid_amount=[6000 * unit, 9000 * unit],
                    ask_price=[9.1, 8.1], ask_amount=[6000 * unit, 3000 * unit])  # fmt: skip
    m = qx.load({}, BOTH, "2024-01-30", "2024-01-31", fills=("quotes",))
    one, other = m.instruments
    assert (one.lot, one.multiplier) == (pytest.approx(3 * contract), 1) == (other.lot, other.multiplier)
    r = qx.simulate(SameMoney(), m, "2024-01-30", "2024-01-31", capital=1e6 * contract, report="1h", compile=False)
    qty = r.cells.qty.to_numpy()
    assert qty[-1, 0] > 0
    np.testing.assert_allclose(qty[:, 0], qty[:, 1], rtol=1e-12)
    lots = qty / other.lot
    np.testing.assert_allclose(lots, lots.round(), atol=1e-6)
    np.testing.assert_allclose(r.cells.fees.iloc[:, 0], r.cells.fees.iloc[:, 1], rtol=1e-9)


def test_a_snapshot_empties_the_book_first(fake):
    fake.record("binance_perp.levels", "AUSDT", ts_event=[T, T, T, T + 1, T + 2], ts_recv=[T, T, T, T + 1, T + 2],
                side=[1, 1, 0, 0, 0], price=[11.0, 12, 10, 10, 9], size=[1.0, 1, 1, 0, 1],
                is_snapshot=[True, True, True, False, True])  # fmt: skip
    [chunk] = qx.load({}, BOTH[:1], "2024-01-29 23:00", "2024-01-31", fills=("levels",)).events
    clears = [(T, events.BID), (T, events.ASK), (T + 2, events.BID), (T + 2, events.ASK)]
    assert [(t, side) for t, _, kind, side, _ in rows_of(chunk) if kind == events.CLEAR] == clears
    assert [kind for _, _, kind, _, _ in rows_of(chunk)] == [3, 3, 2, 2, 2, 2, 3, 3, 2]


def test_events_that_nobody_recorded_are_an_error(fake):
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T], ts_recv=[T], side=[0], price=[1.0], size=[1.0])
    with pytest.raises(LookupError, match="nothing recorded in: binance_perp.trades"):
        qx.load({}, BOTH, "2024-02-02", "2024-02-03", fills=("trades",))


def test_a_chunk_can_be_nothing_but_a_snapshot(fake):
    fake.record("binance_perp.levels", "AUSDT", ts_event=[T, T], ts_recv=[T, T], side=[1, 0], price=[11.0, 10],
                size=[1.0, 1], is_snapshot=[True, True])  # fmt: skip
    [chunk] = qx.load({}, BOTH[:1], "2024-01-29 23:00", "2024-01-31", fills=("levels",)).events
    assert chunk.kind.tolist() == [events.CLEAR, events.CLEAR, events.LEVEL, events.LEVEL]


def test_events_of_one_time_keep_the_order_of_the_tables_also_from_a_cache_that_lost_files(fake, monkeypatch):
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T], ts_recv=[T], side=[0], price=[5.0], size=[1.0])
    fake.record("binance_perp.quotes", "AUSDT", ts_event=[T], ts_recv=[T], bid_price=[4.0], bid_amount=[7.0],
                ask_price=[5.0], ask_amount=[8.0])  # fmt: skip
    kinds = lambda *fills: qx.load({}, BOTH[:1], "2024-01-29 23:00", "2024-01-31", fills=fills).events[0].kind.tolist()
    trade, quote = events.TRADE, events.QUOTE
    assert kinds("trades", "quotes") == [trade, quote, quote]
    assert kinds("quotes", "trades") == [quote, quote, trade]
    monkeypatch.setenv("QX_CACHE_GB", "0")
    store.evict()
    assert kinds("trades", "quotes") == [trade, quote, quote]


def test_a_run_begins_with_the_books_at_its_start(fake):
    noon = T + DAY // 2
    fake.record("binance_perp.levels", "AUSDT", ts_event=[T, T, T, T + 5, T + 6, noon + 1],
                ts_recv=[T, T, T, T + 5, noon + 3, noon + 4], side=[1, 0, 0, 0, 1, 0], price=[11.0, 10, 9, 10, 12, 8],
                size=[1.0, 1, 2, 0, 4, 5], is_snapshot=[True, True, True, False, False, False])  # fmt: skip
    fake.record("foo_perp.quotes", "A-PERP", ts_event=[T + 1, T + 2], ts_recv=[T + 1, T + 2], bid_price=[4.0, 4.5],
                bid_amount=[7.0, 7], ask_price=[5.0, 5.5], ask_amount=[8.0, 0])  # fmt: skip
    fake.record("foo_perp.trades", "A-PERP", ts_event=[T + 1, noon + 2], ts_recv=[T + 1, noon + 2], side=[0, 0],
                price=[4.0, 4.5], size=[1.0, 1.0])  # fmt: skip
    fake.write(
        "foo_perp.funding_payment", rows(["A-PERP"], "2024-01-30", "2024-01-31", "8h", names=("funding_rate",)), True
    )
    names, fills = [BOTH[0], "FOO.F:A-PERP"], {"BINANCE.UM": ("levels",), "FOO.F": ("quotes", "trades")}
    more: dict[str, Any] = {"fees": {"FOO.F": fees.Fees(0, 0)}, "fills": fills}
    [chunk] = qx.load({}, names, "2024-01-30 12:00", "2024-01-31", **more).events
    level, quote, trade = events.LEVEL, events.QUOTE, events.TRADE
    assert rows_of(chunk) == [
        (noon, 0, level, events.BID, 9.0),
        (noon, 0, level, events.ASK, 11.0),
        (noon, 0, level, events.ASK, 12.0),
        (noon, 1, quote, events.BID, 4.5),
        (noon, 1, quote, events.ASK, 5.5),
        (noon + 1, 0, level, events.BID, 8.0),
        (noon + 2, 1, trade, events.BID, 4.5),
    ]
    assert chunk.seen[:5].tolist() == [noon + 3] * 5, "one of the rows was seen only then"
    with pytest.raises(ValueError, match="fills are for BINANCE.UM, the universe is on BINANCE.UM, FOO.F"):
        qx.load({}, names, "2024-01-30", "2024-01-31", fees=more["fees"], fills={"BINANCE.UM": ("levels",)})


def unpaid(fake, rows):
    """The lake with these payments only, which are a month's."""
    del fake.about["binance_perp.funding_payment"]
    fake.write("binance_perp.funding_payment", rows, monthly=True)


def test_a_perpetual_that_trades_and_has_no_funding_is_told(fake, caplog):
    pay = rows(["AUSDT"], "2024-01-30", "2024-02-03", "8h", names=("funding_rate",))
    unpaid(fake, pay)
    m = load({})
    assert set(m.cashflows.instrument) == {0}
    assert caplog.messages == [
        "no funding is known for 1 of 2 perpetuals that trade (BINANCE.UM:1000BUSDT): "
        "the run goes on as if they paid and got none"
    ]


def test_funding_that_may_not_be_due_yet_is_not_missed(fake, caplog):
    load({}, start="2024-01-30 01:00", stop="2024-01-30 07:00")
    load({})
    bars = rows(["AUSDT"], "2024-01-30", "2024-02-03", "1min", names=("open", "high", "low", "close"))
    del fake.about["binance_perp.candles_1m"]
    fake.write("binance_perp.candles_1m", bars, monthly=False)
    unpaid(fake, rows(["AUSDT"], "2024-01-30", "2024-02-03", "8h", names=("funding_rate",)))
    load({})  # the other one does not trade
    assert not caplog.messages


def test_a_simulation_tells_once_that_funding_is_missing(fake, caplog):
    class Idle(qx.Strategy):
        def data(self):
            return {"px": qx.bars("1min")}

        def schedule(self):
            return Every("1h")

        def decide(self, x, book, orders):
            pass

    unpaid(fake, rows(["AUSDT"], "2024-01-30", "2024-02-03", "8h", names=("funding_rate",)))
    qx.Run(Idle(), BOTH).simulate("2024-01-31", "2024-02-02")
    assert len([m for m in caplog.messages if "no funding is known" in m]) == 1


def test_a_part_that_still_grows_is_kept_apart(fake, monkeypatch):
    """What is on disk of the days before stays, and is what a simulation reads. Of the day itself old copies go."""
    streams, name, today = {"f": Stream("flow", "1min", ("level",))}, "binance_perp.flow_1m", pd.Timestamp("2024-02-02")
    whole = fake.about[name]
    files = lambda: {p for p in settings.cache_dir().glob("lake*/binance_perp.flow_1m/*/*.arrow")}

    def read_at(until: str) -> tuple[int, np.ndarray]:
        """How many files were read, and the table with the day up to then."""
        fake.about[name] = replace(whole, version=pd.Timestamp(until).value)  # each has files of its own
        fake.write(name, fake.flow[fake.flow.timestamp.between(today, until)], monthly=False, rules=RULES)
        parts = [p for p in fake.about[name].parts if p.first <= today.value]
        parts = tuple(replace(p, settled=p.first < today.value) for p in parts)
        fake.about[name] = replace(fake.about[name], parts=parts)
        shutil.rmtree(settings.cache_dir() / "catalog-3", ignore_errors=True)
        before = fake.reads
        flow = load(streams).f.level
        assert np.isfinite(flow[flow.end == pd.Timestamp(until).value + 60 * 10**9]).any()
        return fake.reads - before, flow.values

    fake.about[name] = replace(whole, parts=tuple(p for p in whole.parts if p.first < today.value))
    simulated = load(streams, stop="2024-02-02").f.level.values
    settled = files()
    fake.about[name] = whole
    first, flow = read_at("2024-02-02 05:01")
    second, later = read_at("2024-02-02 05:02")
    assert (first, second) == (1, 1), "the day that goes on, and none of those before"
    np.testing.assert_array_equal(flow[: len(simulated)], simulated)
    np.testing.assert_array_equal(later[: len(simulated)], simulated)
    assert settled < files() and len(files() - settled) == 2, "another run may be about to read the first"
    monkeypatch.setattr(store, "UNUSED", -1.0)
    read_at("2024-02-02 05:03")
    assert files() == settled
