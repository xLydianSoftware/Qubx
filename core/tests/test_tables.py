"""A day of paper trading arrives in QuestDB, in Redis streams and in files, once, also when a server was away."""

import contextlib
import csv
import json
from collections import defaultdict
from contextlib import closing
from typing import Any

import psycopg
import pytest
import qx
import redis
from qx.data import Tail
from qx.live import rows
from qx.live.csv_files import Csv
from qx.live.logs import logs
from qx.live.postgres import Postgres
from qx.live.questdb import TABLES, QuestDB, line
from qx.live.sinks import Delivery
from qx.live.store import Record, Store
from qx.live.streams import Streams
from servers import needs_docker, server, until
from test_data import fake  # noqa: F401
from test_paper import BOTH, MINUTE, NOW, Flips, trade_all_day, walk  # noqa: F401

RUN = {"strategy": "flips", "environment": "test", "bot_id": "bot", "run_id": "1", "team": "x"}


@pytest.fixture
def day(walk, tmp_path):  # noqa: F811
    """The path of its journal and the account at its end."""
    path = tmp_path / "s.db"
    day = qx.load(Flips().data(), BOTH, NOW, "2024-02-02")
    _, venue, store = trade_all_day(Flips(), day, Tail(Flips().data(), BOTH, "1D", NOW), path)
    account = venue.standing(venue.now)
    assert account["equity"] == pytest.approx(venue.account().equity["main"])
    for k in range(3):
        store.record(venue.now + k * MINUTE, "account", **account)
    behind = {"behind": {"slack": 40.0, "copy": 0.1}, "trouble": {"slack": "no answer"}}
    seen = {"bars": {"connected": 3, "failed": 2, "torn": 0, "raised": 1}}
    store.record(venue.now, "health", waiting=3, late=["px"], delay=0.5, paused=False, connections=seen, **behind)
    legs = {"one": {"rank": 7.0}, "each": {"size": {BOTH[0]: 2.0}, "worth": {BOTH[1]: 5.0}}}
    store.record(venue.now, "shown", one={"risk": 0.5}, each={"score": {BOTH[0]: -1.5}}, tables={"legs": legs})
    return path, account


def deliver(path, sink):
    store = Store(path)
    store.reached(sink.name, 0)
    one = Delivery(path, sink, (0.1,))
    one.start()
    return one


def arrived(one, path):
    store = Store(path)
    with contextlib.suppress(AssertionError):
        until(lambda: store.place(one.sink.name) == store.newest(), 15.0)
    one.stop()
    assert one.trouble is None


@needs_docker
def test_questdb_has_the_tables_that_dashboards_read(day):
    path, account = day
    fills, orders = Store(path).journal("fill"), Store(path).journal("order")
    with server("questdb/questdb:9.1.0", 9000, memory="1g") as at:
        db = QuestDB(f"http://127.0.0.1:{at.ports[0]}", RUN)
        one = deliver(path, db)
        until(lambda: one.trouble, 10.0)  # it is still starting
        arrived(one, path)

        def rows(sql):
            return db.execute(sql)["dataset"]

        until(lambda: rows("select count() from 'qubx.deals'") == [[len(fills)]])
        until(lambda: rows("select count() from 'qubx.signals'") == [[len(orders)]])
        until(lambda: rows("select count() from 'qubx.metrics'") == [[3 * (5 + 4 * len(BOTH)) + 2]])
        assert rows("select sum(amount), sum(fee_amount), count_distinct(order_id) from 'qubx.deals'")[0] == [
            pytest.approx(sum(f["qty"] for f in fills)),
            pytest.approx(-sum(f["fee"] for f in fills)),
            len({f["order"] for f in fills}),
        ]
        until(lambda: rows("select count() from wal_tables() where sequencerTxn > writerTxn") == [[0]])
        # an answer was lost: all of it comes again, also from the next process
        records = Store(path).after(0, most=-1)
        kinds = {table: rows(f"select count() from '{table}'") for table in (*TABLES, "flips_legs")}
        for again in (db, QuestDB(db.url, RUN)):
            again.known.learn(r.body for r in records if r.kind == "start")
            again.write(records)
        until(lambda: rows("select count() from wal_tables() where sequencerTxn > writerTxn") == [[0]])
        assert {table: rows(f"select count() from '{table}'") for table in kinds} == kinds
        equity = "select value, type, strategy, bot_id, is_live, custom from 'qubx.metrics' where metric_name = "
        assert rows(equity + "'total_capital' limit 1") == [
            [pytest.approx(account["equity"]), "stats", "flips", "bot", True, json.dumps({"team": "x"})]
        ]
        priced = "select symbol, exchange, asset, quote, value from 'qubx.metrics' where metric_name = 'price' limit 1"
        price = account["positions"][BOTH[0]]["price"]
        assert rows(priced) == [["AUSDT", "BINANCE.UM", "A", "USDT", pytest.approx(price)]]
        until(lambda: rows("select count() from 'flips_legs'") == [[2]])
        legs = rows("select symbol, size, rank, strategy, bot_id, is_live from 'flips_legs' order by symbol")
        assert legs == [["1000BUSDT", None, 7.0, "flips", "bot", True], ["AUSDT", 2.0, 7.0, "flips", "bot", True]]
        shown = "select metric_name, symbol, value from 'qubx.metrics' where type = 'shown' order by metric_name"
        assert rows(shown) == [["risk", None, 0.5], ["score", "AUSDT", -1.5]]
        health = "select metric_name, value, reason, scope from 'qubx.health' order by metric_name, scope"
        assert rows(health) == [
            ["behind_s", 0.1, None, "copy"],
            ["behind_s", 40.0, None, "slack"],
            ["connection_failed", 2.0, None, "bars"],
            ["connection_raised", 1.0, None, "bars"],
            ["connection_torn", 0.0, None, "bars"],
            ["context_degradation", 1.0, "data_late", "px"],
            ["context_degradation", 1.0, "sink_behind", "slack"],
            ["context_status", 1.0, None, None],
            ["decision_delay_s", 0.5, None, None],
            ["paused", 0.0, None, None],
            ["queue_size", 3.0, None, None],
        ]
        kept = "select table_name, ttlValue, ttlUnit from tables() order by table_name"
        assert [r for r in rows(kept) if r[0].startswith("qubx")] == [
            ["qubx.deals", 14, "WEEK"],
            ["qubx.health", 30, "DAY"],
            ["qubx.metrics", 30, "DAY"],
            ["qubx.signals", 14, "WEEK"],
        ]


@needs_docker
def test_a_table_that_was_there_is_left_as_it_is(day, caplog):
    path, _ = day
    records = [r for r in Store(path).after(0, most=-1) if r.kind == "fill"]
    with server("questdb/questdb:9.1.0", 9000, memory="1g") as at:
        db = QuestDB(f"http://127.0.0.1:{at.ports[0]}", RUN)
        columns = "(timestamp timestamp, symbol symbol, amount double)"
        old = f"create table 'qubx.deals' {columns} timestamp(timestamp) partition by day wal"
        until(lambda: made(db, old), 30.0)
        db.known.learn(Store(path).journal("start"))
        for _ in range(2):
            db.write(records)
        count = "select count(), count(record) from 'qubx.deals'"
        with pytest.raises(RuntimeError, match="Invalid column: record"):
            db.execute(count)
        until(lambda: db.execute("select count() from 'qubx.deals'")["dataset"] == [[2 * len(records)]])
    assert "qubx.deals has no DEDUP UPSERT KEYS" in caplog.text


def made(db, sql) -> bool:
    try:
        db.execute(sql)
    except OSError:  # it is still starting
        return False
    return True


def test_a_line_keeps_odd_text_whole_and_leaves_out_what_is_unknown():
    row = {"t": 'say "a\\b"', "strategy": "a b,c=d", "x": 1.5, "n": float("nan"), "b": True}
    assert line("my table", row, 7) == 'my\\ table,strategy=a\\ b\\,c\\=d t="say \\"a\\\\b\\"",x=1.5,b=t 7'


@needs_docker
def test_followers_read_the_streams_they_know(day):
    path, _ = day
    fills, orders = Store(path).journal("fill"), Store(path).journal("order")
    with server("redis:7-alpine", 6379) as at, closing(redis.Redis(port=at.ports[0], decode_responses=True)) as redis_:
        client: Any = redis_
        sink = Streams(f"redis://127.0.0.1:{at.ports[0]}", "bot")
        at.kill()
        one = deliver(path, sink)
        until(lambda: one.trouble)
        at.start()
        arrived(one, path)
        changes = [row for _, row in client.xrange("strategy:bot:position_changes")]
        assert len(changes) == len(fills)
        last = fills[-1]
        exchange, symbol = last["instrument"].split(":")
        assert changes[-1] == {
            "timestamp": changes[-1]["timestamp"],
            "symbol": symbol,
            "exchange": exchange,
            "price": str(last["price"]),
            "target_quantity": str(last["held"]),
            "target_leverage": str(round(last["held"] * last["price"] / last["equity"], 4)),
        }
        targets = [row for _, row in client.xrange("strategy:bot:targets")]
        assert [float(t["target_size"]) for t in targets] == [o["qty"] for o in orders if o["code"] % 16 == 3]
        assert client.xlen("strategy:bot:signals") == len(orders)


def test_files_have_the_columns_of_the_old_ones(day, tmp_path):
    path, account = day
    arrived(deliver(path, Csv(tmp_path / "logs", "flips", run_id="7")), path)
    found = {p.name: list(csv.DictReader(p.open())) for p in (tmp_path / "logs").iterdir()}
    fills = Store(path).journal("fill")
    held = defaultdict(float)
    for f in found["flips_main_executions.csv"]:
        held[f"{f['exchange']}:{f['symbol']}"] += float(f["filled_qty"])
    positions = {f"{p['exchange']}:{p['symbol']}": p for p in found["flips_main_positions.csv"]}
    assert len(found["flips_main_executions.csv"]) == len(fills)
    assert len(found["flips_main_portfolio.csv"]) == 3 * len(BOTH)
    for name in BOTH:
        assert float(positions[name]["quantity"]) == pytest.approx(held[name])
    made = sum(float(p["pnl_quoted"]) - float(p["commissions_quoted"]) for p in positions.values())
    assert account["capital"] + made == pytest.approx(account["equity"])
    assert float(found["flips_main_balance.csv"][0]["total"]) == pytest.approx(account["equity"])


@needs_docker
def test_postgres_has_the_logs_once(day):
    path, account = day
    fills, orders = Store(path).journal("fill"), Store(path).journal("order")
    with server("postgres:17-alpine", 5432, environment={"POSTGRES_PASSWORD": "x"}) as at:
        sink = Postgres(f"postgresql://postgres:x@127.0.0.1:{at.ports[0]}/postgres", "bot", "flips", run_id="7")
        one = deliver(path, sink)
        until(lambda: one.trouble, 10.0)  # it is still starting
        arrived(one, path)
        records = Store(path).after(0, most=-1)
        with psycopg.connect(sink.url) as db:

            def rows(sql):
                return db.execute(sql).fetchall()

            counts = [(len(fills), len(orders), 3 * len(BOTH), 3)]
            tables = ("executions", "signals", "positions", "balance")
            ask = "select " + ", ".join(f"(select count(*) from qubx_logs_{table})" for table in tables)
            assert rows(ask) == counts
            # an answer was lost, and then the server too
            sink.write(records)
            db.rollback()
            at.kill()
            with pytest.raises(psycopg.Error):
                sink.write(records)
            at.start()
        until(lambda: works(lambda: sink.write(records)))
        again = Store(path)
        again.record(0, "fill", **{k: v for k, v in fills[0].items() if k not in ("time", "kind")})
        sink.write(again.after(records[-1].id))
        with psycopg.connect(sink.url) as db:
            assert rows(ask) == [(len(fills) + 1, *counts[0][1:])]
            whole = (
                "select sum(filled_qty), min(strategy_name), min(run_id) from qubx_logs_executions where timestamp > "
            )
            assert rows(whole + "'2000-01-01'") == [(pytest.approx(sum(f["qty"] for f in fills)), "flips", "7")]
            first = "select extract(epoch from min(timestamp)) from qubx_logs_executions where timestamp > '2000-01-01'"
            assert float(rows(first)[0][0]) == pytest.approx(min(f["time"] for f in fills) / 1e9, abs=1e-5)
            assert rows("select total from qubx_logs_balance limit 1") == [(pytest.approx(account["equity"]),)]


def works(what) -> bool:
    try:
        what()
    except OSError:
        return False
    except psycopg.Error:
        return False
    return True


def test_what_an_instrument_is_comes_from_the_start_and_not_from_its_name():
    known = rows.Instruments()
    dated, inverse = "BINANCE.UM:BTCUSDT_251226", "BINANCE.CM:BTCUSD_PERP"
    known.learn([{"instruments": {dated: {"base": "BTC", "quote": "USDT"}, inverse: {"base": "BTC", "quote": "USD"}}}])
    assert known.row(dated) == {"symbol": "BTCUSDT_251226", "exchange": "BINANCE.UM", "asset": "BTC", "quote": "USDT"}
    fill = {"instrument": inverse, "qty": 1.0, "price": 9.0, "fee": -0.1, "maker": False, "order": 1}
    assert rows.deal(Record(2, 0, "fill", fill), known)["fee_currency"] == "USD"
    assert logs(Record(2, 0, "fill", fill), "SWAP", known)["executions"][0]["commissions_quoted"] == "USD"
