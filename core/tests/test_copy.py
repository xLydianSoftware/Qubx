"""A run goes on from Redis alone, and from nothing that Redis only half has."""

import json
import sqlite3
from contextlib import closing

import pytest
import qx
import redis
from qx.data import Tail
from qx.live import copy
from qx.live.copy import Copy, Overtaken
from qx.live.store import Store
from servers import free_port, needs_docker, server, until
from test_data import fake  # noqa: F401
from test_paper import BOTH, MINUTE, NOW, Anything, Flips, trade_all_day, walk  # noqa: F401

pytestmark = needs_docker
FAST = (0.05,)


@pytest.fixture(scope="module")
def at():
    with server("redis:7-alpine", 6379, command=("redis-server", "--appendonly", "yes")) as it:
        yield it


@pytest.fixture
def client(at):
    with closing(redis.Redis(port=at.ports[0], decode_responses=True)) as client:
        until(lambda: answers(client))
        client.flushall()
        yield client


@pytest.fixture
def copied(at, client, tmp_path):
    """Makes the copy of a file, started; all are stopped in the end."""
    made = []

    def make(path, start=True, patience=5.0):
        one = Copy(f"redis://127.0.0.1:{at.ports[0]}", "bot", FAST, patience)
        one.recall(path)
        if start:
            one.start(path)
            made.append(one)
        return one

    yield make
    for one in made:
        one.stop(5.0)


def answers(client):
    try:
        return client.ping()
    except redis.RedisError:
        return False


def steps(store, first, last):
    for k in range(first, last + 1):
        with store.step():
            store.record(k, "fill", k=k, x=float("nan"))
            store.save_state("S", k, {"k": k})
            store.reached("sink", k)


def all_of(path):
    with closing(sqlite3.connect(path)) as db:
        return [db.execute(f"select * from {table}").fetchall() for table in ("journal", "state", "places")]


def test_a_new_machine_has_all_of_it(copied, tmp_path):
    old, new = tmp_path / "old.db", tmp_path / "new.db"
    store = Store(old)
    first = copied(old)
    steps(store, 1, 500)
    assert first.stop()
    second = copied(new)
    assert all_of(new) == all_of(old) and len(all_of(new)[0]) == 500
    store = Store(new)
    steps(store, 501, 510)
    assert [r.id for r in store.after(500)] == list(range(501, 511))
    assert second.stop()
    copied(tmp_path / "third.db", start=False)
    assert all_of(tmp_path / "third.db") == all_of(new)


def test_state_and_journal_are_of_the_same_step_whenever_the_machine_goes(copied, client, tmp_path):
    store = Store(tmp_path / "s.db")
    copied(tmp_path / "s.db")
    seen, k = set(), 0
    while len(seen) < 5:
        steps(store, k := k + 1, k)
        assert k < 50_000, "the copy does not follow"
        with client.pipeline(transaction=True) as ask:
            entries, kept = ask.xrevrange("qx:bot:journal", count=1).get("qx:bot:kept").execute()
        if entries:
            last = int(entries[0][0].split("-")[0])
            assert json.loads(json.loads(kept)["states"]["S"][1]) == {"k": last}
            seen.add(last)


def test_a_file_that_is_ahead_stays_and_the_copy_catches_up(copied, client, tmp_path):
    path = tmp_path / "s.db"
    store = Store(path)
    first = copied(path)
    steps(store, 1, 10)
    assert first.stop()
    steps(store, 11, 20)
    copied(path)
    until(lambda: client.xlen("qx:bot:journal") == 20)
    assert len(all_of(path)[0]) == 20


def test_a_file_that_is_behind_gets_the_rest(copied, tmp_path):
    path, older = tmp_path / "s.db", tmp_path / "older.db"
    store = Store(path)
    first = copied(path)
    steps(store, 1, 10)
    with closing(sqlite3.connect(older)) as db:
        store._db.backup(db)
    steps(store, 11, 20)
    assert first.stop()
    copied(older, start=False)
    assert all_of(older) == all_of(path)


def test_a_file_of_another_run_is_refused(copied, tmp_path):
    first = copied(tmp_path / "s.db")
    steps(Store(tmp_path / "s.db"), 1, 10)
    assert first.stop()
    for name, n in (("shorter", 5), ("longer", 15)):
        other = Store(tmp_path / name)
        for k in range(n):
            other.record(k, "start", of="another")
        with pytest.raises(Overtaken, match="different runs"):
            copied(tmp_path / name)


def test_a_run_whose_name_another_has_taken_must_end(copied, tmp_path):
    old, new = tmp_path / "old.db", tmp_path / "new.db"
    first = copied(old)
    steps(Store(old), 1, 5)
    until(lambda: first._redis.xlen("qx:bot:journal") == 5)
    second = copied(new)
    Store(new).record(9, "start", of="the new one")
    until(lambda: first._redis.xlen("qx:bot:journal") == 6)
    steps(Store(old), 6, 6)
    until(lambda: first.overtaken)
    assert second.overtaken is None


@pytest.mark.parametrize("strategy", [Flips(), Anything()])
def test_a_run_that_moves_to_other_machines_ends_like_one_that_stayed(copied, walk, tmp_path, strategy):  # noqa: F811
    day = qx.load(strategy.data(), BOTH, NOW, "2024-02-02")
    cuts = [NOW.value + 5 * MINUTE * k for k in (2, 3, 40, 41, 100, 171, 250, 288)]
    ends, machines = [], iter(range(100))

    def moves(path):
        assert here.pop().stop()
        path.unlink()
        new = tmp_path / f"machine {next(machines)}"
        here.append(copied(new))
        return new

    for path, times in ((tmp_path / "stays", ()), (tmp_path / "moves", cuts)):
        here = [copied(path)] if times else []
        tail = Tail(strategy.data(), BOTH, "1D", NOW)
        fills, venue, store = trade_all_day(strategy, day, tail, path, times, moves=moves)
        ends.append((fills, store.journal("decision"), venue.account()))
    assert next(machines) == len(cuts) and len(ends[0][0]) > 50
    assert ends[0] == ends[1]


def test_no_start_while_redis_is_away(tmp_path):
    gone = Copy(f"redis://127.0.0.1:{free_port()}", "bot", FAST, patience=0.5)
    with pytest.raises(ConnectionError, match="does not start"):
        gone.recall(tmp_path / "s.db")
    assert not (tmp_path / "s.db").exists()


@pytest.mark.parametrize("trouble", ["dies", "hangs", "loses all"])
def test_the_run_goes_on_without_redis_and_the_copy_catches_up(at, client, copied, tmp_path, trouble, monkeypatch):
    monkeypatch.setitem(copy.LIMITS, "socket_timeout", 0.5)
    path = tmp_path / "s.db"
    store, one = Store(path), copied(path)
    steps(store, 1, 10)
    until(lambda: client.xlen("qx:bot:journal") == 10)
    if trouble == "dies":
        at.kill()
    elif trouble == "hangs":
        at.pause()
    else:
        client.flushall()
    steps(store, 11, 300)
    if trouble != "loses all":
        until(lambda: one.trouble)
        assert not one.overtaken
        at.start() if trouble == "dies" else at.unpause()
    until(lambda: answers(client) and client.xlen("qx:bot:journal") == 300)
    until(lambda: one.trouble is None)
    assert one.stop()
    copied(tmp_path / "new.db", start=False)
    assert all_of(tmp_path / "new.db") == all_of(path)


def test_others_see_the_run_in_redis(at, client, tmp_path):
    copy = Copy(f"redis://127.0.0.1:{at.ports[0]}", "seen")
    copy.recall(tmp_path / "s.db")
    copy.start(tmp_path / "s.db")
    copy.seen = {"state": {"exchanges": {}}, "info": {"schema_version": 1}}
    until(lambda: client.get("state:seen:info"))
    assert json.loads(client.get("state:seen:state")) == {"exchanges": {}}
    copy.seen = {**copy.seen, "state": {"exchanges": {"X": 1}}}
    until(lambda: json.loads(client.get("state:seen:state")) == {"exchanges": {"X": 1}})
    copy.stop()
