"""Every record reaches a sink, in order, whatever happens to the sink or to us, and a run never waits for one."""

from threading import Event
from time import monotonic, sleep

import pytest
from qx.live.sinks import Delivery, Unwritable
from qx.live.store import Store

FAST = (0.01,)


class Kept:
    name = "kept"

    def __init__(self):
        self.records, self.fails, self.closed = [], 0, False

    def write(self, records):
        if self.fails:
            self.fails -= 1
            raise ConnectionError("nobody there")
        self.records += records

    def close(self):
        self.closed = True


def until(true, within=5.0):
    end = monotonic() + within
    while not true():
        assert monotonic() < end, "it took too long"
        sleep(0.005)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "run.db"


def written(path, n, kind="fill"):
    store = Store(path)
    for k in range(n):
        store.record(k, kind, k=k)
    return store


def test_all_records_arrive_in_order_after_failures(path):
    sink = Kept()
    sink.fails = 3
    delivery = Delivery(path, sink, FAST)
    delivery.start()
    store = written(path, 1, "start")
    until(lambda: delivery.trouble)
    assert "nobody there" in str(delivery.trouble)
    written(path, 2500)
    until(lambda: len(sink.records) == 2501)
    assert [r.id for r in sink.records] == list(range(1, 2502)) and delivery.trouble is None
    assert sink.records[7].body == {"k": 6}
    store.record(9, "stop")
    delivery.stop()
    assert sink.records[-1].kind == "stop" and sink.closed


def test_the_next_run_goes_on_where_the_sink_was(path):
    first, gone = Kept(), Kept()
    delivery = Delivery(path, first, FAST)
    delivery.start()
    written(path, 3, "start")
    delivery.stop()
    written(path, 2)
    gone.fails = 10**9
    delivery = Delivery(path, gone, FAST)
    delivery.start()
    until(lambda: delivery.trouble)
    delivery.stop()
    second = Kept()
    delivery = Delivery(path, second, FAST)
    delivery.start()
    delivery.stop()
    assert [r.id for r in second.records] == [4, 5]


def test_a_new_sink_begins_with_the_current_run(path):
    written(path, 5)
    sink = Kept()
    delivery = Delivery(path, sink)
    delivery.start()
    written(path, 1, "start")
    written(path, 2)
    delivery.stop()
    assert [r.id for r in sink.records] == [6, 7, 8]


def test_a_sink_that_hangs_delays_nothing(path):
    store, hangs = written(path, 1, "start"), Event()

    class Hangs(Kept):
        def write(self, records):
            hangs.wait()

    delivery = Delivery(path, Hangs())
    delivery.start()
    began = monotonic()
    for k in range(50):
        with store.step():
            store.journal("start")
            store.record(k, "fill")
    assert monotonic() - began < 2.0
    delivery.stop(within=0.05)
    hangs.set()


def test_steps_and_sinks_can_write_at_the_same_time(path):
    """A step that reads before it writes must not fail because a sink has written in between."""
    store, sinks = Store(path), [Kept() for _ in range(4)]
    for k, sink in enumerate(sinks):
        sink.name = f"kept {k}"
    deliveries = [Delivery(path, sink) for sink in sinks]
    for delivery in deliveries:
        delivery.start()
    for k in range(300):
        with store.step():
            store.journal("start")
            sleep(0.0005)
            store.record(k, "fill")
    for delivery in deliveries:
        delivery.stop()
    assert all(len(sink.records) == 300 for sink in sinks)


@pytest.mark.parametrize("why", [Unwritable("no such number"), KeyError("instrument")])
def test_a_record_that_can_never_be_written_does_not_hold_up_the_others(path, why):
    class Picky(Kept):
        def write(self, records):
            if any(r.kind == "odd" for r in records):
                raise why
            super().write(records)

    sink = Picky()
    delivery = Delivery(path, sink, FAST)
    delivery.start()
    written(path, 700)
    written(path, 1, "odd")
    written(path, 700)
    until(lambda: any(r.kind == "message" for r in sink.records))
    delivery.stop()
    assert [r.body["k"] for r in sink.records if r.kind == "fill"] == [*range(700)] * 2
    (told,) = [r.body for r in sink.records if r.kind == "message"]
    assert told["text"].startswith("kept leaves out record 701, a odd") and delivery.trouble is None


def test_a_step_waits_a_minute_for_who_else_writes(path):
    assert Store(path)._db.execute("pragma busy_timeout").fetchone() == (60_000,)
