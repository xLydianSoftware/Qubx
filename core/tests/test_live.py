import sqlite3
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from given import given
from qx import Market, Panel, StatefulStrategy, Strategy, Stream, Table, simulate
from qx.live.exchange import Trade
from qx.live.gate import Gate
from qx.live.session import Session, Unexplained
from qx.live.store import Store
from qx.live.venue import Account
from qx.orders import TARGET
from qx.schedule import Every
from test_engine import Cross, market

SECOND = 1_000_000_000


def test_gate_waits_for_every_series_then_for_the_deadline():
    gate = Gate(frozenset({("ohlc", "A"), ("ohlc", "B")}), wait="20s")
    t = 3600 * SECOND
    gate.closed("ohlc", "A", t)
    assert not gate.ready(t, t + SECOND)
    assert gate.open(t) == {("ohlc", "B")}
    assert gate.ready(t, t + 20 * SECOND)  # B is late
    gate.moved_on("ohlc", "B", t + SECOND)  # nothing traded in B before t
    assert gate.ready(t, t + SECOND)
    assert not gate.ready(t + 3600 * SECOND, t + SECOND)


MONEY = {"main": 100_000.0}


class PaperVenue:
    """Fills targets at the close they were decided on, for the test only."""

    def __init__(self, m: Market):
        self.m, self.qty, self.sent = m, {}, []

    def account(self) -> Account:
        return Account(0, dict(self.qty), {}, {}, {}, {}, {}, MONEY, MONEY)

    def trades(self, since):
        return []

    def arrived(self, ids):
        return {c.id for c in self.sent} & set(ids)

    def send(self, commands):
        self.sent += commands
        self.qty.update({c.instrument: c.qty for c in commands if c.code == TARGET})


def go(session: Session, t: int, **more):
    orders = session.decide(t, **more)
    session.send()
    return orders


def window(m: Market, rows: int):
    def cut(t: int) -> Market:
        last = np.searchsorted(m.bars.end, t, side="right")
        rows_ = slice(max(0, last - rows), last)
        columns = {k: Panel(p.values[rows_], p.end[rows_], p.instruments) for k, p in m.bars.columns.items()}
        px = Table("ohlc", columns, m.bars.starts[rows_])
        return Market(m.instruments, px, {"px": px})

    return cut


def test_live_decides_what_the_simulation_decided(tmp_path):
    m = market(4000, 3)
    venue = PaperVenue(m)
    session = Session(Cross(), window(m, 3000), venue, Store(tmp_path / "s.db"))
    session.start()
    times = m.bars.end[3000:3999]
    first = simulate(Cross(), m, pd.Timestamp(times[0] - 1), pd.Timestamp(times[-1]), latency=None)
    for t in times:
        go(session, int(t))
    sides = [(c.instrument, np.sign(c.qty)) for c in venue.sent]
    assert len(sides) > 10
    assert sides == list(zip(first.fills.instrument, np.sign(first.fills.qty), strict=True))


def test_restart_keeps_positions_and_refuses_strange_ones(tmp_path):
    m = market(500, 2)
    venue, store = PaperVenue(m), Store(tmp_path / "s.db")
    session = Session(Cross(), window(m, 400), venue, store)
    session.start()
    t = int(m.bars.end[450])
    for c in go(session, t):
        session.on_fill(Trade("", c.id, c.instrument, c.qty, 100.0, 0.0, t))
    held = dict(venue.qty)
    Session(Cross(), window(m, 400), venue, store).start()
    assert venue.qty == held
    venue.qty["X:C0"] += 5.0
    with pytest.raises(Unexplained, match="X:C0"):
        Session(Cross(), window(m, 400), venue, store).start()


class Exchange(PaperVenue):
    """Fills like it, lists its trades, and takes an order id once."""

    def __init__(self, m: Market):
        super().__init__(m)
        self.now, self.ids, self.listed = 0, set(), []

    def account(self) -> Account:
        return Account(self.now, dict(self.qty), {}, {}, {}, {}, {}, MONEY, MONEY)

    def trades(self, since):
        return [trade for trade in self.listed if trade.time >= since]

    def send(self, commands):
        for c in commands:
            assert c.id not in self.ids, "the venue has seen this id"
            self.ids.add(c.id)
            before = self.qty.get(c.instrument, 0.0)
            self.trade(c.instrument, c.qty - before, c.id)
            self.sent.append(c)

    def trade(self, name, qty, order):
        self.qty[name] = self.qty.get(name, 0.0) + qty
        self.listed.append(Trade(f"T{len(self.listed)}", order, name, qty, 100.0, 0.0, self.now))


@dataclass(frozen=True)
class Flips(Strategy):
    """Orders at every decision."""

    def data(self):
        return {"px": Stream("ohlc")}

    def schedule(self):
        return "1h"

    def signals(self, d):
        return Closes(d.px.close)

    def decide(self, x, book, orders):
        for i in range(len(x.close)):
            orders.target(i, -10.0 if book.qty[i] > 0 else 10.0)


class Closes(NamedTuple):
    close: Panel


def lost_after(tmp_path, copied, decisions):
    """A run whose machine is gone, with a copy of its journal that ends after `copied` decisions."""
    m = market(500, 2)
    venue, path = Exchange(m), tmp_path / "s.db"
    store = Store(path)
    session = Session(Flips(), window(m, 50), venue, store)
    venue.now = int(m.bars.end[59])
    session.start()
    for k in range(decisions):
        venue.now = t = int(m.bars.end[60 + k])
        told = len(venue.listed)
        go(session, t)
        for trade in venue.listed[told:]:
            session.on_fill(trade)
        if k + 1 == copied:
            with sqlite3.connect(tmp_path / "copy.db") as copy:
                store._db.backup(copy)
    venue.now += SECOND
    return m, venue, Store(tmp_path / "copy.db")


def test_a_start_from_an_older_copy_uses_no_id_twice(tmp_path):
    m, venue, copy = lost_after(tmp_path, copied=2, decisions=5)
    session = Session(Flips(), window(m, 50), venue, copy)
    session.start()
    known = set(venue.ids)
    sent = go(session, int(m.bars.end[66]))
    assert len(sent) == 2 and not known & {c.id for c in sent}


def test_a_start_from_an_older_copy_takes_the_trades_it_lacks_from_the_venue(tmp_path):
    m, venue, copy = lost_after(tmp_path, copied=2, decisions=5)
    Session(Flips(), window(m, 50), venue, copy).start()
    fills = copy.journal("fill")
    assert [f["trade"] for f in fills] == [t.id for t in venue.listed] and len(fills) == 10
    assert {f["instrument"]: f["held"] for f in fills} == venue.qty
    Session(Flips(), window(m, 50), venue, copy).start()
    assert len(copy.journal("fill")) == 10, "each is written once"


def test_a_trade_of_somebody_else_is_still_unexplained(tmp_path):
    m, venue, copy = lost_after(tmp_path, copied=2, decisions=3)
    venue.trade("X:C0", 5.0, order=0)
    with pytest.raises(Unexplained, match="X:C0"):
        Session(Flips(), window(m, 50), venue, copy).start()


@pytest.mark.parametrize("late", ["skip", "hold"])
def test_late_bars_stop_one_instrument_or_the_whole_decision(tmp_path, late):
    class Both(StatefulStrategy):
        def schedule(self):
            return Every("1min")

        def state(self, d):
            return given(decisions=np.full(len(d.names), 0.0))

        def decide(self, x, book, orders, state):
            for i in range(2):
                state.decisions[i] += 1
                orders.target(i, state.decisions[i])

    Both.late = lambda self: late
    m = market(100, 2)
    venue, store = PaperVenue(m), Store(tmp_path / "s.db")
    session = Session(Both(), window(m, 50), venue, store)
    session.start()
    first, second, third = (int(t) for t in m.bars.end[60:63])
    for c in go(session, first):
        session.on_fill(Trade("", c.id, c.instrument, c.qty, 100.0, 0.0, first + 1))
    a, b = m.names
    go(session, second, late=frozenset({("px", a)}))
    assert venue.qty == ({a: 1.0, b: 2.0} if late == "skip" else {a: 1.0, b: 1.0})
    kind = "decision" if late == "skip" else "hold"
    assert [r["late"] for r in store.journal(kind) if r["time"] == second] == [[["px", a]]]
    if late == "hold":
        Session(Both(), window(m, 50), venue, store).start()  # the fills before the hold still explain the positions
    go(session, third)
    assert venue.qty == ({a: 2.0, b: 3.0} if late == "skip" else {a: 2.0, b: 2.0})


def test_an_unknown_rule_for_late_bars_is_an_error(tmp_path):
    class Odd(Cross):
        def late(self):
            return "wait"

    m = market(100, 2)
    with pytest.raises(ValueError, match="'skip' or 'hold'"):
        Session(Odd(), window(m, 50), PaperVenue(m), Store(tmp_path / "s.db")).start()


@dataclass(frozen=True)
class Pairs(StatefulStrategy):
    """Counts per pair and per hour of the day; trades what it counted."""

    pairs: tuple[str, ...]

    def schedule(self):
        return Every("1min")

    def late(self):
        return "hold"

    def state(self, d):
        n = len(self.pairs)
        return given(
            seen=np.zeros(n), by_hour=np.zeros((24, n)), open=np.zeros(n, np.bool_), calls=np.zeros(len(d.names))
        )

    def axes(self, d):
        hours = [str(h) for h in range(24)]
        return {"seen": (self.pairs,), "by_hour": (hours, self.pairs), "open": (self.pairs,)}

    def signals(self, d):
        return given(at=np.array([d.names.index(p) for p in self.pairs]))

    def decide(self, x, book, orders, state):
        hour = book.now() // (3600 * SECOND) % 24
        for j, i in enumerate(x.at):
            state.seen[j] += j + 1
            state.by_hour[hour, j] += state.seen[j]
            state.open[j] = ~state.open[j]
            state.calls[i] += 1.0
            orders.target(i, state.calls[i] * state.seen[j] + state.by_hour.sum(axis=0)[j] + state.open[j])


def test_a_restart_before_every_decision_changes_nothing(tmp_path):
    m = market(200, 2)
    sent = []
    for restarts in (False, True):
        venue, store = Exchange(m), Store(tmp_path / f"{restarts}.db")
        session = Session(Pairs(m.names), window(m, 50), venue, store)
        session.start()
        for t in m.bars.end[60:90]:
            if restarts:
                session = Session(Pairs(m.names), window(m, 50), venue, store)
                session.start()
            go(session, int(t))
        sent.append(venue.sent)
    assert len(sent[0]) == 60 and sent[0] == sent[1]


def test_memory_follows_the_names_when_the_list_changes(tmp_path):
    m = market(200, 3)
    a, b, c = m.names
    venue, store = Exchange(m), Store(tmp_path / "s.db")
    first, second = (int(t) for t in m.bars.end[60:62])
    for pairs, t in (((a, b), first), ((c, b), second)):
        session = Session(Pairs(pairs), window(m, 50), venue, store)
        session.start()
        go(session, t)
    state = store.load_state("Pairs")
    assert state and state["seen"] == {a: 1.0, b: 4.0, c: 1.0}


def test_what_a_session_cannot_keep_or_send_is_an_error(tmp_path):
    m = market(100, 2)

    class Nameless(Pairs):
        def axes(self, d):
            return {}

    class Skips(Pairs):
        def late(self):
            return "skip"

    class Forgets(Pairs):
        def axes(self, d):
            return super().axes(d) | {"by_hour": (self.pairs,)}

    class Twins(Pairs):
        def axes(self, d):
            return super().axes(d) | {"seen": (("same", "same"),)}

    class Fixed(Pairs):
        def state(self, d):
            return given(seen=0.0)

    class Moves(Pairs):
        def decide(self, x, book, orders, state):
            orders.transfer(0, 1, 5.0)

    for kind, error, text in (
        (Nameless, ValueError, "'by_hour' has the shape .24, 2."),
        (Skips, ValueError, "only 'hold'"),
        (Forgets, ValueError, "'by_hour' has the shape .24, 2."),
        (Twins, ValueError, "the same name"),
        (Fixed, TypeError, "'seen' is 0.0, which nothing can write into"),
        (Moves, NotImplementedError, "between accounts"),
    ):
        session = Session(kind(m.names), window(m, 50), PaperVenue(m), Store(tmp_path / f"{kind.__name__}.db"))
        with pytest.raises(error, match=text):
            session.start()
            go(session, int(m.bars.end[60]))


def test_the_journal_has_the_whole_book_whenever_it_changed(tmp_path):
    m = market(4000, 3)
    venue, store = PaperVenue(m), Store(tmp_path / "s.db")
    session = Session(Cross(), window(m, 3000), venue, store)
    session.start()
    seen = []
    for t in m.bars.end[3000:3200]:
        seen.append((int(t), dict(venue.account().qty)))
        go(session, int(t))
    books = store.journal("book")
    changed = [s for before, s in zip([(0, None), *seen], seen, strict=False) if s[1] != before[1]]
    assert 1 < len(changed) < len(seen)
    assert [(b["time"], b["positions"]) for b in books] == changed
    assert all(b["equity"] > 0 for b in books)


def test_a_journal_can_be_read_in_the_order_it_was_written(tmp_path):
    store = Store(tmp_path / "a.db")
    for time, kind in (3, "fill"), (1, "book"), (2, "order"), (2, "fill"):
        store.record(time, kind)
    assert [(r["kind"], r["time"]) for r in store.journal("book", "fill")] == [("fill", 3), ("book", 1), ("fill", 2)]
