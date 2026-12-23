"""
What a stopped paper run left must be read by a later version as it was meant, or refused.

`data/kept.json` was written once. When these tests fail because something else is kept now, raise `LAYOUT` in
`live/paper.py` and write it anew: `python tests/test_kept.py`.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qx.live.loop import PAPER, left_in
from qx.live.paper import LAYOUT, Paper
from qx.live.running import Running
from qx.live.store import Store, packed, unpacked
from qx.live.ticking import PAPER as ON_EVENTS
from qx.live.ticking import Ticking
from qx.live.venue import Command
from qx.market import Instrument
from qx.orders import LIMIT, MARKET, STOP
from test_running import LATENCY, START, Maker, S, a_market, piece

SAMPLE = Path(__file__).parent / "data" / "kept.json"
COINS = (
    Instrument("X:A", tick=0.1, lot=0.1, taker=0.0005, maker=0.0002),
    Instrument("X:B", tick=0.1, lot=0.1, taker=0.0005, maker=0.0002),
)


def on_bars(kept: dict[str, Any] | None = None) -> Paper:
    prices = SimpleNamespace(bars=SimpleNamespace(close=SimpleNamespace(values=np.full((1, 2), 100.0))))
    tail: Any = SimpleNamespace(began=START, instruments=COINS, names=("X:A", "X:B"), window=lambda t: prices)
    return Paper(tail, 1000.0, kept)


def on_events(store: Store) -> Ticking:
    market = a_market(0)
    running = Running(Maker(), market, START, 1000.0, LATENCY)
    tail: Any = SimpleNamespace(began=START, window=lambda t: market)
    nothing: Any = None
    return Ticking(Maker(), tail, nothing, nothing, running, store)


def write(store: Store) -> dict[str, Any]:
    """Both kinds with positions, orders that rest and wait, and things on their way."""
    bars = on_bars()
    bars.send([Command(1, MARKET, "X:A", 3.0, 0.0, 0), Command(2, LIMIT, "X:A", 1.0, 90.0, 7)])
    bars.contracts["X:A"].meet(START, START + 60 * S, (100.0, 101.0, 99.0, 100.5))
    bars.send([Command(3, STOP, "X:A", -3.0, 80.0, 0), Command(4, MARKET, "X:B", 1.0, 0.0, 0)])
    bars._share()
    bars._charged.add((START + 1, "X:A"))
    events, market = on_events(store), a_market(0)
    for end in range(10, 101, 10):
        until = START + end * S
        events.running.meet(piece(market.events[0], until - 10 * S - (end == 10), until), until)
        events.running.decide(market, until, until)
    # answers of the venue are still on their way, a fill among them, and then new orders to it
    for soon in (until + S // 20, until + S // 10):
        events.running.meet(piece(market.events[0], soon - S // 20, soon), soon)
        events.running.decide(market, soon, soon)
    events._paid.add((START + 1, "X:A"))
    events.save()
    return {PAPER: bars.kept(), ON_EVENTS: store.load_state(ON_EVENTS)}


def sample() -> dict[str, Any]:
    return json.loads(SAMPLE.read_text())


def test_what_was_kept_is_read_whole(tmp_path):
    """Whoever goes on from it, and stops at once, keeps the same again."""
    before, store = sample(), Store(tmp_path / "s.db")
    assert before[PAPER]["layout"] == before[ON_EVENTS]["layout"] == LAYOUT
    assert json.loads(json.dumps(on_bars(before[PAPER]).kept())) == before[PAPER]
    events = on_events(store)
    events.resume(before[ON_EVENTS])
    events.save()
    assert store.load_state(ON_EVENTS) == before[ON_EVENTS]
    assert events.running.book["qty"].any() and events.running.book["resting"].any()


def test_another_layout_is_refused(tmp_path):
    store, kept = Store(tmp_path / "s.db"), sample()[PAPER]
    for other in (LAYOUT + 1, None):
        store.save_state(PAPER, START, kept | {"layout": other})
        with pytest.raises(ValueError, match=f"has layout {other} and this version of qx goes on from {LAYOUT}"):
            left_in(store, PAPER, 1000.0)


@pytest.mark.parametrize("field", ["qty", "rank", "came", "made"])
def test_the_engine_refuses_a_field_it_does_not_know(tmp_path, field):
    kept, events = sample()[ON_EVENTS], on_events(Store(tmp_path / "s.db"))
    engine = unpacked(kept["engine"])
    other = engine.replace(field.encode(), field[:-1].encode() + b"_")
    assert other != engine
    with pytest.raises(ValueError, match=f"cannot read it.*{field[:-1]}_"):
        events.resume(kept | {"engine": packed(other)})


if __name__ == "__main__":
    SAMPLE.parent.mkdir(exist_ok=True)
    SAMPLE.write_text(json.dumps(write(Store(":memory:")), indent=1) + "\n")
