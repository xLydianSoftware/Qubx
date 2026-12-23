"""A tail that is fed row by row shows what `load` shows once the lake has the rows."""

import subprocess
import sys
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import pytest
import qx
from qx import Session, Stream, bars
from qx.data import Tail
from test_data import BOTH, RULES, fake  # noqa: F401, a fixture

A, B = BOTH
MINUTE = 60 * 10**9
NOW = pd.Timestamp("2024-02-01")
STREAMS = {
    "px": bars("1min"),
    "slow": Stream("flow", "1h", history="1D"),
    "late": Stream("flow", "8h", ("level",), delay="3h"),
    "day": Stream("flow", Session("XNYS")),
}


@pytest.fixture
def tail(fake):  # noqa: F811
    return Tail(STREAMS, BOTH, "1D", NOW)


def rows_after(market, since):
    """Every cell of a loaded market that ends after `since`, as arguments of `add`."""
    for stream, table in market.data.items():
        columns = STREAMS[stream].columns or tuple(table.columns)
        end = np.append(table.start[1:], table.end[-1] - (table.end[0] - table.start[1]))
        for k in np.flatnonzero(end > since.value):
            for i, name in enumerate(market.names):
                yield stream, name, int(end[k]), {c: table.columns[c].values[k, i] for c in columns}


def assert_same(window, truth):
    assert window.names == truth.names and window.instruments == truth.instruments
    for name, table in {**truth.data, "prices": truth.prices}.items():
        got = window.prices if name == "prices" else window.data[name]
        np.testing.assert_array_equal(got.start, table.start)
        for c, panel in got.columns.items():
            np.testing.assert_array_equal(panel.end, table.columns[c].end)
            np.testing.assert_array_equal(panel.values, table.columns[c].values)


def loaded(start, stop):
    return qx.load(STREAMS, BOTH, str(start), str(stop))


def loaded_at(t):
    return loaded(pd.Timestamp(t) - pd.Timedelta("1D"), pd.Timestamp(t))


def test_every_window_of_a_replayed_day_equals_load(tail):
    rows = sorted(rows_after(loaded("2024-01-31", "2024-02-02"), NOW), key=lambda r: r[2])
    checks = set(range(NOW.value, NOW.value + 1441 * MINUTE, 97 * MINUTE))
    assert_same(tail.window(NOW.value), loaded_at(NOW))
    for k, (stream, name, end, values) in enumerate(rows):
        tail.add(stream, name, end, values)
        if end in checks and (k + 1 == len(rows) or rows[k + 1][2] > end):
            assert tail.gate.ready(end, end)
            assert_same(tail.window(end), loaded_at(end))
            checks.remove(end)
    assert checks == {NOW.value}


def test_the_order_in_which_rows_come_does_not_matter(tail):
    rows = list(rows_after(loaded("2024-01-31", "2024-02-02"), NOW))
    np.random.default_rng(0).shuffle(rows)
    t = pd.Timestamp("2024-02-02").value
    for stream, name, end, values in rows[:-1]:
        tail.add(stream, name, end, values)
    last = rows[-1]
    assert tail.gate.open(t) == {last[:2]}, "one row is missing"
    tail.add(*last)
    assert not tail.gate.open(t)
    assert_same(tail.window(t), loaded_at(t))


PRICES = {c: 1.0 for c in ("open", "high", "low", "close", "volume")}


@pytest.fixture
def minutes(fake):  # noqa: F811
    return Tail({"px": bars("1min")}, BOTH, "1D", NOW)


def test_a_hole_after_the_lakes_last_row_keeps_the_gate_shut(minutes):
    t = NOW.value
    assert minutes.since("px", A) == NOW
    for k in (3, 4, 5):
        minutes.add("px", A, t + k * MINUTE, PRICES)
        minutes.add("px", B, t + k * MINUTE, PRICES)
    assert minutes.gate.open(t + 5 * MINUTE) == {("px", A), ("px", B)}
    assert minutes.since("px", A) == NOW
    minutes.add("px", A, np.array([1, 2]) * MINUTE + t, {c: np.array([1.0, 2.0]) for c in PRICES})
    minutes.add("px", B, t + 2 * MINUTE, PRICES)
    assert minutes.gate.open(t + 5 * MINUTE) == {("px", B)}
    minutes.quiet("px", B, t, t + MINUTE)
    assert not minutes.gate.open(t + 5 * MINUTE)
    assert np.isnan(minutes.window(t + 5 * MINUTE).px.close[-5, 1]), "quiet is not a price"


def test_a_lake_that_ends_early_is_a_hole_too(fake):  # noqa: F811
    tail = Tail({"px": bars("1min")}, BOTH, "1D", "2024-02-03 06:00")
    assert tail.since("px", A) == pd.Timestamp("2024-02-03")
    now = pd.Timestamp("2024-02-03 06:00").value
    tail.add("px", A, now + MINUTE, PRICES)
    assert ("px", A) in tail.gate.open(now + MINUTE)


@pytest.mark.parametrize(("stops", "whole"), [("05:30", "05:00"), ("06:00", "06:00")])
def test_a_bar_that_the_lake_has_a_part_of_is_not_known(fake, stops, whole):  # noqa: F811
    """Its minutes end inside an hour: the feed has to bring the whole of that hour."""
    fake.write("binance_perp.flow_1m", fake.flow[fake.flow.timestamp < f"2024-02-01 {stops}"], False, RULES)
    fake.about["binance_perp.flow_1m"] = replace(
        fake.about["binance_perp.flow_1m"],
        parts=tuple(
            p for p in fake.about["binance_perp.flow_1m"].parts if p.first < pd.Timestamp("2024-02-01 07:00").value
        ),
    )
    hour, now = pd.Timestamp(f"2024-02-01 {whole}"), pd.Timestamp("2024-02-01 07:00")
    tail = Tail({"slow": Stream("flow", "1h")}, BOTH, "1D", now)
    assert tail.since("slow", A) == tail.since("slow", B) == hour
    flow = tail.window(now.value).slow.flow
    assert np.isfinite(flow[flow.end == hour.value]).all() and np.isnan(flow[flow.end > hour.value]).all()
    assert tail.gate.open(hour.value + 60 * MINUTE) == {("slow", A), ("slow", B)}
    for name in BOTH:
        tail.add(
            "slow", name, np.arange(hour.value + 60 * MINUTE, now.value + 1, 60 * MINUTE), dict.fromkeys(RULES, 1.0)
        )
    assert not tail.gate.open(now.value) and (tail.window(now.value).slow.flow[-1] == 1.0).all()


def test_wrong_rows_are_refused(minutes):
    with pytest.raises(ValueError, match="no bar ends at 2024-02-01 00:00:30"):
        minutes.add("px", A, NOW.value + MINUTE // 2, PRICES)
    with pytest.raises(ValueError, match="without close, volume"):
        minutes.add("px", A, NOW.value + MINUTE, {c: 1.0 for c in ("open", "high", "low")})


def test_a_stream_without_columns_has_those_that_can_be_pushed(fake):  # noqa: F811
    tail = Tail(
        {"px": bars("1min")},
        BOTH,
        "1D",
        NOW,
        offers=lambda table: frozenset(("open", "high", "low", "close", "trades")),
    )
    tail.add("px", A, NOW.value + MINUTE, dict.fromkeys(("open", "high", "low", "close", "trades"), 1.0))
    px = tail.window(NOW.value + MINUTE).px
    assert px.close[-1, 0] == 1
    with pytest.raises(AttributeError, match="volume"):
        _ = px.volume


def test_old_bars_are_dropped_and_given_windows_stay_as_they_were(minutes):
    first = minutes.window(NOW.value)
    before = first.px.close.values.copy()
    for day in range(1, 4):
        ends = NOW.value + np.arange((day - 1) * 1440 + 1, day * 1440 + 1) * MINUTE
        for name in BOTH:
            minutes.add("px", name, ends, PRICES)
    np.testing.assert_array_equal(first.px.close.values, before)
    assert minutes.window(int(ends[-1])).px.close.shape == (1440, 2)
    rows = minutes._series["px"]
    while len(rows.edges) > rows.rows + 1:  # until the next bar makes it drop the old ones
        minutes.add("px", A, rows.due(int(rows.edges[rows.rows])), PRICES)
    newest = rows.due(int(rows.edges[rows.rows]))
    minutes.add("px", A, newest, PRICES)
    assert minutes.window(newest - 59 * MINUTE).px.close.shape == (1440, 2), "a decision can still wait for late data"
    with pytest.raises(ValueError, match="no longer kept"):
        minutes.window(NOW.value)


def test_a_source_of_ones_own_goes_on_live_under_the_streams_name(fake):  # noqa: F811
    days = pd.date_range("2024-01-28", periods=6)
    whole = {
        "scores": pd.DataFrame({"date": days.repeat(2), "asset": ["A", "B"] * 6, "score": np.arange(12.0)}),
        "mood": pd.DataFrame({"date": days, "level": np.arange(6.0)}),
    }
    streams = {"px": bars("1min"), "score": "mine:scores.score", "mood": "mine:mood"}
    known = {name: table[table.date < "2024-01-31"] for name, table in whole.items()}
    tail = Tail(streams, BOTH, "2D", NOW, sources={"mine": qx.Frames(known, "1D")})
    assert tail.since("score", A) == tail.since("mood", "all") == pd.Timestamp("2024-01-31")
    tail.add("score", A, NOW.value, {"score": 6.0})
    tail.add("score", B, NOW.value, {"score": 7.0})
    assert ("mood", "all") in tail.gate.open(NOW.value)
    tail.add("mood", "all", NOW.value, {"level": 3.0})
    window = tail.window(NOW.value)
    truth = qx.load(streams, BOTH, "2024-01-30", "2024-02-01", sources={"mine": qx.Frames(whole, "1D")})
    np.testing.assert_array_equal(window.score.values, truth.score.values)
    np.testing.assert_array_equal(window.mood.level.values, truth.mood.level.values)


FIT = """
import sys, time
import pandas as pd
from qx import Parquet

folder, began = sys.argv[1], pd.Timestamp(sys.argv[2])
for k in range(1, 4):
    time.sleep(0.3)  # the slow part
    Parquet(folder, "end").add("fits", pd.DataFrame({"time": [began + pd.Timedelta(minutes=k)], "beta": [float(k)]}))
"""


def test_a_slow_fit_in_a_process_of_its_own_delays_no_decision(fake, tmp_path):  # noqa: F811
    source = qx.Parquet(tmp_path, "end")
    source.add("fits", pd.DataFrame({"time": [NOW - pd.Timedelta("1h")], "beta": [0.0]}))
    tail = Tail({"px": bars("1min"), "beta": "my:fits.beta"}, BOTH, "1D", NOW, sources={"my": source})
    fit = subprocess.Popen([sys.executable, "-c", FIT, str(tmp_path), str(NOW)])
    seen, slowest = [], 0.0
    while fit.poll() is None or not seen or seen[-1] != 3.0:
        began = perf_counter()
        beta = tail.window(NOW.value + 9 * MINUTE).beta.values[-1, 0]
        slowest = max(slowest, perf_counter() - began)
        seen.append(beta)
        assert fit.poll() in (None, 0) and len(seen) < 10**5
    assert list(dict.fromkeys(seen)) == [0.0, 1.0, 2.0, 3.0]
    assert slowest < 0.3, "it waited for a fit"
    # known from its own time on, so a simulation sees what was known then
    assert tail.window(NOW.value + MINUTE).beta.values[-1, 0] == 1.0


def test_nothing_is_added_beside_a_table_in_one_file(tmp_path):
    pd.DataFrame({"time": [NOW], "beta": [1.0]}).to_parquet(tmp_path / "fits.parquet")
    with pytest.raises(ValueError, match="is the whole table"):
        qx.Parquet(tmp_path, "end").add("fits", pd.DataFrame({"time": [NOW], "beta": [2.0]}))


def test_a_strategy_that_asks_for_nothing_waits_for_nothing(fake):  # noqa: F811
    tail, later = Tail({}, BOTH, "1D", NOW), (NOW + pd.Timedelta("1h")).value
    window = tail.window(later)
    assert list(window.names) == BOTH and window.prices is None and not window.data
    assert [i.maker for i in window.instruments] == [0.0002, 0.0002], "its orders meet events, and pay"
    assert tail.pushed == {} and tail.gate.ready(later, later)
