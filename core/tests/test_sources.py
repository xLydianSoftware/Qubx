"""Data of one's own by name: whose a row is, from when on it is known, its types, and rows one by one."""

import dataclasses
from dataclasses import dataclass, replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import qx
import qx.data.rows
import qx.events
from given import given
from qx import Frames, Parquet, Strategy, Stream
from qx.data import About, Catalog, Part
from qx.schedule import Every
from test_data import BOTH, HOUR, T, fake, rows  # noqa: F401

START, STOP = "2024-01-30", "2024-02-03"


@pytest.fixture(autouse=True)
def priced(fake):  # noqa: F811
    bars = rows(["AUSDT", "1000BUSDT"], START, STOP, "1min", names=()).assign(volume=1e6)
    fake.write("binance_perp.candles_1m", bars.assign(**dict.fromkeys(("open", "high", "low", "close"), 100.0)), False)


def load(streams, universe=BOTH, start=START, stop=STOP, **more):
    return qx.load(streams, universe, start, stop, **more)


def scores(**columns) -> pd.DataFrame:
    """Two days for the assets A and B."""
    days = pd.to_datetime(["2024-01-30", "2024-01-30", "2024-01-31", "2024-01-31"])
    return pd.DataFrame({"date": days, "asset": ["A", "B"] * 2, "score": [1.0, 2.0, 3.0, 4.0]} | columns)


@pytest.fixture(params=["parquet", "frames"])
def mine(request, fake, tmp_path):  # noqa: F811
    """Makes a source of the tables given."""

    def make(stamps, **tables):
        if request.param == "frames":
            return {"mine": Frames(tables, stamps)}
        for name, frame in tables.items():
            frame.to_parquet(tmp_path / f"{name}.parquet")
        return {"mine": Parquet(tmp_path, stamps)}

    return make


def test_a_column_is_a_panel_and_a_table_has_them_all(mine):
    sources = mine("1D", scores=scores())
    m = load({"one": "mine:scores.score", "all": "mine:scores"}, sources=sources)
    np.testing.assert_array_equal(m.one.values, m.all.score.values)
    np.testing.assert_array_equal(m.one.values[:2], [[1, 2], [3, 4]])


def test_what_a_stamp_means_has_to_be_said(mine):
    first = lambda stamps: str(
        pd.Timestamp(load({"x": "mine:scores.score"}, sources=mine(stamps, scores=scores())).x.end[0])
    )
    assert first("1D") == "2024-01-31 00:00:00"
    assert first({"scores": "end"}) == "2024-01-31 00:00:00"  # the row of the start itself is before the range
    with pytest.raises(LookupError, match="say what the times of 'scores' mean"):
        first({"other": "end"})


def test_a_date_without_a_time_is_a_day_that_has_to_be_over(mine):
    dated = scores().assign(date=lambda f: f.date.dt.date)
    with pytest.raises(ValueError, match="a day is known when it is over: stamps='1D'"):
        load({"x": "mine:scores.score"}, sources=mine("end", scores=dated))
    m = load({"x": "mine:scores.score"}, sources=mine("1D", scores=dated))
    assert str(pd.Timestamp(m.x.end[0])) == "2024-01-31 00:00:00"


def test_an_asset_reaches_every_contract_on_it(mine):
    frame = scores()
    whole = {
        "mine:by_asset.score": frame,
        "mine:by_name.score": frame.assign(asset=frame.asset.map(dict(zip("AB", BOTH, strict=True)))).rename(
            columns={"asset": "instrument"}
        ),
    }
    whole["mine:by_symbol.score"] = frame.assign(asset=frame.asset.map({"A": "AUSDT", "B": "1000BUSDT"})).rename(
        columns={"asset": "symbol"}
    )
    sources = mine("1D", **{name.split(":")[1].split(".")[0]: table for name, table in whole.items()})
    m = load({name.split("_")[1].split(".")[0]: name for name in whole}, sources=sources)
    for name in m.data:
        np.testing.assert_array_equal(getattr(m, name).values[:2], [[1, 2], [3, 4]])


def test_assets_under_the_name_of_symbols_are_found_out(mine):
    sources = mine("1D", scores=scores().rename(columns={"asset": "symbol"}))
    with pytest.raises(
        LookupError, match=r"no rows for 2 of 2 instruments.*\(A, B\); perhaps by=\{'symbol': 'asset'\}"
    ):
        load({"x": "mine:scores.score"}, sources=sources)
    m = load({"x": Stream("mine:scores.score", by={"symbol": "asset"})}, sources=sources)
    np.testing.assert_array_equal(m.x.values[0], [1, 2])


def test_names_that_match_nothing_are_told(mine, caplog):
    sources = mine("1D", scores=scores().rename(columns={"asset": "base"}))
    m = load({"x": "mine:scores.score", "again": "mine:scores.score"}, sources=sources)
    assert np.isnan(m.x.values[:, 1]).all()
    assert caplog.messages == [
        "mine:scores, by base as the base: no rows for 1 of 2 instruments (BINANCE.UM:1000BUSDT), and 1 of its 2 names "
        "are not in the universe (B); perhaps by={'base': 'asset'}"
    ]
    caplog.clear()
    load({"x": Stream("mine:scores.score", by={"base": "asset"})}, sources=sources)
    assert not caplog.messages
    late = load({"x": "mine:scores.score"}, start="2024-02-05", stop="2024-02-06", sources=sources)
    assert np.isnan(late.x.values).all() and "no rows for 2 of 2 instruments" in caplog.text


def test_of_two_columns_that_say_whose_a_row_is_one_is_chosen(mine):
    sources = mine("1D", scores=scores(symbol=["AUSDT", "1000BUSDT"] * 2))
    with pytest.raises(LookupError, match="in symbol and in asset whose its rows are: choose with by="):
        load({"x": "mine:scores.score"}, sources=sources)
    m = load({"x": Stream("mine:scores.score", by={"symbol": "symbol"})}, sources=sources)
    np.testing.assert_array_equal(m.x.values[0], [1, 2])


def test_a_table_that_does_not_say_whose_its_rows_are_is_an_error(mine):
    with pytest.raises(LookupError, match=r"does not say whose its rows are.*by=\{'coin_name': 'asset'\}"):
        load({"x": "mine:scores.score"}, sources=mine("1D", scores=scores().rename(columns={"asset": "coin_name"})))


def test_one_value_for_all(mine):
    alone = scores().iloc[::2].drop(columns="asset")
    m = load({"a": Stream("mine:mood.score", by={}), "b": Stream("mine:scores.score", where={"asset": "A"})},
             sources=mine("1D", mood=alone.assign(note="x"), scores=scores()))  # fmt: skip
    assert m.a.instruments == ("all",)
    np.testing.assert_array_equal(m.a.values[:2, 0], [1, 3])
    np.testing.assert_array_equal(m.b.values, m.a.values)


def test_a_source_that_cannot_say_when_a_row_is_known_needs_a_delay(fake):  # noqa: F811
    class Unsaid(Frames):
        def describe(self, table, version):
            return dataclasses.replace(super().describe(table, version), stamps="unsaid")

    sources = {"mine": Unsaid({"scores": scores()}, "end")}
    with pytest.raises(LookupError, match="dated by 'date', and when such a row is known is not said"):
        load({"x": "mine:scores.score"}, sources=sources)
    m = load({"x": Stream("mine:scores.score", delay="6h")}, sources=sources)
    assert str(pd.Timestamp(m.x.end[0])) == "2024-01-31 06:00:00"


def test_booleans_decimals_and_times_are_numbers_and_text_is_an_error(mine):
    frame = scores(up=[True, False] * 2, exact=[Decimal("1.50"), None] * 2, note=list("abcd"),
                   seen=pd.to_datetime(["2024-01-30 01:00"] * 4))  # fmt: skip
    m = load({"x": "mine:scores"}, sources=mine("1D", scores=frame))
    assert list(m.x.columns) == ["score", "up", "exact", "seen"]
    np.testing.assert_array_equal(m.x.up.values[0], [1, 0])
    np.testing.assert_array_equal(m.x.exact.values[0], [1.5, np.nan])
    assert m.x.seen.values[0, 0] == pd.Timestamp("2024-01-30 01:00").value
    with pytest.raises(AttributeError, match=r"mine:scores: column 'note' is \w*string, not a number; choose rows"):
        _ = m.x.note
    with pytest.raises(LookupError, match="'note' is"):
        load({"x": "mine:scores.note"}, sources=mine("1D", scores=frame))


def test_a_table_without_numbers_is_an_error(mine):
    words = scores().drop(columns="score").assign(note="x")
    with pytest.raises(LookupError, match="mine:words has no column with numbers; it has: date, asset, note"):
        load({"x": "mine:words"}, sources=mine("1D", words=words))


def test_wrong_names_list_the_near_ones(mine):
    sources = mine("1D", scores=scores())
    for name, message in {
        "min:scores.score": "no source 'min'; near: mine",
        "mine:score.score": "'mine' has no table 'score.score'; near: scores",
        "mine:scores.scor": "mine:scores has no column 'scor'; near: score",
    }.items():
        with pytest.raises(LookupError, match=message):
            load({"x": name}, sources=sources)


def test_changed_data_never_looks_the_same(mine):
    before = load({"x": "mine:scores.score"}, sources=mine("1D", scores=scores()))
    changed = mine("1D", scores=scores(score=[9.0, 2.0, 3.0, 4.0]))
    after = load({"x": "mine:scores.score"}, sources=changed)
    assert before.x.values[0, 0] == 1 and after.x.values[0, 0] == 9
    assert before.snapshots != after.snapshots
    with pytest.raises(LookupError, match="scores has changed since version"):
        load({"x": "mine:scores.score"}, catalog=Catalog(snapshots=before.snapshots, sources=changed))


def test_without_a_universe_columns_are_the_tables_own(mine):
    m = load({"x": "mine:scores.score"}, None, sources=mine("1D", scores=scores()))
    assert m.x.instruments == ("A", "B") and m.prices is None


def test_without_prices_there_is_research_and_no_run(mine):
    m = load({"x": "mine:scores.score"}, sources=mine("1D", scores=scores()))
    assert m.prices is None and m.names == tuple(BOTH)
    with pytest.raises(ValueError, match="nothing to fill orders on"):
        qx.simulate(Buyer(), m, START, STOP)


def test_an_error_in_a_part_ends_the_load(mine):
    class Broken(Frames):
        def read(self, table, part, columns, wanted):
            raise OSError("the disk is gone")

    with pytest.raises(OSError, match="the disk is gone"):
        load({"x": "mine:scores.score"}, sources={"mine": Broken({"scores": scores()}, "1D")})


class Clockwork:
    """A source of one's own: a number for every hour, for each asset."""

    def tables(self):
        return ["pulse"]

    def describe(self, table, version):
        times = pd.date_range(START, STOP, freq="1h", inclusive="left")
        part = Part("all of it", len(times), times[0].value, times[-1].value)
        columns = {"timestamp": "timestamp[ns]", "asset": "string", "beat": "double"}
        return About(columns, (part,), "1", stamps="1h", rules={"beat": "sum"})

    def read(self, table, part, columns, wanted):
        times = pd.date_range(START, STOP, freq="1h", inclusive="left")
        frame = pd.DataFrame({"timestamp": times, "asset": "A", "beat": np.arange(len(times)) % 24.0})
        return pa.Table.from_pandas(frame, preserve_index=False).select(columns)


@dataclass(frozen=True)
class Buyer(Strategy):
    def data(self):
        return {"px": qx.bars("1h"), "beat": Stream("clock:pulse.beat")}

    def schedule(self):
        return Every("1h")

    def signals(self, d):
        return given(beat=d.beat)

    def decide(self, x, book, orders):
        if x.beat[0] == 12:
            orders.market(0, 1.0)


def test_a_third_source_drives_a_strategy(fake):  # noqa: F811
    result = qx.Run(Buyer(), BOTH[:1], sources={"clock": Clockwork()}, fills="1min", impact=None).simulate(START, STOP)
    # the hour that began at 12:00 is known at 13:00
    assert set(pd.DatetimeIndex(result.fills.time).hour) == {13} and len(result.fills) == 4


def book(**columns) -> pd.DataFrame:
    """Rows of a venue's own time, the second of which was received after the third."""
    seconds = [10, 20, 30, 3600, 3600]
    frame = {"time": pd.to_datetime(T + np.array(seconds) * 10**9), "asset": list("ABAAB"), "depth": np.arange(5.0)}
    return pd.DataFrame(frame | columns)


@dataclass(frozen=True)
class Listener(Strategy):
    def data(self):
        return {"px": qx.bars("1min"), "book": Stream("mine:book")}

    def schedule(self):
        return Every("1h")

    def signals(self, d):
        return given(book=d.data["book"].rows())

    def wakes(self, d):
        return {"book": None}


def heard(run, start=START, stop="2024-01-30 02:00") -> list:
    """What reaches the strategy, in turn: the hour of a decision, or a row's instrument and depth."""
    out = []

    class Hears(type(run.strategy)):
        def decide(self, x, book, orders):
            out.append(int(book.now() - T) // HOUR)

        def on_data(self, event, x, book, orders):
            assert event.kind == x.book.kind and book.now() == x.book.time[event.row]
            assert event.instrument == x.book.instrument[event.row]
            out.append((event.instrument, x.book.depth[event.row]))

    replace(run, strategy=Hears(), settings={"compile": False}).simulate(start, stop)
    return out


def test_rows_reach_on_data_one_by_one_before_the_decision_of_that_time(mine):
    run = qx.Run(Listener(), BOTH, sources=mine("end", book=book()), impact=None)
    assert heard(run) == [(0, 0), (1, 1), (0, 2), (0, 3), (1, 4), 1, 2]


def test_a_row_waits_for_its_delay_and_the_strategy_hears_whom_it_asked_for(mine):
    class Late(Listener):
        def data(self):
            return super().data() | {"book": Stream("mine:book", delay="25s")}

        def wakes(self, d):
            return {"book": [1]}

    assert heard(qx.Run(Late(), BOTH, sources=mine("end", book=book()), impact=None)) == [
        (1, 1),
        1,
        (1, 4),
        2,
    ]


def test_a_long_delay_loses_no_rows_of_before_the_start(mine):
    class Slow(Listener):
        def data(self):
            return super().data() | {"book": Stream("mine:book", delay="3D")}

    run = qx.Run(Slow(), BOTH, sources=mine("end", book=book()), impact=None)
    rows = [x for x in heard(run, "2024-02-02", "2024-02-02 02:00") if isinstance(x, tuple)]
    assert rows == [(0, 0), (1, 1), (0, 2), (0, 3), (1, 4)]


@pytest.mark.parametrize("at_once", [1, 10_000_000])
def test_a_row_is_known_when_it_was_received(fake, monkeypatch, at_once):  # noqa: F811
    monkeypatch.setattr(qx.data.rows, "CELLS", at_once)
    seconds = np.array([10, 20, 30, 3600]) * 10**9
    fake.record("binance_perp.depths", "AUSDT", ts_event=T + seconds, depth=[0.0, 1, 2, 3],
                ts_recv=T + np.array([11, 45, 31, 3601]) * 10**9)  # fmt: skip

    class Received(Listener):
        def data(self):
            return super().data() | {"book": Stream("depths")}

    assert heard(qx.Run(Received(), BOTH, impact=None)) == [(0, 0), (0, 2), (0, 1), 1, (0, 3), 2]


def test_rows_on_a_run_of_events_come_in_time_order_with_them(mine, fake):  # noqa: F811
    second = 10**9
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T + 5 * second, T + 25 * second], price=[10.0, 11],
                ts_recv=[T + 5 * second, T + 25 * second], side=[0, 1], size=[1.0, 2])  # fmt: skip
    seen = []

    class Both(Listener):
        def data(self):
            return {"book": Stream("mine:book", columns=("depth",))}

        def wakes(self, d):
            return {qx.events.TRADE: None, "book": None}

        def decide(self, x, book, orders):
            pass

        def on_data(self, event, x, book, orders):
            seen.append(event.price if event.row < 0 else event.row)

    plain = {"compile": False}
    qx.Run(Both(), BOTH, sources=mine("end", book=book()), fills=("trades",), settings=plain).simulate(
        START, "2024-01-30 00:01"
    )
    assert seen == [10.0, 0, 1, 11.0, 2]


def test_rows_are_not_read_before_someone_asks(fake):  # noqa: F811
    second = 10**9
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T + second], ts_recv=[T + second], price=[1.0])
    fake.reads = 0
    m = load({"x": "trades"}, fills=None)
    assert fake.reads == 0 and len(m.data["x"].rows().time) == 1


def test_rows_are_read_by_name_in_compiled_code(mine):
    @dataclass(frozen=True)
    class Eager(Listener):
        def schedule(self):
            return None

        def wakes(self, d):
            return {"book": None}

        def on_data(self, event, x, book, orders):
            if x.book.depth[event.row] == 2 and x.book.up[event.row]:
                orders.market(event.instrument, 1.0)

    frame = book(up=[False, True, True, True, True])
    result = qx.Run(Eager(), BOTH, sources=mine("end", book=frame), impact=None).simulate(START, STOP)
    assert result.fills.instrument.tolist() == BOTH[:1]


def test_one_row_for_all(mine):
    alone = book().drop(columns="asset")
    assert [depth for _, depth in filter(lambda x: isinstance(x, tuple), heard(
        qx.Run(Listener(), BOTH, sources=mine("end", book=alone), impact=None)))] == [0, 1, 2, 3, 4]  # fmt: skip


def test_check_says_when_a_row_is_used_and_what_is_missing(mine):
    @dataclass(frozen=True)
    class Scored(Buyer):
        def data(self):
            return {"px": qx.bars("1h"), "beat": Stream("mine:scores.score")}

        def decide(self, x, book, orders):
            orders.target(0, 100.0 - book.qty[0])

    frame = scores(score=[1.0, np.nan, 3.0, 4.0])
    run = qx.Run(Scored(), BOTH, sources=mine("1D", scores=frame), fills="1min", impact=None)
    about = run.check("2024-01-30", "2024-02-01")
    assert about["beat"] == (
        "mine:scores by asset, which holds the asset; the row stamped 2024-01-31 00:00:00 is used from "
        "2024-02-01 00:00:00 on; with a value: score 75.0%"
    )


def test_a_run_on_a_folder_can_be_made_again_from_its_file(fake, tmp_path):  # noqa: F811
    scores().to_parquet(tmp_path / "scores.parquet")
    run = qx.Run(Buyer(), BOTH, sources={"mine": Parquet(tmp_path, "1D")})
    run.save(tmp_path / "run.yaml")
    assert qx.Run.load(tmp_path / "run.yaml") == run
    with pytest.raises(ValueError, match="sources.mine, a Frames"):
        qx.Run(Buyer(), BOTH, sources={"mine": Frames({"scores": scores()}, "1D")}).save(tmp_path / "lost.yaml")
