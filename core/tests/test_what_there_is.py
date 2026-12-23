"""`qx.tables` lists the tables, and says of one its columns, whose rows it has and what time it spans."""

import pandas as pd
import pytest
import qx
from test_data import DAY, T, fake  # noqa: F401


def test_the_lake_is_listed_with_the_lengths_of_a_table_together(fake):  # noqa: F811
    for name in ("candles_1h", "candles_1d", "flow"):
        fake.about[f"binance_perp.{name}"] = fake.about["binance_perp.candles_1m"]
    found = qx.tables()
    assert "binance_perp.candles_1h" in found and len(found) == 6
    assert repr(found) == "binance_perp.\n  candles_[1m 1h 1d], flow, flow_[1m], funding_payment"


def test_a_table_says_what_it_holds(fake):  # noqa: F811
    of = qx.tables()["binance_perp.flow_1m"]
    assert (of.first, of.last) == (pd.Timestamp("2024-01-30"), pd.Timestamp("2024-02-02 23:59"))
    assert of.rows == 2 * 4 * 1440
    assert (of.columns["flow"].kind, of.columns["flow"].rule) == ("double", "sum")
    assert "by symbol" in repr(of) and "start of the 1min" in repr(of) and "2024-01-30 00:00:00 to" in repr(of)


def test_a_row_is_known_when_it_was_received(fake):  # noqa: F811
    fake.record("binance_perp.trades", "AUSDT", ts_event=[T], ts_recv=[T + DAY], price=[1.0])
    assert "known at its 'ts_recv'" in repr(qx.tables()["binance_perp.trades"])


def test_a_table_of_ones_own_goes_by_the_name_a_stream_takes(fake):  # noqa: F811
    days = pd.date_range("2024-01-01", periods=3)
    frames = {
        "scores": pd.DataFrame({"date": days, "coin_name": "A", "score": 1.0}),
        "none": pd.DataFrame({"date": days[:0]}),
    }
    found = qx.tables({"mine": qx.Frames(frames, stamps="1D")})
    assert list(found) == ["mine:none", "mine:scores"]
    assert "by={'coin_name': 'asset'}" in found["mine:scores"].whose
    assert found["mine:none"].first is None and "no rows" in repr(found["mine:none"])


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("binance_perp.flow", "'binance_perp.flow' is not one table; there is: binance_perp.flow_1m"),
        ("binance_perp.flows_1m", "binance_perp has no table 'flows_1m'; near: flow"),
    ],
)
def test_a_wrong_name_says_the_right_ones(fake, name, message):  # noqa: F811
    with pytest.raises(LookupError, match=message):
        qx.tables()[name]
