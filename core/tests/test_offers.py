"""A live run takes any stream that its live data offer, and is refused at the start for what they lack."""

import numpy as np
import pandas as pd
import pytest
from qx import Stream, bars
from qx.data import Frames, Tail
from test_data import BOTH, HOUR, fake, rows  # noqa: F401

NOW = pd.Timestamp("2024-02-01")
HAS = {"ohlc": frozenset(("open", "high", "low", "close", "volume")), "funding": frozenset(("rate", "hours"))}


@pytest.fixture
def hourly(fake):  # noqa: F811
    """Funding by the hour, with a column that nobody sends."""
    frame = rows(["AUSDT", "1000BUSDT"], "2024-01-30", "2024-02-01", "1h", names=("rate", "hours", "extra"))
    fake.write("binance_perp.funding_1h", frame, monthly=True)
    caps = rows(["A"], "2024-01-30", "2024-02-01", "1D", names=("cap",)).rename(columns={"symbol": "base"})
    fake.write("global_crypto.caps_1d", caps, monthly=True)


def tail(streams, **more) -> Tail:
    return Tail(streams, BOTH, "1D", NOW, offers=HAS.get, **more)


@pytest.mark.parametrize(
    "name", ["funding_1h", "funding", "binance_perp.funding_1h", "funding_1h.rate", "binance_perp.funding.rate"]
)
def test_a_table_is_asked_for_by_its_bare_name_and_waited_for(hourly, name):
    of = tail({"px": bars("1min"), "f": Stream(name, "1h", history="1D")})
    assert ("f", BOTH[0]) in of.gate.open(NOW.value + HOUR)
    for i in BOTH:
        of.add("f", i, NOW.value + HOUR, {"rate": 0.5, "hours": 8.0})
    assert {stream for stream, _ in of.gate.open(NOW.value + HOUR)} == {"px"}
    f = of.window(NOW.value + HOUR).f
    np.testing.assert_array_equal((f if name.endswith("rate") else f.rate)[-1], [0.5, 0.5])


def test_bars_go_by_one_name_whatever_the_strategy_calls_them(hourly):
    asked = []
    Tail(
        {"a": bars("1min"), "b": Stream("candles_1m"), "c": Stream("binance_perp.ohlc.close", "1h", how="last")},
        BOTH, "1D", NOW, offers=lambda table: asked.append(table) or HAS["ohlc"],
    )  # fmt: skip
    assert set(asked) == {"ohlc"}


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        (Stream("flow", "1h"), "f: 'flow' is not among the live data"),
        (Stream("funding_1h", "1h", ("rate", "extra")), "f: 'funding_1h' has live no extra; it has: hours, rate"),
        (Stream("funding_1h.extra", "1h"), "f: 'funding_1h.extra' has live no extra"),
        (Stream("caps", "1D"), "f: 'caps' is not a table of BINANCE.UM"),
        (Stream("mine:scores", "1D"), "f: 'mine:scores' is a table of your own with bars"),
    ],
)
def test_what_nobody_offers_is_refused_before_anything_is_read(hourly, monkeypatch, asked, why):
    monkeypatch.setattr("qx.data.tail.load", None)
    days = pd.DataFrame({"date": [NOW - pd.Timedelta("1D")], "asset": ["A"], "score": [1.0]})
    with pytest.raises(LookupError, match=why):
        tail({"px": bars("1min"), "f": asked}, sources={"mine": Frames({"scores": days}, "1D")})


def test_all_that_is_missing_is_told_at_once(hourly):
    with pytest.raises(LookupError, match="(?s)a: 'flow'.*b: 'caps'"):
        tail({"a": Stream("flow", "1h"), "b": Stream("caps", "1D")})
