"""The words of expressions against pandas, and what a chain asks to be loaded."""

import numpy as np
import pandas as pd
import pytest
from qx import Panel, simulate
from qx.chains import FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, funding, iff, market
from qx.chains.reading import Reading
from qx.chains.times import Spec, on_edges
from qx.chains.values import over_time
from qx.schedule import moment
from qx.sweep import sweep
from test_chains import HOUR, NAMES, START, hours

U = exchanges.perps("X", bars="1h")
PAYS = costs(U.fees(maker=0.0, taker=0.0) + funding())


def holes():
    """The market of `hours`, with closes that are unknown or alike."""
    m = hours(rows=48)
    close = m.data["ohlc_1h"].close.values
    close[:] = np.round(close)
    close[5:9, 1] = close[20, :2] = np.nan
    return m, pd.DataFrame(close.copy())


def same(x, expected):
    m, _ = holes()
    got = Reading(m)(x)
    assert isinstance(got, Panel)
    want = np.asarray(expected, float)
    # one value for all is a panel of one column
    np.testing.assert_allclose(np.broadcast_to(got.floats(), want.shape), want, rtol=1e-9, atol=1e-9)


_, C = holes()
c = U.close
ACROSS = {
    "sum": C.sum(axis=1), "mean": C.mean(axis=1), "max": C.max(axis=1), "min": C.min(axis=1),
    "std": C.std(axis=1), "median": C.median(axis=1), "count": C.count(axis=1),
}  # fmt: skip


@pytest.mark.parametrize("name", ACROSS)
def test_across_the_instruments(name):
    same(getattr(c, name)(across="symbols"), np.repeat(ACROSS[name].to_numpy()[:, None], 4, axis=1))


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "std", "median", "count"])
def test_along_time(name):
    window = C.rolling(6, min_periods=1)
    same(getattr(c, name)("6h"), getattr(window, name)())
    if name != "count":
        same(getattr(c, name)("6h", min_count=6), getattr(C.rolling(6, min_periods=6), name)())


@pytest.mark.parametrize("method", ["average", "min", "max", "first", "dense"])
@pytest.mark.parametrize("desc", [False, True])
@pytest.mark.parametrize("pct", [False, True])
def test_rank_is_that_of_pandas(method, desc, pct):
    expected = C.rank(axis=1, method=method, ascending=not desc, pct=pct)
    same(c.rank(across="symbols", method=method, desc=desc, pct=pct), expected)


def test_other_words():
    same(c.lag("3h"), C.shift(3))
    same(c.ret("3h"), C / C.shift(3) - 1)
    same(c.diff("3h"), C - C.shift(3))
    same(c.zscore("6h"), (C - C.rolling(6, min_periods=1).mean()) / C.rolling(6, min_periods=1).std())
    same(c.quantile(0.3, "6h"), C.rolling(6, min_periods=1).quantile(0.3))
    same(c.corr(U.open, "10h"), C.rolling(10).corr(pd.DataFrame(holes()[0].data["ohlc_1h"].open.values)))
    same(c.clip(98, U.open), np.minimum(np.maximum(C, 98), holes()[0].data["ohlc_1h"].open.values))
    same(c.fillna(0), C.fillna(0))
    same(c.ffill(), C.ffill())
    same(1 / c - c**2 + abs(-c), 1 / C - C**2 + C)
    same((c > 100) & ~(c > 101) | c.isna(), (C > 100) & ~(C > 101) | C.isna())
    same(iff(c > 100, 1, iff(c < 99, -1)), np.where(C > 100, 1, np.where(C < 99, -1, np.nan)))
    same(U.time, np.repeat(START + HOUR * np.arange(48.0)[:, None], 4, axis=1))
    same(U.base == "A", np.arange(4)[None] == np.zeros((48, 1)))
    same(U.base.isin(["A", "C"]), np.isin(np.arange(4), [0, 2])[None] | np.zeros((48, 1), bool))


def test_across_counts_the_members_of_the_set_a_value_is_read_off():
    some = U[["AUSDT", "CUSDT"]]
    same(some.close.count(across="symbols"), np.repeat(C[[0, 2]].count(axis=1).to_numpy()[:, None], 4, axis=1))
    up = U[U.close > 100]
    same(up.close.mean(across="symbols"), np.repeat(C[C > 100].mean(axis=1).to_numpy()[:, None], 4, axis=1))
    # as the condition of another value a set does not say whom to count
    n = iff(some, U.close).count(across="symbols")
    same(n, np.repeat(C[[0, 2]].count(axis=1).to_numpy()[:, None], 4, axis=1))


def test_one_instrument_goes_with_all_others():
    same(U.close / U["BUSDT"].close, C.div(C[1], axis=0))


def test_longer_bars_show_the_last_that_has_ended():
    m = hours(rows=48)
    px = m.data["ohlc_1h"]
    m.data["ohlc_4h"] = px.like({"close": Panel(px.close.values[3::4], px.end[3::4], NAMES)}, None)
    seen = over_time(Reading(m)(U.ohlc("4h").close - 0 * U.close), "a close").values
    np.testing.assert_allclose(seen[3:7], px.close.values[[3, 3, 3, 3]])
    assert np.isnan(seen[:3]).all()


def test_held_values_change_at_their_times():
    at_six = C.where(pd.Series(np.arange(1, 49) % 24 == 6), axis=0).ffill()
    for text in ("@06:00", "@06:00:01", "@05:59:59", "6 24 * * *", "0 6 * * *", "1d at 06:00:00"):
        if text == "6 24 * * *":
            with pytest.raises(ValueError, match="no schedule"):
                U.close.at(text)
        else:
            same(U.close.at(text), at_six)


@pytest.mark.parametrize(
    ("text", "tz", "first"),
    [
        ("8h +1s", None, ["01 00:00:01", "01 08:00:01", "01 16:00:01"]),
        ("1h -1s", None, ["01 00:59:59", "01 01:59:59"]),
        ("1h +44min +59s", None, ["01 00:44:59", "01 01:44:59"]),
        ("@23:59:59", None, ["01 23:59:59", "02 23:59:59"]),
        ("SUN @ 00:00", None, ["07 00:00:00", "14 00:00:00"]),
        ("0 0 * * 3 1", None, ["03 00:00:01", "10 00:00:01"]),
        ("*/20 9 * * 1-5", None, ["01 09:00:00", "01 09:20:00", "01 09:40:00", "02 09:00:00"]),
        ("0 0 1,15 * *", None, ["01 00:00:00", "15 00:00:00"]),
        ("@09:30", "America/New_York", ["01 14:30:00"]),
        ("@00:00", "America/New_York+7h", ["01 22:00:00"]),
    ],
)
def test_schedules_as_they_are_written(text, tz, first):
    times = Spec(text, tz).times(moment("2023-12-31 23:59:59"), moment("2024-01-20"))
    assert [pd.Timestamp(t).strftime("%d %H:%M:%S") for t in times[: len(first)]] == first


def test_a_schedule_keeps_the_local_time_when_clocks_change():
    times = Spec("@09:30", "America/New_York").times(moment("2024-03-08"), moment("2024-03-12"))
    assert [pd.Timestamp(t).strftime("%H:%M") for t in times] == ["14:30", "14:30", "13:30", "13:30"]


def test_times_beside_an_edge_are_the_edge():
    moved = on_edges(START + HOUR + np.array([-2, -1, 0, 5, 13]) * 10**9, HOUR) - START - HOUR
    assert (moved / 10**9).tolist() == [-2, 0, 0, 0, 13]


def test_history_follows_from_the_words():
    side = iff(U.close.mean("10h").lag("5h") > U.close, 1.0)
    chain = U >> at("8h") >> entry_by(market(side * FixedLeverage(0.1))) >> PAYS
    assert {name: s.history for name, s in chain.data().items()} == {"ohlc_1h": f"{17 * 3600}s"}
    side = iff(U.funding_rate > 0, 1.0) * iff(U.ohlc("4h").close > 0, 1.0)
    chain = U >> at("8h") >> entry_by(market(side * FixedLeverage(0.1))) >> PAYS
    assert set(chain.data()) == {"ohlc_1h", "ohlc_4h", "funding_payment_1h_last"}
    longer = exchanges.perps("X", bars="1h", history="30D")
    chain = longer >> at("8h") >> entry_by(market(1.0 * FixedLeverage(0.1)))
    assert chain.data()["ohlc_1h"].history == f"{30 * 86400}s"


def test_a_sweep_names_any_argument():
    chain = U >> at("8h") >> entry_by(market(1.0 * FixedLeverage(0.1))) >> exit_by(after("59min")) >> PAYS
    found = sweep(chain, hours(), "2024-01-01", "2024-01-04", {"leverage": [0.1, 0.2], "at": [at("8h"), at("4h")]})
    assert found.fills.tolist() == [64, 136, 64, 136]
    one = simulate(chain.replace(leverage=0.2), hours(), "2024-01-01", "2024-01-04").metrics
    assert found.price.iloc[2] == pytest.approx(one.price)
