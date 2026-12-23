import numpy as np
import pandas as pd
import pytest
from qx import Panel, Table, ta
from qx.ops import ts

ROWS, NAMES = 500, ("X:A", "X:B", "X:C")
END = pd.date_range("2024-01-01", periods=ROWS, freq="1h").as_unit("ns").asi8


@pytest.fixture
def px() -> Table:
    """Random walks; the second starts late, the third misses rows."""
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (ROWS, 3)), axis=0))
    close[:100, 1] = np.nan
    close[rng.random(ROWS) < 0.2, 2] = np.nan
    high, low = (close * (1 + side * rng.uniform(0, 0.01, close.shape)) for side in (1, -1))
    return Table("ohlc", {k: Panel(v, END, NAMES) for k, v in {"high": high, "low": low, "close": close}.items()})


def check(panel: Panel, by_pandas, *inputs: Panel):
    """`by_pandas` gives the same values from each instrument's own rows."""
    for i, name in enumerate(NAMES):
        columns = pd.concat([x.frame()[name] for x in inputs], axis=1).dropna()
        expected = by_pandas(*(columns.iloc[:, j] for j in range(len(inputs)))).reindex(pd.DatetimeIndex(END))
        np.testing.assert_allclose(panel[:, i], expected, rtol=1e-9, err_msg=name)


ROLLING = {
    ta.total: lambda x: x.rolling(20).sum(),
    ta.sma: lambda x: x.rolling(20).mean(),
    ta.std: lambda x: x.rolling(20).std(ddof=0),
    ta.highest: lambda x: x.rolling(20).max(),
    ta.lowest: lambda x: x.rolling(20).min(),
    ta.ewm_std: lambda x: x.ewm(span=20, min_periods=20).std(),
    ta.ema: lambda x: seeded(x, 20).ewm(span=20, adjust=False).mean(),
    ta.rma: lambda x: seeded(x, 20).ewm(alpha=1 / 20, adjust=False).mean(),
}


def seeded(x: pd.Series, period: int) -> pd.Series:
    out = x.iloc[period - 1 :].copy()
    out.iloc[0] = x.iloc[:period].mean()
    return out


@pytest.mark.parametrize("indicator", ROLLING, ids=lambda f: f.__name__)
def test_rolling(px, indicator):
    check(indicator(px.close, 20), ROLLING[indicator], px.close)


def test_atr(px):
    def by_pandas(high, low, close):
        ranges = [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()]
        return pd.concat(ranges, axis=1).max(axis=1, skipna=False).rolling(14).mean()

    check(ta.atr(px, 14), by_pandas, px.high, px.low, px.close)


def test_bollinger(px):
    middle, lower, upper = ta.bollinger(px.close, 20, 2.0)
    check(middle, lambda x: x.rolling(20).mean(), px.close)
    check(lower, lambda x: x.rolling(20).mean() - 2 * x.rolling(20).std(), px.close)
    check(upper, lambda x: x.rolling(20).mean() + 2 * x.rolling(20).std(), px.close)


def test_rsi_by_hand():
    x = Panel(np.array([[10.0], [11.0], [10.0], [13.0], [13.0], [13.0]]), END[:6], ("X:A",))
    # moves +1 -1 +3 0 0: ups over two rows 1, 3, 3, 0; downs 1, 1, 0, 0
    np.testing.assert_allclose(ta.rsi(x, 2, ta.sma)[:, 0], [np.nan, np.nan, 50, 75, 100, 50])


def test_pewma_by_hand():
    x = Panel(np.array([[1.0], [3.0], [2.0]]), END[:3], ("X:A",))
    mean, lower, upper = ta.pewma(x, alpha=0.5, beta=0.0, warmup=3, outlier=0.05)
    # the plain mean of 1 and 3, then half the old mean and half the new value
    np.testing.assert_allclose(mean[:, 0], [1, 2, 2])
    deviation = np.sqrt([0, 1, 0.5 * 5 + 0.5 * 4 - 4])
    np.testing.assert_allclose(upper[:, 0] - lower[:, 0], 2 * 1.959964 * deviation, rtol=1e-6)


# every indicator, as a function of a table of bars: what follows holds for each
INDICATORS = {f.__name__: lambda px, f=f: f(px.close, 5) for f in ROLLING} | {
    "previous": lambda px: ta.previous(px.close),
    "true_range": ta.true_range,
    "atr": lambda px: ta.atr(px, 5),
    "atr of rma": lambda px: ta.atr(px, 5, ta.rma),
    "rsi": lambda px: ta.rsi(px.close, 5),
    "bollinger": lambda px: ta.bollinger(px.close, 5)[2],
    "pewma": lambda px: ta.pewma(px.close, 0.9, 0.5, warmup=4)[1],
    "an average of an average": lambda px: ta.ema(ta.sma(px.close, 3), 4),
    "deviation of returns": lambda px: ta.ewm_std(px.close / ta.previous(px.close) - 1, 5),
}
every_indicator = pytest.mark.parametrize("indicator", INDICATORS.values(), ids=INDICATORS)


def first(px: Table, rows: int) -> Table:
    return Table("ohlc", {c: Panel(x[:rows], x.end[:rows], NAMES) for c, x in px.columns.items()})


def days(px: Table) -> Table:
    """Whole bars of a day, made by pandas; the last may still be short."""
    rules = {"high": "max", "low": "min", "close": "last"}
    day = pd.DatetimeIndex(px.end - 1).floor("1D") + pd.Timedelta("1D")
    frames = {c: px.columns[c].frame().groupby(day).agg(how) for c, how in rules.items()}
    return Table(
        "daily",
        {c: Panel(f.to_numpy(), pd.DatetimeIndex(f.index).asi8, NAMES) for c, f in frames.items()},
    )


@every_indicator
def test_a_forming_bar_is_worth_what_it_would_be_if_it_ended_now(px, indicator):
    forming = indicator(px.so_far("1D"))
    assert np.isfinite(forming[-24:, 0]).all()
    for row in (0, 23, 24, 130, 239, 240, 241, 377, ROWS - 1):
        whole = indicator(days(first(px, row + 1)))
        traded = ~np.isnan(px.close[row])
        np.testing.assert_allclose(forming[row, traded], whole[-1, traded], rtol=1e-9)
        assert np.isnan(forming[row, ~traded]).all()


@every_indicator
def test_later_rows_change_nothing(px, indicator):
    for bars in (lambda t: t, lambda t: t.so_far("4h")):
        np.testing.assert_array_equal(indicator(bars(first(px, 333)))[:], indicator(bars(px))[:333])


@every_indicator
def test_a_gap_is_skipped(px, indicator):
    kept = ~np.isnan(px.close[:, 2])
    dense = Table("ohlc", {c: Panel(x[kept][:, [2]], END[kept], NAMES[2:]) for c, x in px.columns.items()})
    result = indicator(px)
    np.testing.assert_array_equal(result[kept, 2], indicator(dense)[:, 0])
    assert np.isnan(result[~kept, 2]).all()


@pytest.mark.parametrize(
    ("of", "params", "window"),
    [
        (ta._total, (20,), 20),
        (ta._std, (20, 1), 20),
        (ta._smooth, (20, 0.1), 0),
        (ta._ewm_std, (20,), 0),
        (ta._pewma, (0.9, 0.5, 30), 0),
        (ta._previous, (), 0),
    ],
)
def test_one_step_at_a_time_is_the_whole(px, of, params, window):
    x, state, rows = px.close[:, 0], of.start, []
    for k in range(ROWS):
        gone = x[k - window] if window and k >= window else np.nan
        state, *values = of.step(state, x[k], gone, *params)
        rows.append(values)
    whole = of(px.close, *params, window=window)
    whole = whole if isinstance(whole, list) else [whole]
    np.testing.assert_array_equal(np.array(rows), np.stack([w[:, 0] for w in whole], axis=1))


def test_a_bar_so_far(px):
    day = pd.DatetimeIndex(END - 1).floor("1D")
    for column, how in {"high": "cummax", "low": "cummin"}.items():
        by_pandas = px.columns[column].frame().groupby(day).transform(how)
        np.testing.assert_array_equal(px.so_far("1D").columns[column][:], by_pandas)
    ones = px.close.like(np.ones(px.close.shape))
    # the first row ends at midnight: it is the last of the day before
    np.testing.assert_array_equal(ones.so_far("1D", "sum")[1:, 0], np.arange(ROWS - 1) % 24 + 1)
    np.testing.assert_array_equal(px.close.so_far("4h", "first")[5:9, 0], np.full(4, px.close[5, 0]))


def test_rows_of_a_bar_so_far_are_not_bars(px):
    today = px.close.so_far("1D")
    for by_rows in (lambda: today.shift(), lambda: ts.mean(today, 3), lambda: ts.std(today, "3D")):
        with pytest.raises(ValueError, match="rows are not bars"):
            by_rows()
    with pytest.raises(ValueError, match="whole number of rows"):
        px.close.so_far("90min")
    # beside hourly values it is an hourly value: the average is of hours
    ratio = px.close / today
    assert (today * 2).forming and not ratio.forming


def test_short_and_empty_series():
    x = Panel(np.array([[1.0, np.nan], [2.0, np.nan]]), END[:2], ("X:A", "X:B"))
    for indicator in ROLLING:
        assert np.isnan(indicator(x, 20)[:]).all()


def test_infinity_is_unknown(px):
    """As in `qx.ops`: each indicator goes on as if the value were missing."""
    columns = {}
    for value in (np.inf, -np.inf, np.nan):
        close = px.close.values.copy()
        close[250, 0] = close[300, 1] = value
        columns[value] = px.close.like(close)
    walks = {
        "rsi": ta.rsi,
        "bollinger": ta.bollinger,
        "previous": ta.previous,
        "pewma": lambda x: ta.pewma(x, 0.95, 0.5),
        "atr": lambda x: ta.atr(Table("ohlc", {"high": px.high, "low": px.low, "close": x}, start=END - 1), 5),
    }
    of_a_period = (ta.total, ta.sma, ta.std, ta.ema, ta.rma, ta.highest, ta.lowest, ta.ewm_std)
    walks |= {f.__name__: lambda x, f=f: f(x, 5) for f in of_a_period}
    for name, walk in walks.items():
        gap = np.array(walk(columns[np.nan]), float)
        assert np.isfinite(gap[..., -1, 0]).all(), name
        for value in (np.inf, -np.inf):
            np.testing.assert_array_equal(np.array(walk(columns[value]), float), gap, err_msg=name)
