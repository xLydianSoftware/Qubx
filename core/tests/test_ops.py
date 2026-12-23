"""Panel operations against pandas, on data with gaps, ties and constant stretches."""

import numpy as np
import pandas as pd
import pytest
from qx import Panel, Table, ta
from qx.ops import cs, ts

WINDOW, NEEDED = 20, 10


def panel(seed: int, rows: int = 300, n: int = 40) -> Panel:
    rng = np.random.default_rng(seed)
    values = np.cumsum(rng.normal(size=(rows, n)), axis=0)
    values[rng.random((rows, n)) < 0.1] = np.nan
    values[:120, 3] = np.nan
    values[50:100, 5] = 0.1
    values[:, 7] = np.round(values[:, 7])
    values[:, 8] = np.nan
    return Panel(values, pd.Timedelta("1D").value * np.arange(1, rows + 1), tuple(f"X:C{i}" for i in range(n)))


X, Y = panel(0), panel(1)
x, y = X.frame(), Y.frame()
rolling = x.rolling(WINDOW, min_periods=NEEDED)
paired = x.where(y.notna()).rolling(WINDOW, min_periods=NEEDED)


def same(ours: Panel | np.ndarray, theirs: pd.DataFrame | pd.Series, tolerance: float = 1e-9):
    wanted = theirs.to_numpy(dtype=float)
    np.testing.assert_allclose(np.asarray(ours).reshape(wanted.shape), wanted, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (ts.sum(X, WINDOW), rolling.sum()),
        (ts.mean(X, WINDOW), rolling.mean()),
        (ts.std(X, WINDOW), rolling.std()),
        (ts.min(X, WINDOW), rolling.min()),
        (ts.max(X, WINDOW), rolling.max()),
        (ts.median(X, WINDOW), rolling.median()),
        (ts.quantile(X, WINDOW, 0.2), rolling.quantile(0.2)),
        (ts.rank(X, WINDOW), rolling.rank(pct=True)),
        (ts.mean(X, WINDOW, known=0), x.rolling(WINDOW, min_periods=1).mean()),
        (ts.mean(X, WINDOW, known=1), x.rolling(WINDOW).mean()),
        (ts.ewm(X, 7), x.ewm(halflife=7, min_periods=1).mean()),
        (ts.ewm_std(X, 8, known=0.5), x.ewm(halflife=8, min_periods=4).std()),
        (ts.ffill(X, 2), x.ffill(limit=2)),
        (ts.change(X, 3), x - x.shift(3)),
        (ts.growth(X, "3D"), x / x.shift(3) - 1),
    ],
)
def test_along_time(ours, theirs):
    same(ours, theirs)


def test_skew_of_a_window_that_varies():
    varies = rolling.std() > 1e-9
    same(ts.skew(X, WINDOW).where(varies.to_numpy()), rolling.skew().where(varies), 1e-7)


def test_a_panel_says_where_it_is_known():
    same(X.known(), x.notna())


def test_true_and_false_stay_so_and_unknown_is_false():
    up = X > 0
    for moved in (up.shift(3), up.at(X.end - 1), up.at(X.end, max_age="1h"), up.over((*X.instruments, "X:NEW"))):
        assert moved.values.dtype == bool
    assert not up.shift(3)[:3].any() and not up.at(X.end - 1)[0].any() and not up.over(("X:NEW",))[:].any()
    np.testing.assert_array_equal(up.shift(3)[3:], up[:-3])


def test_pairs_use_the_rows_where_both_are_known():
    varies = ((paired.std() > 1e-9) & (y.where(x.notna()).rolling(WINDOW, min_periods=NEEDED).std() > 1e-9)).to_numpy()
    same(ts.corr(X, Y, WINDOW).where(varies), x.rolling(WINDOW, min_periods=NEEDED).corr(y).where(varies), 1e-7)
    market = y.mean(axis=1)
    slope = x.rolling(WINDOW, min_periods=NEEDED).cov(market)
    variance = x.notna().mul(market, axis=0).where(x.notna()).rolling(WINDOW, min_periods=NEEDED).var()
    same(ts.beta(X, cs.mean(Y), WINDOW), slope / variance, 1e-7)


def test_a_constant_window_has_no_spread():
    flat = X.like(np.full(X.shape, 0.1))
    assert (ts.std(flat, WINDOW).values[WINDOW:] == 0).all()
    assert np.isnan(ts.zscore(flat, WINDOW).values).all()


def test_one_column_stands_for_every_instrument():
    market = cs.mean(X)
    assert market.shape == (len(X.end), 1)
    assert (market - X).instruments == (X - market).instruments == X.instruments
    same(ts.mean(market, WINDOW), x.mean(axis=1).rolling(WINDOW, min_periods=NEEDED).mean())
    same(X.where(market > 0), x.where(x.mean(axis=1) > 0))
    with pytest.raises(ValueError, match="different times or instruments"):
        X + X.over(X.instruments[:5])


def test_infinity_is_unknown():
    values = X.values.copy()
    values[200, 9] = np.nan
    unknown = X.like(values.copy())
    values[200, 9] = np.inf
    for operation in (cs.rank, cs.zscore, lambda p: ts.mean(p, WINDOW), lambda p: ts.ewm(p, 7), ts.ffill):
        np.testing.assert_array_equal(
            np.nan_to_num(operation(X.like(values)), posinf=0), np.nan_to_num(operation(unknown))
        )


def test_a_constant_row_has_no_spread_and_no_correlation():
    flat = X.like(np.full(X.shape, 0.1))
    assert (cs.std(flat).values == 0).all()
    assert np.isnan(cs.zscore(flat).values).all()
    assert np.isnan(cs.corr(flat, Y).values).all() and np.isnan(cs.corr(Y, flat).values).all()


def test_equal_sums_tie_whatever_the_order():
    tenths = np.random.default_rng(0).integers(1, 1000, (60, 1)) / 7.0
    shuffled = np.hstack([np.random.default_rng(i).permutation(tenths) for i in range(30)])
    same_total = Panel(shuffled, X.end[:60], tuple(map(str, range(30))))
    for whole in (ts.sum(same_total, 60, known=1), ts.mean(same_total, 60, known=1)):
        assert len(np.unique(whole[-1])) == 1


def test_an_outlier_leaves_no_trace_once_it_is_out_of_the_window():
    values = np.random.default_rng(0).normal(size=X.shape)
    clean = ts.std(X.like(values), WINDOW).values
    values[30] = 1e12
    assert (ts.std(X.like(values), WINDOW).values[30 + 2 * WINDOW :] == clean[30 + 2 * WINDOW :]).all()


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (cs.rank(X), x.rank(axis=1, pct=True)),
        (cs.place(X), x.rank(axis=1, ascending=False, method="first")),
        (cs.mean(X), x.mean(axis=1)),
        (cs.std(X), x.std(axis=1, ddof=0)),
        (cs.count(X), x.count(axis=1)),
        (cs.quantile(X, 0.3), x.quantile(0.3, axis=1)),
        (cs.demean(X), x.sub(x.mean(axis=1), axis=0)),
        (cs.zscore(X), x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1, ddof=0), axis=0)),
        (cs.winsorize(X, 0.1), x.clip(x.quantile(0.1, axis=1), x.quantile(0.9, axis=1), axis=0)),
        (cs.corr(X, Y), x.corrwith(y, axis=1)),
    ],
)
def test_across_instruments(ours, theirs):
    same(ours, theirs)


@pytest.mark.parametrize("count", [3, 10, 20])
def test_bins_are_quantile_cuts(count):
    # whole numbers keep the edges exact when the number of cells less one is a multiple of `count`
    rng = np.random.default_rng(count)
    values = np.array([rng.permutation(4 * count + 1) // (1 + t % 4) for t in range(50)], dtype=float)
    p = Panel(values, np.arange(1, 51), tuple(map(str, range(values.shape[1]))))
    edges = [np.unique(np.sort(row)[:: len(row) // count]) for row in values]
    cut = [pd.cut(row, at, labels=False, include_lowest=True) for row, at in zip(values, edges, strict=True)]
    same(cs.bins(p, count), pd.DataFrame(cut))


def test_bins_of_a_constant_row_are_unknown():
    assert np.isnan(cs.bins(X.like(np.ones(X.shape)), 5).values).all()


def test_groups_and_regressions():
    groups = {name: f"g{i % 3}" for i, name in enumerate(X.instruments) if i != 11}
    labels = pd.Series(groups).reindex(x.columns)
    same(
        cs.neutralize(X, groups),
        x.loc[:, labels.notna()].reindex(columns=x.columns) - x.T.groupby(labels).transform("mean").T,
    )
    left = cs.residual(X, Y)
    assert np.nanmax(np.abs(cs.corr(left, Y.where(~np.isnan(left.values))))) < 1e-9
    np.testing.assert_allclose(cs.sum(cs.scale(X, 2.0).like(abs(cs.scale(X, 2.0)))), 2.0)


def test_a_duration_must_fit_the_grid():
    with pytest.raises(ValueError, match="whole number"):
        ts.mean(X, "36h")


def test_equal_zscores_tie_whatever_the_scale():
    # one step after 29 equal rows is the same z-score, however large the values are
    scales = np.random.default_rng(0).uniform(1e-5, 1e3, 40)
    x = Panel(np.vstack([np.tile(scales, (29, 1)), 2 * scales]), np.arange(1, 31), tuple(map(str, range(40))))
    assert len(np.unique(ts.zscore(x, 30).values[-1])) == 1


@pytest.mark.parametrize("window", [0, -2])
def test_a_window_has_a_row_at_least(window):
    x = panel(0)
    for f in (ts.mean, ts.max, ts.rank, ts.median, ts.ewm, ta.sma, ta.ema, ta.std, ta.highest, ta.lowest, ta.ewm_std):
        with pytest.raises(ValueError, match="at least|reads the future"):
            f(x, window)
    for f in (ts.shift, ts.ffill):
        with pytest.raises(ValueError, match="reads the future"):
            f(x, -2)
    with pytest.raises(ValueError, match="reads the future"):
        ta.indicator(0.0)(lambda state, x, gone: (state, gone))(x, window=-1)


def test_a_duration_needs_rows_equally_far_apart():
    """Such as funding every 8 hours that goes over to every hour."""
    hour = 3600 * 10**9
    end = np.concatenate([np.arange(0, 80, 8), np.arange(80, 100)]) * hour
    funding = Panel(np.ones((len(end), 1)), end, ("a",))
    with pytest.raises(ValueError, match="not equally far apart"):
        ts.mean(funding, "1D")
    assert ts.mean(funding, 3)[-1, 0] == 1.0


def test_times_that_do_not_rise_are_refused():
    with pytest.raises(ValueError, match="do not rise"):
        Panel(np.ones((3, 1)), np.array([1, 3, 2]), ("a",)).at(np.array([2]))


def test_rows_of_a_table_are_contiguous():
    x = panel(0)
    rows = Table("t", {"a": x}).rows()
    assert rows.time.flags.c_contiguous and rows.instrument.flags.c_contiguous
    k, i = np.nonzero(~np.isnan(x.values))
    np.testing.assert_array_equal(rows.time, x.end[k])
    np.testing.assert_array_equal(rows.instrument, i)


def test_one_value_a_time_is_the_same_for_every_instrument():
    x = Panel(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.arange(3), ("A", "B"))
    assert x.like(np.array([7, 8, 9])).values.tolist() == [[7, 7], [8, 8], [9, 9]]
    np.testing.assert_array_equal(x.log().values, np.log(x.values))


def test_a_basket_is_one_column():
    x = Panel(np.array([[1.0, 2.0, 4.0], [np.nan, 2.0, 5.0]]), np.array([1, 2]), ("X:A", "X:B", "X:C"))
    two = x.baskets({"c-a": {"X:C": 1, "X:A": -1}, "mean": {"X:B": 0.5, "X:C": 0.5}})
    assert two.instruments == ("c-a", "mean")
    np.testing.assert_array_equal(two[:], [[3.0, 3.0], [np.nan, 3.5]])
    with pytest.raises(LookupError, match="no X:D"):
        x.baskets({"d": {"X:D": 1}})


@pytest.mark.parametrize("ties", ["average", "min", "max", "first", "dense"])
def test_order_places_equal_cells_as_pandas_does(ties):
    x = np.array([[3.0, 1.0, np.nan, 3.0, 2.0], [1.0, 1.0, 1.0, np.nan, np.nan], [np.nan] * 5])
    panel = Panel(x, np.arange(3), tuple("abcde"))
    np.testing.assert_array_equal(cs.order(panel, ties).values, pd.DataFrame(x).rank(axis=1, method=ties).to_numpy())
