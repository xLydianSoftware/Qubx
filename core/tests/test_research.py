"""Research against pandas, and against signals whose worth is known."""

import numpy as np
import pandas as pd
import pytest
from qx import Panel, research

DAY = pd.Timedelta("1D").value
rng = np.random.default_rng(0)
ROWS, COINS = 200, 30
moves = rng.normal(0, 0.02, (ROWS, COINS))
gaps = rng.random((ROWS, COINS)) < 0.05


def panel(values) -> Panel:
    return Panel(values, DAY * np.arange(1, ROWS + 1), tuple(f"X:C{i}" for i in range(COINS)))


CLOSE = panel(np.exp(np.cumsum(moves, axis=0)))
NOISE = panel(np.where(gaps, np.nan, rng.normal(size=(ROWS, COINS))))
# tomorrow's return, half hidden in noise
TIP = panel(np.vstack([moves[1:], np.zeros((1, COINS))]) + rng.normal(0, 0.02, (ROWS, COINS)))
close, noise = CLOSE.frame(), NOISE.frame()


@pytest.mark.parametrize("horizon", [1, 5])
def test_ic_is_the_spearman_correlation_with_the_return_that_followed(horizon):
    came = (close.shift(-horizon) / close - 1).where(noise.notna())
    expected = noise.where(came.notna()).rank(axis=1).corrwith(came.rank(axis=1), axis=1)
    np.testing.assert_allclose(research.ic(NOISE, CLOSE, [horizon])[horizon], expected, atol=1e-12)


@pytest.mark.parametrize("horizon", [1, 5])
def test_t_counts_one_observation_in_a_horizon(horizon):
    ics = research.ic(NOISE, CLOSE, [horizon])
    known = ics[horizon].dropna()
    assert len(known) == ROWS - horizon
    t = known.mean() / (known.std() / (len(known) / horizon) ** 0.5)
    assert research.ic_stats(ics).loc[horizon, "t"] == pytest.approx(t)


def test_quantiles_are_the_mean_returns_of_the_bins():
    came = close.shift(-3) / close - 1
    expected = [came.loc[t].groupby(pd.qcut(noise.loc[t], 5, labels=False)).mean() for t in close.index[:-3]]
    np.testing.assert_allclose(research.quantiles(NOISE, CLOSE, 3, 5)[:-3], np.array(expected), atol=1e-12)


def test_earnings_and_costs_of_a_book():
    weights = research.ranked_book(NOISE)
    held = weights.frame().fillna(0)
    np.testing.assert_allclose(abs(held).sum(axis=1), 1)
    gross = (held.shift() * close.pct_change()).sum(axis=1)
    np.testing.assert_allclose(research.earned(weights, CLOSE), gross, atol=1e-12)
    net = gross - held.diff().abs().sum(axis=1) * 10 / 1e4
    found = research.costs({"noise": weights}, CLOSE, [0, 10]).loc["noise"]
    np.testing.assert_allclose(found, [r.mean() / r.std() * 365**0.5 for r in (gross, net)])


def test_a_screen_finds_the_signal_that_knows_something():
    everyone = CLOSE > 0
    few = everyone.like(np.arange(COINS) < np.full((ROWS, 1), 12))
    table = research.screen(
        {"tip": TIP, "noise": NOISE}, CLOSE, {"all": everyone, "few": few}, horizons=(1, 5), count=5
    )
    assert list(table.index) == [("all", "tip"), ("all", "noise"), ("few", "tip"), ("few", "noise")]
    assert (table.xs("tip", level="signal").t > 10).all() and (table.xs("noise", level="signal").t.abs() < 4).all()
    assert (table.sharpe_net < table.sharpe).all()


def test_decay_shows_when_the_knowledge_is_used_up():
    worth = research.decay(TIP, CLOSE, 4)
    assert worth[1] > 0.5 and (worth[2:].abs() < 0.1).all()


def test_corr_of_signals():
    table = research.corr({"a": NOISE, "opposite": -NOISE, "tip": TIP})
    np.testing.assert_allclose(table.loc["a", ["a", "opposite"]], [1, -1])
    assert abs(table.loc["a", "tip"]) < 0.1


def walk(signals, close):
    def choose(seen, prices):
        assert all(len(x.end) == 40 for x in (prices, *seen.values()))
        return research.strongest(seen, prices, horizon=1, least=0.3)

    def book(chosen, prices):
        return research.ranked_book(sum(chosen.values()))

    return research.walk_forward(signals, close, choose, book, "1970-03-01", "40D", "20D")


SIGNALS = {"tip": TIP, "copy": TIP * 2, "against": -TIP + 0.02 * NOISE, "noise": NOISE}


def test_a_walk_forward_finds_what_works_and_its_sign():
    weights, chosen = walk(SIGNALS, CLOSE)
    assert len(chosen) == 8 and (chosen["noise"] == 0).all()
    # a copy says nothing new, whichever way it points
    assert (chosen.abs().sum(axis=1) == 1).all() and chosen["against"].max() <= 0
    assert (weights.values[:58] == 0).all() and research.sharpe(research.earned(weights, CLOSE)[60:]) > 10


def test_a_walk_forward_does_not_see_the_future():
    whole, chosen = walk(SIGNALS, CLOSE)
    for rows in (100, 118, 119, 150):
        cut = lambda x: Panel(x.values[:rows], x.end[:rows], x.instruments)  # noqa: B023, E731
        part, then = walk({n: cut(x) for n, x in SIGNALS.items()}, cut(CLOSE))
        np.testing.assert_array_equal(part.values, whole.values[:rows])
        pd.testing.assert_frame_equal(then, chosen[: len(then)])
