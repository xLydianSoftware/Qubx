import numpy as np
import pytest
from qx import Instrument, Market, Panel, Strategy, Table, impact, simulate
from qx.schedule import Every

HOUR = 3600 * 10**9
START = 1_704_067_200 * 10**9  # 2024-01-01
NAMES = ("X:A", "X:B")


def candles(rows=24 * 40):
    """Prices that go up and down by 1% an hour; B trades 100 times as much as A."""
    end = START + HOUR * np.arange(1, rows + 1)
    price = np.where(np.arange(rows) % 2, 101.0, 100.0)[:, None].repeat(2, axis=1)
    columns = {c: Panel(price, end, NAMES) for c in ("open", "high", "low", "close")}
    return Table("ohlc", columns | {"volume": Panel(np.full((rows, 2), [10.0, 1000.0]), end, NAMES)}, start=end - HOUR)


def test_a_day_of_volume_costs_a_day_of_volatility():
    px = candles()
    per_root = impact.square_root(px)[-1]
    a_day = 24 * 10.0 * 100.5
    volatility = 0.01 * np.sqrt(24) * 1e4
    assert per_root[0] * np.sqrt(a_day) == pytest.approx(volatility, rel=0.01)
    assert per_root[0] / per_root[1] == pytest.approx(10.0)
    assert impact.square_root(px, 0.5)[-1] == pytest.approx(per_root / 2)


def test_it_is_unknown_until_half_the_window_is():
    known = ~np.isnan(impact.square_root(candles(), window="10D")[:, 0])
    assert not known[: 24 * 5 - 1].any() and known[24 * 5 + 1 :].all()


def test_bars_of_sessions_have_gaps():
    """One bar of six hours each weekday: thirty days are some 21 of them."""
    px = candles()
    day = np.arange(len(px.end))
    keep = (day // 24 % 7 < 5) & (day % 24 == 20)
    end = px.end[keep]
    sessions = Table(
        "ohlc", {c: Panel(p.values[keep], end, NAMES) for c, p in px.columns.items()}, start=end - 6 * HOUR
    )
    assert not np.isnan(impact.square_root(sessions)[-1]).any()


def test_later_bars_change_no_cost():
    """Six bars a day on weekdays, and after 45 days on all days."""
    px = candles(24 * 120)
    hour = np.arange(len(px.end))
    rows = np.flatnonzero((hour % 24 < 6) & ((hour // 24 % 7 < 5) | (hour > 45 * 24)))
    start = px.end[rows] - HOUR
    cut = lambda k: Table(
        "ohlc", {c: Panel(p.values[rows[:k]], px.end[rows[:k]], NAMES) for c, p in px.columns.items()}, start=start[:k]
    )
    early = np.searchsorted(rows, 45 * 24)
    np.testing.assert_array_equal(impact.square_root(cut(early))[:], impact.square_root(cut(None))[:early])


def test_volume_and_moves_are_those_of_the_window_that_just_ended():
    rng = np.random.default_rng(0)
    px = candles()
    close, volume = (px.close.like(rng.uniform(1, 2, px.close.shape)) for _ in range(2))
    cost = impact.square_root(
        Table("ohlc", px.columns | {"close": close, "volume": volume}, start=px.start), window="5D"
    )
    k = 500
    last = slice(k + 1 - 120, k + 1)
    a_day = (close.values * volume.values)[last].sum(axis=0) / 5
    moves = (close.values[1:] / close.values[:-1] - 1)[k - 120 : k]
    np.testing.assert_allclose(cost[k], 1e4 * moves.std(axis=0, ddof=1) * np.sqrt(24) / np.sqrt(a_day))


class BuyOnce(Strategy):
    def schedule(self):
        return Every("1h")

    def decide(self, x, book, orders):
        if book.opened[0] == 0:
            orders.market(0, 4.0)
            orders.market(1, 1.0)


def test_four_times_the_order_pays_twice_the_slippage():
    px = candles()
    market = Market(tuple(Instrument(n, 0.01, 0.01, taker=0.0005, maker=0.0002) for n in NAMES), px, {"px": px})
    per_root = impact.square_root(px)
    fills = simulate(BuyOnce(), market, "2024-02-01", "2024-02-02", latency=None, impact_bps=per_root).fills
    paid = fills.set_index("instrument").price
    at = np.searchsorted(px.end, fills.time.iloc[0].value, side="right") - 1
    price = px.close[at][0]
    for name, qty, k in (("X:A", 4.0, 0), ("X:B", 1.0, 1)):
        assert (paid[name] / price - 1) * 1e4 == pytest.approx(per_root[at][k] * np.sqrt(qty * price), rel=1e-6)
