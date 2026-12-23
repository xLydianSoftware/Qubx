import numpy as np
import pandas as pd
import pytest
from qx import Instrument, Market, Panel, Table, universe

DAY = 86_400 * 10**9


def panel(rows) -> Panel:
    values = np.asarray(rows, dtype=float)
    end = pd.Timestamp("2024-01-01").value + DAY * np.arange(1, len(values) + 1)
    return Panel(values, end, tuple("ABCD"[: values.shape[1]]))


def members(p: Panel) -> list[str]:
    return ["".join(np.array(p.instruments)[row]) for row in p.values]


def test_top_takes_the_largest_and_never_an_unknown():
    x = panel([[3, 2, 1, np.nan], [1, 2, 3, np.nan], [np.nan, np.nan, 1, np.nan]])
    assert members(universe.top(x, 2)) == ["AB", "BC", "C"]


def test_members_stay_between_the_times_they_are_chosen():
    x = panel([[3, 2, 1], [1, 2, 3], [1, 2, 3], [1, 2, 3], [3, 2, 1]])
    # days end on January 2 to 6; multiples of two days since 1970 are January 2, 4 and 6
    assert members(universe.top(x, 1, every="2D")) == ["A", "A", "C", "C", "A"]


def test_a_member_within_the_margin_keeps_its_place():
    x = panel([[4, 3, 2, 1], [3, 1, 2, 0], [1, 2, 4, 3]])
    assert members(universe.top(x, 2, keep=1)) == ["AB", "AB", "BC"]


def test_choosing_starts_once_something_is_known():
    x = panel([[np.nan, np.nan], [1, 2], [2, 1]])
    assert members(universe.top(x, 1, every="365D")) == ["", "B", "B"]


def test_later_rows_change_nothing_before_them():
    x = panel(np.random.default_rng(0).normal(size=(60, 4)))
    cut = Panel(x.values[:37], x.end[:37], x.instruments)
    whole = universe.top(x, 2, every="7D", keep=1)
    np.testing.assert_array_equal(whole.values[:37], universe.top(cut, 2, every="7D", keep=1).values)


def test_known_for():
    x = panel([[1, np.nan], [np.nan, 1], [1, 1], [1, np.nan]])
    assert members(universe.known_for(x, "2D")) == ["", "", "A", "AB"]


def test_the_quote_has_to_be_known():
    coins = [
        Instrument(f"X:{b}{q}", 0.1, 0.1, base=b, quote=q, taker=0.0005, maker=0.0002)
        for b, q in (("A", "USDT"), ("A", "BTC"), ("DAI", "USDT"))
    ]
    prices = Table("ohlc", {})
    assert universe.quoted_in(Market(tuple(coins), prices, {}), "USDT").tolist() == [True, False, True]
    assert universe.quoted_in(Market(tuple(coins), prices, {}), "USDT", without={"DAI"}).tolist() == [
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError, match="no base or quote is known of X:B, X:C"):
        by_hand = (
            *coins,
            Instrument("X:B", 0.1, 0.1, taker=0.0005, maker=0.0002),
            Instrument("X:C", 0.1, 0.1, taker=0.0005, maker=0.0002),
        )
        universe.quoted_in(Market(by_hand, prices, {}), "USDT")
