"""A chain on paper does what it does in a simulation, also when the run dies in between."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import qx
from qx.chains import FixedLeverage, after, at, entry_by, exchanges, exit_by, iff, market, when
from qx.data import Tail
from test_data import BOTH, fake  # noqa: F401, a fixture
from test_paper import MINUTE, NOW, Flips, trade_all_day, walk  # noqa: F401, a fixture

U = exchanges.perps("BINANCE.UM", bars="1min")
moved = U.close.ret("5min")
rising = U[U.close.mean("30min") > U.close.mean("2h")]
chain = (
    rising
    >> at("15min +1s")
    >> entry_by(market(iff(moved.rank(across="symbols") == 1, 1, -0.5) * FixedLeverage(0.2, hold_qty=True)))
    >> exit_by(when(moved.abs() > 0.004) | after("40min"))
)


@pytest.mark.parametrize("cuts", [(), (600, 615, 700)])
def test_paper_does_what_the_simulation_does(walk, tmp_path, cuts):  # noqa: F811
    day = qx.load({"px": replace(Flips().data()["px"], history="1D")}, BOTH, NOW, "2024-02-02")
    day = replace(day, data={"px": day.data["px"], "ohlc_1min": day.data["px"]})
    tail, times = Tail(chain.data(), BOTH, "1D", NOW), [NOW.value + m * MINUTE for m in cuts]
    fills, venue, _ = trade_all_day(chain, day, tail, tmp_path / "s.db", times, step=MINUTE)
    r = qx.simulate(chain, day, NOW, "2024-02-02", capital=100_000.0, compile=False)
    time = pd.DatetimeIndex(r.fills.time).as_unit("ns").asi8
    truth = list(zip(time, r.fills.instrument, r.fills.qty, r.fills.price, strict=True))
    assert len(truth) == len(fills) > 50
    for mine, his in zip(fills, truth, strict=True):
        assert mine[:2] == his[:2] and mine[2:] == pytest.approx(his[2:])
    assert venue.account().equity["main"] == pytest.approx(r.equity.iloc[-1])
    assert np.isfinite(r.equity).all()
