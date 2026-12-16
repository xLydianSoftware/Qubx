"""
The simulator takes each exchange's simulated data provider from `data_providers`, the crypto one by default. A
provider's trading session sets when the updates of a daily bar come out, and a closed day gives none.
"""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from qubx.backtester.data import SIMULATED_DATA_PROVIDERS, SimulatedCryptoDataProvider, SimulatedDataProvider
from qubx.backtester.simulated_data import SimulatedDataIterator
from qubx.backtester.simulator import simulate
from qubx.backtester.utils import SimulatedTimeProvider
from qubx.core.basics import DataType
from qubx.core.exceptions import SimulationConfigError
from qubx.core.interfaces import IStrategy, IStrategyContext
from qubx.core.lookups import lookup
from qubx.data.storages.handy import HandyStorage


class _WeekdaysProvider(SimulatedDataProvider):
    """
    Open 9:30 to 16:00 on weekdays, closed at weekends.
    """

    def trading_session(self, day: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        if day.dayofweek >= 5:
            return None
        return day + pd.Timedelta("9:30:00"), day + pd.Timedelta("16:00:00")


def _daily_storage() -> HandyStorage:
    idx = pd.date_range("2024-01-01", "2024-01-10", freq="1D", inclusive="left")
    close = 40_000 + np.arange(len(idx), dtype=float)
    bars = pd.DataFrame({"open": close, "high": close + 5, "low": close - 5, "close": close, "volume": 10.0}, index=idx)
    return HandyStorage({"BTCUSDT": bars}, exchange="BINANCE.UM")


def _updates(provider_cls: type[SimulatedDataProvider]) -> pd.Series:
    isd = SimulatedDataIterator(_daily_storage(), open_close_time_indent_secs=1)
    provider = provider_cls(
        exchange_id="BINANCE.UM",
        channel=MagicMock(),
        time_provider=SimulatedTimeProvider(np.datetime64("2024-01-01", "ns")),
        connector=MagicMock(),
        data_source=isd,
    )
    provider.subscribe(DataType.OHLC["1d"], {lookup.find_symbol("BINANCE.UM", "BTCUSDT")}, reset=True)
    times = pd.to_datetime([d[4] for d in isd.create_iterable("2024-01-01", "2024-01-10")])
    return pd.Series(times, index=times.floor("1D"))


def test_crypto_provider_keeps_todays_daily_bar_updates():
    updates = _updates(SimulatedCryptoDataProvider)

    assert sorted(set(updates.index.dayofweek)) == list(range(7))
    for day, times in updates.groupby(level=0):
        assert times.min() == day + pd.Timedelta("00:00:01.100")
        assert times.max() == day + pd.Timedelta("23:59:58.900")


def test_a_provider_session_places_daily_bar_updates_and_skips_closed_days():
    updates = _updates(_WeekdaysProvider)

    assert sorted(set(updates.index.dayofweek)) == [0, 1, 2, 3, 4]
    for day, times in updates.groupby(level=0):
        assert len(times) == 4
        assert times.min() == day + pd.Timedelta("9:30:01")
        assert times.max() == day + pd.Timedelta("15:59:59")


class _DailyWatcher(IStrategy):
    def on_init(self, ctx) -> None:
        ctx.set_base_subscription(DataType.OHLC["1d"])

    def on_start(self, ctx: IStrategyContext) -> None:
        self.times: list[pd.Timestamp] = []

    def on_market_data(self, ctx: IStrategyContext, event) -> None:
        self.times.append(pd.Timestamp(ctx.time()))


def _simulate(strategy: IStrategy, data_providers: dict[str, str] | None) -> None:
    simulate(
        {"daily": strategy},
        data=_daily_storage(),
        data_providers=data_providers,
        capital=100_000,
        instruments=["BINANCE.UM:BTCUSDT"],
        commissions="vip0_usdt",
        start="2024-01-02",
        stop="2024-01-09",
        silent=True,
        debug="ERROR",
        n_jobs=1,
    )


def test_simulate_uses_the_provider_named_for_the_exchange(monkeypatch):
    monkeypatch.setitem(SIMULATED_DATA_PROVIDERS, "weekdays", _WeekdaysProvider)
    _simulate(strategy := _DailyWatcher(), {"BINANCE.UM": "weekdays"})

    assert strategy.times
    assert all(
        t.dayofweek < 5 and pd.Timedelta("9:30:00") <= t - t.floor("1D") <= pd.Timedelta("16:00:00")
        for t in strategy.times
    )


@pytest.mark.parametrize("data_providers", [None, {}, {"OTHER.EXCHANGE": "crypto"}])
def test_an_exchange_not_named_gets_the_crypto_provider(data_providers):
    _simulate(strategy := _DailyWatcher(), data_providers)

    assert any(t.dayofweek >= 5 for t in strategy.times)


def test_an_unknown_provider_name_is_refused():
    with pytest.raises(SimulationConfigError, match="no_such_provider"):
        _simulate(_DailyWatcher(), {"BINANCE.UM": "no_such_provider"})
