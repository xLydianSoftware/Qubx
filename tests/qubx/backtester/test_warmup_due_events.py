"""
A warmup over closed bars ends at the last close. The scheduled event of that close is due before the warmup's stop,
so it runs, though no data follows it.
"""

import numpy as np
import pandas as pd
import pytest

from qubx.backtester.runner import SimulationRunner
from qubx.backtester.utils import SetupTypes, SimulationSetup, recognize_simulation_data_config
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, TriggerEvent
from qubx.core.lookups import lookup
from qubx.data.storages.handy import HandyStorage

LAST_CLOSE = pd.Timestamp("2024-01-03 12:00")


def _bars(freq: str = "4h") -> pd.DataFrame:
    idx = pd.date_range("2023-12-20", LAST_CLOSE, freq=freq, inclusive="left")
    close = 40_000 + np.arange(len(idx), dtype=float)
    return pd.DataFrame({"open": close, "high": close + 5, "low": close - 5, "close": close, "volume": 10.0}, index=idx)


class EventWatcher(IStrategy):
    def on_init(self, ctx) -> None:
        ctx.set_base_subscription(DataType.OHLC["4h"])
        ctx.set_event_schedule("0 */4 * * *")

    def on_start(self, ctx: IStrategyContext) -> None:
        self.events: list[pd.Timestamp] = []
        self.last_closes: list[float] = []

    def on_event(self, ctx: IStrategyContext, event: TriggerEvent):
        now = pd.Timestamp(ctx.time())
        self.events.append(now)
        self.last_closes.append(ctx.ohlc(ctx.instruments[0], "4h", 10)[0].close)
        # - the signal of the last close
        return [i.signal(ctx, 0.1) for i in ctx.instruments if i.symbol == "BTCUSDT" and now == LAST_CLOSE]


def _run(stop: str, warmup_mode: bool) -> tuple[EventWatcher, SimulationRunner]:
    strategy = EventWatcher()
    symbols = ["BTCUSDT", "ETHUSDT"]
    instruments = [i for s in symbols if (i := lookup.find_symbol("BINANCE.UM", s)) is not None]
    runner = SimulationRunner(
        setup=SimulationSetup(
            setup_type=SetupTypes.STRATEGY,
            name="watcher",
            generator=strategy,
            tracker=None,
            instruments=instruments,
            exchanges=["BINANCE.UM"],
            capital=100_000,
            base_currency="USDT",
            commissions="vip0_usdt",
        ),
        data_config=recognize_simulation_data_config(
            HandyStorage({s: _bars() for s in symbols}, exchange="BINANCE.UM"), None
        ),
        start=pd.Timestamp("2024-01-01"),
        stop=pd.Timestamp(stop),
        warmup_mode=warmup_mode,
    )
    runner.run(silent=True)
    return strategy, runner


def test_the_event_of_the_last_close_runs_and_its_signal_trades():
    strategy, runner = _run("2024-01-03 13:51", warmup_mode=True)

    assert strategy.events[-1] == LAST_CLOSE
    assert strategy.events.count(LAST_CLOSE) == 1
    assert strategy.last_closes[-1] == _bars()["close"].iloc[-1]
    assert [i.symbol for i, p in runner.ctx.account.get_positions().items() if p.quantity > 0] == ["BTCUSDT"]


def test_every_event_due_before_the_stop_runs_once_and_none_after_it():
    strategy, _ = _run("2024-01-03 21:00", warmup_mode=True)

    assert strategy.events[-3:] == [LAST_CLOSE, LAST_CLOSE + pd.Timedelta("4h"), LAST_CLOSE + pd.Timedelta("8h")]
    assert len(strategy.events) == len(set(strategy.events))


@pytest.mark.parametrize("stop", ["2024-01-03 13:51"])
def test_a_backtest_still_ends_with_its_data(stop):
    strategy, _ = _run(stop, warmup_mode=False)

    assert strategy.events[-1] < LAST_CLOSE
