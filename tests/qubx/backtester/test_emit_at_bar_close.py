"""
Data listed in `emit_at_bar_close` (such as trade_flow) is stored with each bar stamped at its open, and a live feed
sends a bar when it closes. The simulator emits such a bar whole at its close and leaves its time at the open.
"""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from qubx import logger
from qubx.backtester.data import SimulatedCryptoDataProvider
from qubx.backtester.iteratedstream import IteratedDataStreamsSlicer
from qubx.backtester.simulated_data import SimulatedDataIterator
from qubx.backtester.simulator import simulate
from qubx.backtester.utils import SimulatedTimeProvider
from qubx.core.basics import DataType, TimestampedDict
from qubx.core.interfaces import IStrategy, IStrategyContext, TriggerEvent
from qubx.core.lookups import lookup
from qubx.data.storages.handy import HandyStorage

M1 = pd.Timedelta("1min")


def _bars(start: str, stop: str) -> pd.DataFrame:
    idx = pd.date_range(start, stop, freq="1min", inclusive="left")
    close = 40_000 + np.arange(len(idx), dtype=float)
    return pd.DataFrame({"open": close, "high": close + 5, "low": close - 5, "close": close, "volume": 10.0}, index=idx)


def _flow(start: str, stop: str) -> pd.DataFrame:
    idx = pd.date_range(start, stop, freq="1min", inclusive="left", name="timestamp")
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "taker_buy_volume": np.arange(len(idx), dtype=float),
            "taker_sell_volume": 1000.0 + np.arange(len(idx)),
        },
        index=idx,
    )


class FlowWatcher(IStrategy):
    subscribe_at: str = ""  # - empty: subscribe at start

    def on_init(self, ctx) -> None:
        ctx.set_base_subscription(DataType.OHLC["1min"])
        ctx.set_event_schedule("*/5 * * * *")

    def on_start(self, ctx: IStrategyContext) -> None:
        self.seen: list[tuple[pd.Timestamp, pd.Timestamp, dict]] = []
        self.subscribed = False
        if not self.subscribe_at:
            ctx.subscribe("trade_flow(1min)")
            self.subscribed = True

    def on_event(self, ctx: IStrategyContext, event: TriggerEvent):
        if not self.subscribed and pd.Timestamp(ctx.time()) >= pd.Timestamp(self.subscribe_at):
            ctx.subscribe("trade_flow(1min)")
            self.subscribed = True
        return []

    def on_market_data(self, ctx: IStrategyContext, event) -> None:
        if str(event.type) == "trade_flow(1min)":
            assert isinstance(event.data, TimestampedDict)
            self.seen.append((pd.Timestamp(ctx.time()), pd.Timestamp(event.data.time), dict(event.data.data)))


def _run(strategy: FlowWatcher, flow: pd.DataFrame, emit_at_bar_close: list[str] | None = None) -> None:
    bars = HandyStorage({"BTCUSDT": _bars("2023-12-31 22:00", "2024-01-01 03:00")}, exchange="BINANCE.UM")
    records = HandyStorage({"BTCUSDT": _bars("2023-12-31 22:00", "2024-01-01 03:00")}, exchange="BINANCE.UM")
    records.get_reader("BINANCE.UM", "SWAP").add("BTCUSDT", "trade_flow(1min)", flow)
    simulate(
        {"flow": strategy},
        data=bars,
        custom_data={"trade_flow(1min)": records},
        emit_at_bar_close=emit_at_bar_close,
        capital=100_000,
        instruments=["BINANCE.UM:BTCUSDT"],
        commissions="vip0_usdt",
        start="2024-01-01 00:00",
        stop="2024-01-01 01:00",
        silent=True,
        debug="ERROR",
        n_jobs=1,
    )


def test_a_listed_bar_reaches_the_strategy_at_its_close_with_its_own_time():
    flow = _flow("2023-12-31 22:00", "2024-01-01 03:00")
    _run(strategy := FlowWatcher(), flow, ["trade_flow"])

    assert strategy.seen
    for handed_at, stamped, data in strategy.seen:
        assert handed_at == stamped + M1
        assert data["taker_buy_volume"] == flow.loc[stamped, "taker_buy_volume"]
        assert data["taker_sell_volume"] == flow.loc[stamped, "taker_sell_volume"]

    # - every minute closing after the subscription (applied at 00:00:05) and before the stop, once
    stamps = [s for _, s, _ in strategy.seen]
    assert stamps == list(pd.date_range("2024-01-01 00:00", "2024-01-01 00:59", freq="1min", inclusive="left"))


def test_a_subscription_made_mid_run_starts_with_the_minute_in_progress():
    flow = _flow("2023-12-31 22:00", "2024-01-01 03:00")
    _run(strategy := FlowWatcher(subscribe_at="2024-01-01 00:30"), flow, ["trade_flow"])

    for handed_at, stamped, _ in strategy.seen:
        assert handed_at == stamped + M1
    live = [s for h, s, _ in strategy.seen if h > pd.Timestamp("2024-01-01 00:30")]
    assert live[0] == pd.Timestamp("2024-01-01 00:30")
    assert live == sorted(set(live))


@pytest.mark.parametrize("emit_at_bar_close", [None, []])
def test_by_default_a_bar_is_emitted_at_its_own_time(emit_at_bar_close):
    flow = _flow("2023-12-31 22:00", "2024-01-01 03:00")
    _run(strategy := FlowWatcher(), flow, emit_at_bar_close)

    assert strategy.seen
    assert all(handed_at == stamped for handed_at, stamped, _ in strategy.seen)


@pytest.mark.parametrize("subscription", ["basis(1min)", "my_data", "fundamental(market_cap)"])
def test_data_not_listed_or_listed_without_an_interval_is_emitted_at_its_own_time(subscription):
    storage = HandyStorage({"BTCUSDT": _bars("2024-01-01 00:00", "2024-01-01 01:00")}, exchange="BINANCE.UM")
    rows = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01 00:10", periods=3, freq="1min", name="timestamp")
    )
    storage.get_reader("BINANCE.UM", "SWAP").add("BTCUSDT", subscription, rows)
    isd = SimulatedDataIterator(storage)
    isd.add_instruments_for_subscription(
        subscription, lookup.find_symbol("BINANCE.UM", "BTCUSDT"), emit_at_bar_close=["trade_flow", "my_data"]
    )

    out = list(isd.create_iterable("2024-01-01 00:00", "2024-01-01 01:00"))
    assert [pd.Timestamp(d[2].time) for d in out] == list(rows.index)
    assert [d[4] for d in out] == [d[2].time for d in out]


@pytest.mark.parametrize(
    "option, subscription, delayed",
    [
        (None, "trade_flow(1min)", False),
        ([], "trade_flow(1min)", False),
        (["trade_flow"], "trade_flow(1min)", True),
        (["trade_flow"], "basis(1min)", False),
        (["trade_flow", "basis"], "basis(1min)", True),
    ],
)
def test_crypto_provider_emits_at_bar_close_what_the_config_lists(option, subscription, delayed):
    storage = HandyStorage({"BTCUSDT": _bars("2024-01-01 00:00", "2024-01-01 01:00")}, exchange="BINANCE.UM")
    rows = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]}, index=pd.date_range("2024-01-01 00:10", periods=3, freq="1min", name="timestamp")
    )
    storage.get_reader("BINANCE.UM", "SWAP").add("BTCUSDT", subscription, rows)
    isd = SimulatedDataIterator(storage)
    provider = SimulatedCryptoDataProvider(
        exchange_id="BINANCE.UM",
        channel=MagicMock(),
        time_provider=SimulatedTimeProvider(np.datetime64("2024-01-01", "ns")),
        connector=MagicMock(),
        data_source=isd,
        emit_at_bar_close=option,
    )
    provider.subscribe(subscription, {lookup.find_symbol("BINANCE.UM", "BTCUSDT")}, reset=True)

    out = list(isd.create_iterable("2024-01-01 00:00", "2024-01-01 01:00"))
    shift = M1.value if delayed else 0
    assert [d[4] - d[2].time for d in out] == [shift] * 3


@pytest.mark.parametrize(
    "subscription, listed, warned",
    [
        ("trade_flow(1min)", [], True),
        ("trade_flow(1min)", ["trade_flow"], False),
        ("my_data", [], False),
        ("quote(1min)", [], False),
        ("fundamental(market_cap)", [], False),
    ],
)
def test_an_unlisted_record_with_an_interval_is_warned_about(subscription, listed, warned):
    storage = HandyStorage({"BTCUSDT": _bars("2024-01-01 00:00", "2024-01-01 01:00")}, exchange="BINANCE.UM")
    messages: list[str] = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        SimulatedDataIterator(storage).add_instruments_for_subscription(
            subscription, lookup.find_symbol("BINANCE.UM", "BTCUSDT"), emit_at_bar_close=listed
        )
    finally:
        logger.remove(sink_id)

    assert any("emit_at_bar_close" in m for m in messages) == warned


def test_slicer_orders_streams_by_time_plus_their_delay():
    t0, m1, s30 = pd.Timestamp("2024-01-01").value, M1.value, M1.value // 2
    item = lambda t, k: TimestampedDict(time=t, data={"k": k})  # noqa: E731
    slicer = IteratedDataStreamsSlicer()
    slicer.put({"plain": iter([[item(t0 + s30 + k * m1, k) for k in range(3)]])})
    slicer.put({"delayed": iter([[item(t0 + k * m1, k) for k in range(2)]])}, delay=m1)

    out = [(key, pd.Timedelta(t - t0), v.time - t0, v.data["k"]) for key, t, v in slicer]
    assert out == [
        ("plain", pd.Timedelta("30s"), s30, 0),
        ("delayed", pd.Timedelta("1min"), 0, 0),
        ("plain", pd.Timedelta("90s"), s30 + m1, 1),
        ("delayed", pd.Timedelta("2min"), m1, 1),
        ("plain", pd.Timedelta("150s"), s30 + 2 * m1, 2),
    ]
