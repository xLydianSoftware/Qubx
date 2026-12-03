from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, TypeAlias

import numpy as np
import pandas as pd

from qubx import logger
from qubx.core.basics import (
    DEFAULT_MAINTENANCE_MARGIN,
    STABLE_CURRENCIES,
    Balance,
    CtrlChannel,
    DataType,
    Instrument,
    ITimeProvider,
    Signal,
    TriggerEvent,
    dt_64,
)
from qubx.core.events import ChannelMessage
from qubx.core.exceptions import SimulationConfigError, SimulationError
from qubx.core.helpers import BasicScheduler
from qubx.core.interfaces import IStrategy, IStrategyContext, ITransferManager, PositionsTracker
from qubx.core.lookups import lookup
from qubx.core.utils import time_delta_to_str
from qubx.data.storage import IStorage
from qubx.utils.misc import safe_dtype_timeframe
from qubx.utils.runner.configs import PrefetchConfig
from qubx.utils.time import to_timedelta

SymbolOrInstrument_t: TypeAlias = str | Instrument
ExchangeName_t: TypeAlias = str
SubsType_t: TypeAlias = str | DataType
DataDecls_t: TypeAlias = IStorage | dict[SubsType_t, IStorage | dict[SymbolOrInstrument_t, IStorage]]


StrategyOrSignals_t: TypeAlias = IStrategy | pd.DataFrame | pd.Series
DictOfStrats_t: TypeAlias = dict[str, StrategyOrSignals_t]
StrategiesDecls_t: TypeAlias = (
    StrategyOrSignals_t
    | DictOfStrats_t
    | dict[str, DictOfStrats_t]
    | dict[str, StrategyOrSignals_t | list[StrategyOrSignals_t | PositionsTracker]]
    | list[StrategyOrSignals_t | PositionsTracker]
    | tuple[StrategyOrSignals_t | PositionsTracker]
)


def _timedelta_to_numpy(x: str | int) -> int:
    return to_timedelta(x).to_numpy().item()


DEFAULT_DAILY_SESSION = (_timedelta_to_numpy("00:00:00.100"), _timedelta_to_numpy("23:59:59.900"))
STOCK_DAILY_SESSION = (_timedelta_to_numpy("9:30:00.100"), _timedelta_to_numpy("15:59:59.900"))
CME_FUTURES_DAILY_SESSION = (_timedelta_to_numpy("8:30:00.100"), _timedelta_to_numpy("15:14:59.900"))


class SetupTypes(Enum):
    UKNOWN = "unknown"
    LIST = "list"
    TRACKER = "tracker"
    SIGNAL = "signal"
    STRATEGY = "strategy"
    SIGNAL_AND_TRACKER = "signal_and_tracker"
    STRATEGY_AND_TRACKER = "strategy_and_tracker"


def _type(obj: Any) -> SetupTypes:
    if obj is None:
        t = SetupTypes.UKNOWN
    elif isinstance(obj, (list, tuple)):
        t = SetupTypes.LIST
    elif isinstance(obj, PositionsTracker):
        t = SetupTypes.TRACKER
    elif isinstance(obj, (pd.DataFrame, pd.Series)):
        t = SetupTypes.SIGNAL
    elif isinstance(obj, IStrategy):
        t = SetupTypes.STRATEGY
    else:
        t = SetupTypes.UKNOWN
    return t


def _settle_currencies(instruments: list[Instrument], exchange: str) -> set[str]:
    return {i.settle.upper() for i in instruments if i.exchange == exchange and i.settle}


def _derive_settle_currency(instruments: list[Instrument], exchange: str) -> str | None:
    """The one settle currency a venue's instruments agree on, or None when absent, mixed, or
    not a recognized stable — BINANCE.UM:ETHBTC settles in BTC, and BTC is not 1.0 of capital."""
    settles = _settle_currencies(instruments, exchange)
    if len(settles) != 1:
        return None
    settle = settles.pop()
    return settle if settle in STABLE_CURRENCIES else None


@dataclass
class SimulationSetup:
    """
    Configuration of setups in the simulation.
    """

    setup_type: SetupTypes
    name: str
    generator: StrategyOrSignals_t
    tracker: PositionsTracker | None
    instruments: list[Instrument]
    exchanges: list[str]
    capital: float | dict[str, float]
    base_currency: str | dict[str, str]
    commissions: str | dict[str, str | None] | None = None
    signal_timeframe: str = "1Min"
    accurate_stop_orders_execution: bool = False
    enable_funding: bool = False
    maint_margin_rate: float = DEFAULT_MAINTENANCE_MARGIN
    base_currencies: dict[str, str] = field(init=False, default_factory=dict)
    # - account -> the markets it trades, its own first, for accounts trading more; see set_accounts
    account_markets: dict[str, tuple[str, ...]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        # Per-exchange base currency: explicit mapping wins, else the venue's shared settle
        # currency, else the scalar. AccountState upper-cases, so normalize here or the seeded
        # Balance lands under a key total_capital never reads.
        explicit = (
            {ex: ccy.upper() for ex, ccy in self.base_currency.items()}
            if isinstance(self.base_currency, dict)
            else {}
        )
        default_ccy = (
            self.base_currency.upper()
            if isinstance(self.base_currency, str)
            else (explicit.get(self.exchanges[0], "USDT") if self.exchanges else "USDT")
        )
        self.base_currencies = {}
        for ex in self.exchanges:
            resolved = explicit.get(ex) or _derive_settle_currency(self.instruments, ex)
            if resolved is None and (settles := _settle_currencies(self.instruments, ex)):
                logger.debug(
                    f"No single stable settle currency for {ex} (saw {sorted(settles)}) "
                    f"- using {default_ccy} as its base currency"
                )
            self.base_currencies[ex] = resolved or default_ccy
        self.base_currency = self.base_currencies[self.exchanges[0]] if self.exchanges else default_ccy
        # Normalize capital to a per-exchange dict: split evenly when a single float is given
        if isinstance(self.capital, (int, float)):
            n = len(self.exchanges)
            per_exchange = float(self.capital) / n if n > 0 else float(self.capital)
            self.capital = {exchange: per_exchange for exchange in self.exchanges}

    def set_accounts(self, accounts: dict[str, list[str]] | dict[str, tuple[str, ...]]) -> None:
        """Trade each account's further markets on that account: one capital pool, their capital
        merged into the account's. Each market keeps its own simulated exchange (fees, execution).
        Markets not traded in this setup are ignored."""
        assert isinstance(self.capital, dict)
        for account, markets in accounts.items():
            further = [m for m in markets if m != account and m in self.exchanges]
            if not further:
                continue
            if account not in self.exchanges:
                raise SimulationConfigError(f"account {account}: not traded in this setup")
            for market in further:
                if self.base_currencies[market] != self.base_currencies[account]:
                    raise SimulationConfigError(
                        f"account {account}: market {market} has another base currency "
                        f"({self.base_currencies[market]} vs {self.base_currencies[account]})"
                    )
                self.capital[account] = self.capital.get(account, 0.0) + self.capital.pop(market, 0.0)
            self.account_markets[account] = (account, *further)

    def __str__(self) -> str:
        return f"{self.name} {self.setup_type} capital {self.capital} {self.base_currency} for [{','.join(map(lambda x: x.symbol, self.instruments))}] @ {self.exchanges}[{self.commissions}]"


def initial_balances(setup: SimulationSetup) -> dict[str, Balance]:
    """Startup balance per exchange, each in that venue's own base currency."""
    assert isinstance(setup.capital, dict)
    return {
        exchange: Balance(
            exchange=exchange,
            currency=setup.base_currencies[exchange],
            total=capital,
            free=capital,
            locked=0.0,
        )
        for exchange, capital in setup.capital.items()
    }


# fmt: off
@dataclass
class SimulationDataConfig:
    """
    Configuration of data passed to the simulator.
    """
    data_storage: IStorage                                           # main data provider (storage)
    customized_data_storages: dict[str, IStorage]                    # may have custom storages for subscription types (like {"quote": stor2, "features": stor3} etc)
    aux_storage: IStorage | None = None                              # aux data storage (if not specified data_storage will be used)
    prefetch_config: PrefetchConfig | None = None                    # prefetch configuration
    trading_sessions_time: dict[str, tuple[int, int]] | None = None  # per-exchange session overrides
    default_trading_sessions_time: tuple[int, int] = DEFAULT_DAILY_SESSION  # fallback for exchanges not in the dict
    emit_at_bar_close: list[str] | None = None                       # data emitted at its bar's close
# fmt: on


class SimulatedScheduler(BasicScheduler):
    def run(self):
        self._is_started = True
        _has_tasks = False
        _time = self.time_sec()
        for k in self._crons.keys():
            _has_tasks |= self._arm_schedule(k, _time)


class SimulatedCtrlChannel(CtrlChannel):
    """
    Simulated communication channel. Here we don't use queue but it invokes callback directly
    """

    _callback: Callable[[tuple], bool]

    def register(self, callback):
        self._callback = callback

    def send(self, data):
        # - dispatch synchronously: typed connector events go to process_event,
        #   legacy market-data tuples go to process_data. Mirrors the live dispatch rule in
        #   StrategyContext.__process_incoming_data_loop, deliberately WITHOUT its
        #   health-monitor labels / error notifier / stop-on-True handling: this is the
        #   backtest hot path and must stay a bare callback invocation.
        if isinstance(data, ChannelMessage):
            return self._callback.process_event(data)
        return self._callback.process_data(*data)

    def receive(self, timeout: int | None = None) -> Any:
        raise SimulationError("Method SimulatedCtrlChannel::receive() should not be called in a simulated environment.")

    def stop(self):
        self.control.clear()

    def start(self):
        self.control.set()


class SimulatedTimeProvider(ITimeProvider):
    _current_time: dt_64

    def __init__(self, initial_time: dt_64 | str):
        self._current_time = np.datetime64(initial_time, "ns") if isinstance(initial_time, str) else initial_time

    def time(self) -> dt_64:
        return self._current_time

    def set_time(self, time: dt_64):
        self._current_time = max(time, self._current_time)


class SignalsProxy(IStrategy):
    """
    Proxy strategy for generated signals.
    """

    timeframe: str = "1m"

    def on_init(self, ctx: IStrategyContext):
        ctx.set_base_subscription(DataType.OHLC[self.timeframe])

    def on_event(self, ctx: IStrategyContext, event: TriggerEvent) -> list[Signal] | None:
        if event.data and event.type == "event":
            signal = event.data.get("order")
            # - TODO: also need to think about how to pass stop/take here
            if signal is not None and event.instrument:
                return [event.instrument.signal(ctx, signal)]
        return None


def _process_single_symbol_or_instrument(
    symbol_or_instrument: SymbolOrInstrument_t,
    default_exchange: ExchangeName_t | None,
    requested_exchange: ExchangeName_t | None,
) -> tuple[Instrument | None, str | None]:
    """
    Process a single symbol or instrument and return the resolved instrument and exchange.

    Supports notation formats:
        "BTCUSDT"                    - plain symbol (uses default_exchange)
        "BINANCE.UM:BTCUSDT"        - 2-part (exchange:symbol)
        "BINANCE.UM:SWAP:BTCUSDT"   - 3-part (exchange:market_type:symbol)

    Returns:
        tuple[Instrument | None, str | None]: (instrument, exchange) or (None, None) if processing failed
    """
    match symbol_or_instrument:
        case str():
            _e, _mt, _s = Instrument.parse_notation(symbol_or_instrument)

            # - fall back to default exchange if not specified
            if _e is None:
                _e = default_exchange

            if _e is None:
                logger.warning(
                    f"Can't extract exchange name from symbol's spec ({symbol_or_instrument}) and exact exchange name is not provided - skip this symbol !"
                )
                return None, None

            if (
                requested_exchange is not None
                and isinstance(requested_exchange, str)
                and _e.lower() != requested_exchange.lower()
            ):
                logger.warning(
                    f"Exchange from symbol's spec ({_e}) is different from requested: {requested_exchange} !"
                )

            if (instrument := lookup.find_symbol(_e, _s, market_type=_mt)) is not None:
                return instrument, _e.upper()
            else:
                logger.warning(f"Can't find instrument for specified symbol ({symbol_or_instrument}) - ignoring !")
                return None, None

        case Instrument():
            return symbol_or_instrument, symbol_or_instrument.exchange

        case _:
            raise SimulationConfigError(
                f"Unsupported type for {symbol_or_instrument} only str or Instrument instances are allowed!"
            )


def find_instruments_and_exchanges(
    instruments: Sequence[SymbolOrInstrument_t] | Mapping[ExchangeName_t, Sequence[SymbolOrInstrument_t]],
    exchange: ExchangeName_t | list[ExchangeName_t] | None,
) -> tuple[list[Instrument], list[ExchangeName_t]]:
    _instrs: list[Instrument] = []
    _exchanges = [] if exchange is None else [exchange] if isinstance(exchange, str) else exchange

    # - single exchange string for symbol resolution, None if multiple provided
    _single_exchange: ExchangeName_t | None = exchange if isinstance(exchange, str) else None

    # Handle dictionary case where instruments is {exchange: [symbols]}
    if isinstance(instruments, dict):
        for exchange_name, symbol_list in instruments.items():
            if exchange_name not in _exchanges:
                _exchanges.append(exchange_name)

            for symbol in symbol_list:
                instrument, resolved_exchange = _process_single_symbol_or_instrument(
                    symbol, exchange_name, _single_exchange
                )
                if instrument is not None and resolved_exchange is not None:
                    _instrs.append(instrument)
                    _exchanges.append(resolved_exchange)

    # Handle list case
    else:
        for symbol in instruments:
            instrument, resolved_exchange = _process_single_symbol_or_instrument(
                symbol, _single_exchange, _single_exchange
            )
            if instrument is not None and resolved_exchange is not None:
                _instrs.append(instrument)
                _exchanges.append(resolved_exchange)

    # sorted, not list(set(...)): string hashing is per-process randomized, and exchanges[0]
    # decides the persisted scalar base_currency of a multi-venue run.
    return _instrs, sorted(set(_exchanges))


class _StructureSniffer:
    def _is_strategy(self, obj) -> bool:
        return _type(obj) == SetupTypes.STRATEGY

    def _is_tracker(self, obj) -> bool:
        return _type(obj) == SetupTypes.TRACKER

    def _is_signal(self, obj) -> bool:
        return _type(obj) == SetupTypes.SIGNAL

    def _is_signal_or_strategy(self, obj) -> bool:
        return self._is_signal(obj) or self._is_strategy(obj)

    def _possible_instruments_ids(self, i: Instrument) -> set[str]:
        return set((i.symbol, str(i), f"{i.exchange}:{i.symbol}"))

    def _pick_instruments(self, instruments: list[Instrument], s: pd.Series | pd.DataFrame) -> list[Instrument]:
        if isinstance(s, pd.Series):
            _instrs = [i for i in instruments if s.name in self._possible_instruments_ids(i)]

        elif isinstance(s, pd.DataFrame):
            _s_cols = set(s.columns)
            _instrs = [i for i in instruments if self._possible_instruments_ids(i) & _s_cols]

        else:
            raise SimulationConfigError("Invalid signals or strategy configuration")

        return list(set(_instrs))

    def _name_in_instruments(self, n, instrs: list[Instrument]) -> bool:
        return any([n in self._possible_instruments_ids(i) for i in instrs])

    def _check_signals_structure(
        self, instruments: list[Instrument], s: pd.Series | pd.DataFrame
    ) -> pd.Series | pd.DataFrame:
        if isinstance(s, pd.Series):
            # - it's possible to put anything to series name, so we convert it to string
            s.name = str(s.name)
            if not self._name_in_instruments(s.name, instruments):
                raise SimulationConfigError(f"Can't find instrument for signal's name: '{s.name}'")

        if isinstance(s, pd.DataFrame):
            s.columns = s.columns.map(lambda x: str(x))
            for col in s.columns:
                if not self._name_in_instruments(col, instruments):
                    raise SimulationConfigError(f"Can't find instrument for signal's name: '{col}'")
        return s


def recognize_simulation_configuration(
    name: str,
    configs: StrategiesDecls_t,
    instruments: list[Instrument],
    exchanges: list[str],
    capital: float | dict[str, float],
    basic_currency: str | dict[str, str],
    commissions: str | dict[str, str | None] | None,
    signal_timeframe: str,
    accurate_stop_orders_execution: bool,
    run_separate_instruments: bool = False,
    enable_funding: bool = False,
    maint_margin_rate: float = DEFAULT_MAINTENANCE_MARGIN,
) -> list[SimulationSetup]:
    """
    Recognize and create setups based on the provided simulation configuration.

    This function processes the given configuration and creates a list of SimulationSetup
    objects that represent different simulation scenarios. It handles various types of
    configurations including dictionaries, lists, signals, and strategies.

    Parameters:
    - name (str): The name of the simulation setup.
    - configs (VariableStrategyConfig): The configuration for the simulation. Can be a
        strategy, signals, or a nested structure of these.
    - instruments (list[Instrument]): List of available instruments for the simulation.
    - exchange (str): The name of the exchange to be used.
    - capital (float): The initial capital for the simulation.
    - basic_currency (str): The base currency for the simulation.
    - commissions (str): The commission structure to be applied.
    - signal_timeframe (str): Timeframe for generated signals.
    - accurate_stop_orders_execution (bool): If True, enables more accurate stop order execution simulation.
    - run_separate_instruments (bool): If True, creates separate setups for each instrument.
    - enable_funding (bool): If True, enables funding rate simulation, default is False.
    - maint_margin_rate (float): Maintenance margin as a fraction of notional for simulated positions.

    Returns:
    - list[SimulationSetup]: A list of SimulationSetup objects, each representing a
        distinct simulation configuration based on the input parameters.

    Raises:
    - SimulationConfigError: If the signal structure is invalid or if an instrument cannot be found
        for a given signal.
    """

    r = list()
    _sniffer = _StructureSniffer()

    # fmt: off
    if isinstance(configs, dict):
        for n, v in configs.items():
            _n = (name + "/") if name else ""
            r.extend(
                recognize_simulation_configuration(
                    _n + n, v, instruments, exchanges, capital, basic_currency, commissions, 
                    signal_timeframe, accurate_stop_orders_execution, run_separate_instruments,
                    enable_funding, maint_margin_rate
                )
            )

    elif isinstance(configs, (list, tuple)):
        if len(configs) == 2 and _sniffer._is_signal_or_strategy(configs[0]) and _sniffer._is_tracker(configs[1]):
            c0, c1 = configs[0], configs[1]
            _s = _sniffer._check_signals_structure(instruments, c0)   # type: ignore

            if _sniffer._is_signal(c0):
                _t = SetupTypes.SIGNAL_AND_TRACKER

            if _sniffer._is_strategy(c0):
                _t = SetupTypes.STRATEGY_AND_TRACKER

            # - extract actual symbols that have signals
            setup_instruments = _sniffer._pick_instruments(instruments, _s) if _sniffer._is_signal(c0) else instruments
            
            if run_separate_instruments:
                # Create separate setups for each instrument
                for instrument in setup_instruments:
                    _s1 = _s[instrument.symbol] if isinstance(_s, pd.DataFrame) else _s
                    r.append(
                        SimulationSetup(
                            _t, f"{name}/{instrument.symbol}", _s1, c1,   # type: ignore
                            [instrument],
                            exchanges, capital, basic_currency, commissions, 
                            signal_timeframe, accurate_stop_orders_execution,
                            enable_funding, maint_margin_rate
                        )
                    )
            else:
                r.append(
                    SimulationSetup(
                        _t, name, _s, c1,   # type: ignore
                        setup_instruments,
                        exchanges, capital, basic_currency, commissions, 
                        signal_timeframe, accurate_stop_orders_execution,
                        enable_funding, maint_margin_rate
                    )
                )
        else:
            for j, s in enumerate(configs):
                r.extend(
                    recognize_simulation_configuration(
                        # name + "/" + str(j), s, instruments, exchange, capital, basic_currency, commissions
                        name, s, instruments, exchanges, capital, basic_currency, commissions,  # type: ignore
                        signal_timeframe, accurate_stop_orders_execution, run_separate_instruments,
                        enable_funding, maint_margin_rate
                    )
                )

    elif _sniffer._is_strategy(configs):
        if run_separate_instruments:
            # Create separate setups for each instrument
            for instrument in instruments:
                r.append(
                    SimulationSetup(
                        SetupTypes.STRATEGY,
                        f"{name}/{instrument.symbol}", configs, None, [instrument],
                        exchanges, capital, basic_currency, commissions, 
                        signal_timeframe, accurate_stop_orders_execution,
                        enable_funding, maint_margin_rate
                    )
                )
        else:
            r.append(
                SimulationSetup(
                    SetupTypes.STRATEGY,
                    name, configs, None, instruments,
                    exchanges, capital, basic_currency, commissions, 
                    signal_timeframe, accurate_stop_orders_execution,
                    enable_funding, maint_margin_rate
                )
            )

    elif _sniffer._is_signal(configs):
        # - check structure of signals
        c1 = _sniffer._check_signals_structure(instruments, configs)  # type: ignore
        setup_instruments = _sniffer._pick_instruments(instruments, c1)
        
        if run_separate_instruments:
            # Create separate setups for each instrument
            for instrument in setup_instruments:
                _c1 = c1[instrument.symbol] if isinstance(c1, pd.DataFrame) else c1
                r.append(
                    SimulationSetup(
                        SetupTypes.SIGNAL,
                        f"{name}/{instrument.symbol}", _c1, None, [instrument],
                        exchanges, capital, basic_currency, commissions, 
                        signal_timeframe, accurate_stop_orders_execution,
                        enable_funding, maint_margin_rate
                    )
                )
        else:
            r.append(
                SimulationSetup(
                    SetupTypes.SIGNAL,
                    name, c1, None, setup_instruments,
                    exchanges, capital, basic_currency, commissions, 
                    signal_timeframe, accurate_stop_orders_execution,
                    enable_funding, maint_margin_rate
                )
            )

    # fmt: on
    return r


def _adjust_open_close_time_indent_secs(timeframe: pd.Timedelta | None, original_indent_secs: int) -> int:
    if timeframe is None:
        return original_indent_secs

    # - if it triggers at daily+ bar let's assume this bar is 'closed' 5 min before exact closing time
    if timeframe >= to_timedelta("1d"):
        return max(original_indent_secs, 5 * 60)

    # - if it triggers at 1Min+ bar let's assume this bar is 'closed' 5 sec before exact closing time
    if timeframe >= to_timedelta("1min"):
        return max(original_indent_secs, 5)

    # - for all sub-minute timeframes just use 1 sec shift
    if timeframe > to_timedelta("1s"):
        return max(original_indent_secs, 1)

    # - for rest just keep original indent
    return original_indent_secs


def _get_default_warmup_period(base_subscription: str, in_timeframe: pd.Timedelta | None) -> pd.Timedelta:
    if in_timeframe is None or base_subscription in [DataType.QUOTE, DataType.TRADE, DataType.ORDERBOOK]:
        return to_timedelta("1Min")

    if in_timeframe < to_timedelta("1h"):
        return 5 * in_timeframe

    return 2 * in_timeframe


def get_default_warmup(base_subscription: str) -> dict[str, str]:
    assert (tf := safe_dtype_timeframe(base_subscription)) is not None

    # - Apply warmup periods before the start
    #   merge default warmups with strategy warmups (strategy warmups take precedence)
    return {
        str(base_subscription): time_delta_to_str(_get_default_warmup_period(str(base_subscription), tf).asm8.item())
    }


def find_open_close_time_indent_secs_from_subscription(
    subscription: str, original_indent_secs: int
) -> tuple[int, pd.Timedelta | None]:
    """
    Try to detect what time indeent to use in simulated data for given subscription.
    This only applies when OHLC or OHLC_* data is provided and we need to emulated updates from it.
    On raw data (like quotes, trades, etc) we don't need any indents.

    :param subscription: subscription (ohlc must have timeframe like: ohlc(1h) etc)
    :param original_indent_secs: default indent
    :return: derived adjusted time indent in seconds
    """
    _tf = safe_dtype_timeframe(subscription)
    return (_adjust_open_close_time_indent_secs(_tf, original_indent_secs), _tf)


def recognize_simulation_data_config(
    data_storage: IStorage,
    custom_data: dict[str, IStorage] | None,
    aux_data_storage: IStorage | None = None,
    prefetch_config: PrefetchConfig | None = None,
    trading_sessions_time: str | dict[str, str | tuple[int, int] | tuple[str, str]] | None = None,
    emit_at_bar_close: list[str] | None = None,
) -> SimulationDataConfig:
    """
    Recognizes and configures simulation data based on the provided config.

    This function processes the given data declarations and determines the appropriate
    data provieders and configurations for simulation.

    Parameters:
    - data_provider (IStorage): The data storage provider for the simulation.
    - custom_data (dict[str, IStorage]): auxiliary data providers (like for fundamental data or as substitution of main data etc)
    - aux_data_storage (IStorage): aux storage
    - trading_sessions_time: trading time for simulation.
        It may be just a string ("STOCKS", "DEFAULT", "CME") - so applied for all exchanges
        or dictionary like {"NYSE": "STOCKS", "BINANCE": ("00:00:00", "23:59:59")}
    - emit_at_bar_close: data whose bars are stamped at their open and emitted whole when they close

    Returns:
    - instance of SimulationDataConfig class

    Raises:
    - SimulationConfigError: If the data provider type is unsupported or if a requested data type
        cannot be produced from the supported data type.
    """
    _customized_providers: dict[str, IStorage] = {}

    # - quick validation of aux data
    if custom_data and isinstance(custom_data, dict):
        _customized_providers = {}
        for _requested_type, _provider in custom_data.items():
            if not isinstance(_provider, IStorage):
                logger.warning(
                    f"Incorrect data provider type for '{_requested_type}'. Received '{type(_requested_type)}' but must be instance of IStorage class."
                )
                continue

            _customized_providers[_requested_type] = _provider

    # - preprocess trading_session config
    _SESSIONS = {
        "DEFAULT": DEFAULT_DAILY_SESSION,
        "STOCKS": STOCK_DAILY_SESSION,
        "STOCK": STOCK_DAILY_SESSION,
        "CME": CME_FUTURES_DAILY_SESSION,
    }

    _trading_session: dict[str, tuple[int, int]] = {}
    _default_session: tuple[int, int] = DEFAULT_DAILY_SESSION

    match trading_sessions_time:
        case dict():
            # - per-exchange overrides; other exchanges fall back to DEFAULT_DAILY_SESSION
            for k, v in trading_sessions_time.items():
                _trading_session[k] = (
                    _SESSIONS[v.upper()]
                    if isinstance(v, str)
                    else (_timedelta_to_numpy(v[0]), _timedelta_to_numpy(v[1]))
                    if len(v) > 1
                    else DEFAULT_DAILY_SESSION
                )

        case str() | None:
            # - one session for all exchanges — store as the default, per-exchange dict stays empty
            _default_session = _SESSIONS.get(trading_sessions_time or "DEFAULT", DEFAULT_DAILY_SESSION)

        case _:
            raise SimulationConfigError(f"Unknown format for trading session parameter: {trading_sessions_time}")

    return SimulationDataConfig(
        data_storage,
        _customized_providers,
        aux_data_storage,
        prefetch_config=prefetch_config,
        trading_sessions_time=_trading_session,
        default_trading_sessions_time=_default_session,
        emit_at_bar_close=emit_at_bar_close,
    )


_TRANSFERS_LOG_COLUMNS = [
    "transaction_id",
    "from_exchange",
    "to_exchange",
    "currency",
    "amount",
    "status",
    "to_currency",
    "to_amount",
]


def collect_transfers_log(transfer_manager: ITransferManager | None) -> pd.DataFrame | None:
    """Build the transfers-log DataFrame from a transfer manager.

    ``ITransferManager.get_transfers() -> dict[tid, Transfer]`` (default no-op; the
    SimulationTransferManager overrides it). We reproduce the legacy frame shape: one row
    per transfer, ``timestamp`` as the index, the remaining record fields as columns. No
    transfers (incl. the no-op default) -> empty frame with the legacy schema; no manager
    at all -> None.
    """
    if transfer_manager is None:
        return None
    try:
        transfers = list(transfer_manager.get_transfers().values())
        if not transfers:
            return pd.DataFrame(columns=_TRANSFERS_LOG_COLUMNS)
        rows = [
            {
                "timestamp": t.timestamp,
                "transaction_id": t.transaction_id,
                "from_exchange": t.from_exchange,
                "to_exchange": t.to_exchange,
                "currency": t.currency,
                "amount": t.amount,
                "status": str(t.status),
                "to_currency": t.to_currency or t.currency,
                "to_amount": t.to_amount if t.to_amount is not None else t.amount,
            }
            for t in transfers
        ]
        return pd.DataFrame(rows).set_index("timestamp")
    except Exception as e:
        logger.error(f"Failed to get transfers log: {e}")
        return None
