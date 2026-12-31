from typing import Literal

import pandas as pd
from joblib import delayed

from qubx import QubxLogConfig, file_formatter, logger
from qubx.backtester.utils import SetupTypes
from qubx.core.basics import DEFAULT_MAINTENANCE_MARGIN, Instrument
from qubx.core.exceptions import SimulationConfigError, SimulationError
from qubx.core.lookups import lookup
from qubx.core.metrics import TradingSessionResult
from qubx.data.storage import IStorage
from qubx.emitters.inmemory import InMemoryMetricEmitter
from qubx.utils.misc import ProgressParallel, Stopwatch, get_current_user
from qubx.utils.runner.configs import PrefetchConfig
from qubx.utils.time import handle_start_stop, to_timestamp, to_utc_naive

from .data import SIMULATED_DATA_PROVIDERS
from .runner import SimulationRunner
from .utils import (
    ExchangeName_t,
    SimulationDataConfig,
    SimulationSetup,
    StrategiesDecls_t,
    SymbolOrInstrument_t,
    collect_transfers_log,
    find_instruments_and_exchanges,
    recognize_simulation_configuration,
    recognize_simulation_data_config,
)


def simulate(
    strategies: StrategiesDecls_t,
    data: IStorage,
    capital: float | dict[str, float],
    start: str | pd.Timestamp,
    stop: str | pd.Timestamp | None = None,
    custom_data: dict[str, IStorage] | None = None,
    emit_at_bar_close: list[str] | None = None,
    instruments: list[str] | list[Instrument] | dict[ExchangeName_t, list[SymbolOrInstrument_t]] | None = None,
    commissions: str | dict[str, str | None] | None = None,
    exchange: ExchangeName_t | list[ExchangeName_t] | None = None,
    base_currency: str | dict[str, str] = "USDT",
    n_jobs: int = 1,
    silent: bool = False,
    aux_data: IStorage | None = None,
    accurate_stop_orders_execution: bool = False,
    signal_timeframe: str = "1Min",
    enable_funding: bool = False,
    maint_margin_rate: float = DEFAULT_MAINTENANCE_MARGIN,
    debug: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None = "WARNING",
    show_latency_report: bool = False,
    portfolio_log_freq: str = "5Min",
    parallel_backend: Literal["loky", "multiprocessing"] = "multiprocessing",
    enable_inmemory_emitter: bool = False,
    emitter_stats_interval: str = "1h",
    run_separate_instruments: bool = False,
    prefetch_config: PrefetchConfig | None = None,
    data_providers: dict[str, str] | None = None,
    log_file: str | None = None,
    accounts: dict[str, list[str]] | None = None,
) -> list[TradingSessionResult]:
    """
    Backtest utility for trading strategies or signals using historical data.

    Args:
        - strategies (StrategiesDecls_t): Trading strategy or signals configuration.
        - data (IStorage): Historical data storage for simulation.
        - custom_data (dict[str, IStorage]): custom data subscriptions
        - emit_at_bar_close (list[str] | None): names of data whose bars are stamped at their open, e.g.
          ["trade_flow"]: a bar of such a subscription with an interval ('trade_flow(1min)') is emitted whole when it
          closes, as a live feed sends it, and keeps its time at the open. Default: none
        - capital (float): Initial capital for the simulation.
        - instruments (list[SymbolOrInstrument_t] | dict[ExchangeName_t, list[SymbolOrInstrument_t]]): List of trading instruments or a dictionary mapping exchanges to instrument lists.
        - commissions (str): Commission structure for trades.
        - start (str | pd.Timestamp): Start time of the simulation.
        - stop (str | pd.Timestamp | None): End time of the simulation. If None, simulates until the last accessible data.
        - exchange (ExchangeName_t | None): Exchange name if not specified in the instruments list.
        - base_currency (str): Base currency for the simulation, default is "USDT".
        - n_jobs (int): Number of parallel jobs for simulation, default is 1.
        - silent (bool): If True, suppresses output during simulation.
        - aux_data (IStorage | None): Auxiliary data storage (default is None).
        - accurate_stop_orders_execution (bool): If True, enables more accurate stop order execution simulation.
        - signal_timeframe (str): Timeframe for signals, default is "1Min".
        - enable_funding (bool): If True, enables funding rate simulation, default is False.
        - maint_margin_rate (float): Maintenance margin as a fraction of notional for simulated positions (the account's `maint_margin_rate`).
        - debug (Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None): Logging level for debugging.
        - show_latency_report: If True, shows simulator's latency report.
        - portfolio_log_freq (str): Frequency for portfolio logging, default is "5Min".
        - parallel_backend (Literal["loky", "multiprocessing"]): Backend for parallel processing, default is "multiprocessing".
        - enable_inmemory_emitter (bool): If True, attaches an in-memory metric emitter and returns its dataframe in TradingSessionResult.emitter_data.
        - emitter_stats_interval (str): Interval for emitting stats in the in-memory emitter (default: "1h").
        - run_separate_instruments (bool): If True, creates separate simulation setups for each instrument, default is False.
        - prefetch_config (dict[str, Any] | None): Configuration for prefetching auxiliary data, default is None.
        - data_providers (dict[str, str] | None): exchange -> name of its simulated data provider (trading session,
          market specifics), from SIMULATED_DATA_PROVIDERS; an exchange not named gets "crypto"
        - log_file (str | None): Optional path to write simulation logs to a file (in addition to stdout). Defaults to None.
        - accounts (dict[str, list[str]] | None): account -> the markets it trades, its own first, e.g.
          {"BINANCE.UM": ["BINANCE.UM", "BINANCE"]} for a portfolio-margin account trading perps and spot: the spot
          market keeps its own simulated exchange (fees, execution) but books into the BINANCE.UM account — one
          capital pool, capital merged into it. Default: one account per exchange.
    Returns:
        - list[TradingSessionResult]: A list of TradingSessionResult objects containing the results of each simulation setup.
    """

    # - setup logging
    QubxLogConfig.set_log_level(debug.upper() if debug else "WARNING")

    # - we need to reset stopwatch
    Stopwatch().reset()

    # - process instruments:
    _instruments, _exchanges = find_instruments_and_exchanges(instruments or [], exchange)

    # - check we have exchange
    if not _exchanges:
        logger.error(
            _msg
            := "No exchange information provided - you can specify it by exchange parameter or use <yellow>EXCHANGE:SYMBOL</yellow> or <yellow>EXCHANGE:MARKET_TYPE:SYMBOL</yellow> format"
        )
        raise SimulationError(_msg)

    # - recognize provided data
    data_setup = recognize_simulation_data_config(
        data,
        custom_data,
        aux_data,
        prefetch_config,
        emit_at_bar_close=emit_at_bar_close,
        data_providers=data_providers,
    )
    if unknown := sorted(set(data_setup.data_providers.values()) - set(SIMULATED_DATA_PROVIDERS)):
        raise SimulationConfigError(
            f"Unknown simulated data providers {unknown}, known: {sorted(SIMULATED_DATA_PROVIDERS)}"
        )

    # - recognize setup: it can be either a strategy or set of signals
    simulation_setups = recognize_simulation_configuration(
        name="",
        configs=strategies,
        instruments=_instruments,
        exchanges=_exchanges,
        capital=capital,
        basic_currency=base_currency,
        commissions=commissions,
        signal_timeframe=signal_timeframe,
        accurate_stop_orders_execution=accurate_stop_orders_execution,
        run_separate_instruments=run_separate_instruments,
        enable_funding=enable_funding,
        maint_margin_rate=maint_margin_rate,
    )
    if not simulation_setups:
        logger.error(
            _msg
            := "Can't recognize setup - it should be a strategy, a set of signals or list of signals/strategies + tracker !"
        )
        raise SimulationError(_msg)
    if accounts:
        for setup in simulation_setups:
            setup.set_accounts(accounts)

    # - inform about separate instruments mode
    if run_separate_instruments and len(simulation_setups) > 1:
        logger.info(f"Running separate simulations for each instrument. Total simulations: {len(simulation_setups)}")

    # - preprocess start and stop and convert to datetime if necessary
    if stop is None:
        # - check stop time : here we try to backtest till now (may be we need to get max available time from data reader ?)
        stop = to_utc_naive(pd.Timestamp.now(tz="UTC"))

    _start, _stop = handle_start_stop(start, stop, convert=pd.Timestamp)
    assert isinstance(_start, pd.Timestamp) and isinstance(_stop, pd.Timestamp), "Invalid start and stop times"

    # - run simulations
    return _run_setups(
        simulation_setups,
        data_setup,
        _start,
        _stop,
        n_jobs=n_jobs,
        silent=silent,
        show_latency_report=show_latency_report,
        portfolio_log_freq=portfolio_log_freq,
        parallel_backend=parallel_backend,
        enable_inmemory_emitter=enable_inmemory_emitter,
        emitter_stats_interval=emitter_stats_interval,
        log_file=log_file,
    )


def _run_setups(
    strategies_setups: list[SimulationSetup],
    data_setup: SimulationDataConfig,
    start: pd.Timestamp,
    stop: pd.Timestamp,
    n_jobs: int = -1,
    silent: bool = False,
    show_latency_report: bool = False,
    portfolio_log_freq: str = "5Min",
    parallel_backend: Literal["loky", "multiprocessing"] = "multiprocessing",
    enable_inmemory_emitter: bool = False,
    emitter_stats_interval: str = "1h",
    log_file: str | None = None,
) -> list[TradingSessionResult]:
    # loggers don't work well with joblib and multiprocessing in general because they contain
    # open file handlers that cannot be pickled. I found a solution which requires the usage of enqueue=True
    # in the logger configuration and specifying backtest "multiprocessing" instead of the default "loky"
    # for joblib. But it works now.
    # See: https://stackoverflow.com/questions/59433146/multiprocessing-logging-how-to-use-loguru-with-joblib-parallel
    _main_loop_silent = len(strategies_setups) == 1
    n_jobs = 1 if _main_loop_silent else n_jobs

    if n_jobs == 1:
        reports = [
            _run_setup(
                id,
                f"Simulated-{id}",
                setup,
                data_setup,
                start,
                stop,
                silent,
                show_latency_report,
                portfolio_log_freq,
                enable_inmemory_emitter,
                emitter_stats_interval,
                log_file=log_file,
            )
            for id, setup in enumerate(strategies_setups)
        ]
    else:
        reports = ProgressParallel(
            n_jobs=n_jobs, total=len(strategies_setups), silent=_main_loop_silent, backend=parallel_backend
        )(
            delayed(_run_setup)(
                id,
                f"Simulated-{id}",
                setup,
                data_setup,
                start,
                stop,
                silent,
                show_latency_report,
                portfolio_log_freq,
                enable_inmemory_emitter,
                emitter_stats_interval,
                close_data_readers=True,
                log_file=log_file,
            )
            for id, setup in enumerate(strategies_setups)
        )

    # Filter out None results and log warnings for failed simulations
    successful_reports = []
    for i, report in enumerate(reports):
        if report is None:
            logger.warning(f"Simulation setup {i} failed - skipping from results")
        else:
            successful_reports.append(report)

    return successful_reports


def _run_setup(
    setup_id: int,
    account_id: str,
    setup: SimulationSetup,
    data_setup: SimulationDataConfig,
    start: pd.Timestamp,
    stop: pd.Timestamp,
    silent: bool,
    show_latency_report: bool,
    portfolio_log_freq: str,
    enable_inmemory_emitter: bool = False,
    emitter_stats_interval: str = "1h",
    close_data_readers: bool = False,
    log_file: str | None = None,
) -> TradingSessionResult | None:
    try:
        emitter = None
        emitter_data = None
        if enable_inmemory_emitter:
            emitter = InMemoryMetricEmitter(stats_interval=emitter_stats_interval)

        # Adjust the start date for the simulation to the onboard date of the instrument with the minimum onboard date.
        # TODO: this can be removed once we add some artificial data stream to move the simulation
        if setup.setup_type in [SetupTypes.SIGNAL, SetupTypes.SIGNAL_AND_TRACKER]:
            # - a relisted symbol has data from its first listing on
            listed_dates = [
                to_utc_naive(to_timestamp(listing.listed_at))
                for instrument in setup.instruments
                for listing in lookup.find_listings(instrument.exchange, instrument.symbol, instrument.market_type)
                or [instrument]
                if listing.listed_at is not None
            ]
            if listed_dates:
                start = max(start, min(listed_dates))

        runner = SimulationRunner(
            setup=setup,
            data_config=data_setup,
            start=start,
            stop=stop,
            account_id=account_id,
            portfolio_log_freq=portfolio_log_freq,
            emitter=emitter,
        )

        # - we want to see simulate time in log messages
        QubxLogConfig.bind_time_provider(runner.ctx)
        QubxLogConfig.setup_logger(level=QubxLogConfig.get_log_level())

        # - add file sink after setup_logger (which removes all existing sinks and re-adds stdout)
        _log_sink_id = None
        if log_file:
            _log_sink_id = logger.add(
                log_file,
                format=file_formatter,
                colorize=False,
                level=QubxLogConfig.get_log_level(),
                enqueue=True,
                rotation="100 MB",
            )

        runner.run(silent=silent, close_data_readers=close_data_readers)

        # - remove file sink if it was added (stdout sink remains untouched)
        if _log_sink_id is not None:
            logger.remove(_log_sink_id)

        # - unbind simulation time provider
        QubxLogConfig.bind_time_provider(None)

        # - service latency report
        if show_latency_report:
            runner.print_latency_report()

        # Convert commissions to the expected type for TradingSessionResult
        commissions_for_result = setup.commissions
        if isinstance(commissions_for_result, dict):
            # Filter out None values to match TradingSessionResult expected type
            commissions_for_result = {k: v for k, v in commissions_for_result.items() if v is not None}

        if enable_inmemory_emitter and emitter is not None:
            emitter_data = emitter.get_dataframe()

        # - get transfers log: runner.py wires a SimulationTransferManager by default, so a
        #   backtest that executes inter-exchange transfers has a log to collect. The manager
        #   exposes get_transfers() (no get_transfers_dataframe()); collect_transfers_log
        #   builds the frame from it, returning an empty frame when no transfers ran.
        transfer_manager = getattr(runner.ctx, "_transfer_manager", None)
        transfers_log = collect_transfers_log(transfer_manager)

        return TradingSessionResult(
            setup_id,
            setup.name,
            start,
            stop,
            setup.exchanges,
            setup.instruments,
            capital=setup.capital,
            base_currency=setup.base_currency,
            commissions=commissions_for_result,
            portfolio_log=runner.logs_writer.get_portfolio(as_plain_dataframe=True),
            executions_log=runner.logs_writer.get_executions(),
            signals_log=runner.logs_writer.get_signals(),
            targets_log=runner.logs_writer.get_targets(),
            strategy_class=runner.strategy_class,
            parameters=runner.strategy_params,
            is_simulation=True,
            author=get_current_user(),
            emitter_data=emitter_data,
            transfers_log=transfers_log,
        )
    except Exception as e:
        import traceback

        logger.error(f"Simulation setup {setup_id} failed with error: {e}")
        logger.opt(colors=False).error(traceback.format_exc())
        return None
