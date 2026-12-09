import asyncio
import os
import shutil
import socket
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from threading import Thread

from qubx import QubxLogConfig, file_formatter, logger
from qubx.backtester.connector import SimulatedConnector
from qubx.backtester.optimization import variate
from qubx.backtester.runner import SimulationRunner
from qubx.backtester.simulator import simulate
from qubx.backtester.transfers import SimulationTransferManager
from qubx.backtester.utils import (
    SetupTypes,
    SimulationConfigError,
    SimulationSetup,
    recognize_simulation_data_config,
)
from qubx.config import settings as qubx_settings
from qubx.connectors.plugin import BuildContext, ConnectorBuildContext
from qubx.connectors.registry import ConnectorRegistry
from qubx.core.account_manager import AccountManager, AccountManagerConfig, SimulatedAccountManager
from qubx.core.basics import (
    DEFAULT_MAINTENANCE_MARGIN,
    Balance,
    CtrlChannel,
    Instrument,
    LiveTimeProvider,
    Position,
    RestoredState,
    TransactionCostsCalculator,
)
from qubx.core.connector import IConnector
from qubx.core.context import StrategyContext
from qubx.core.events import AccountMessage
from qubx.core.exceptions import QueueTimeout, WarmupValidationError
from qubx.core.helpers import BasicScheduler
from qubx.core.initializer import BasicStrategyInitializer
from qubx.core.interfaces import (
    IStrategyContext,
    ITimeProvider,
)
from qubx.core.loggers import StrategyLogging
from qubx.core.lookups import lookup, register_accounts
from qubx.core.mixins.utils import canonical_exchange
from qubx.data.cache import CachedStorage, MemoryCache
from qubx.data.storages.stub import NoConfiguredStorage
from qubx.health import BaseHealthMonitor
from qubx.loggers import create_logs_writer
from qubx.rate_limiting.manager import RateLimitManager
from qubx.restarts.time_finders import TimeFinder
from qubx.restorers import create_state_restorer
from qubx.utils.misc import class_import, green, install_uvloop, makedirs, red
from qubx.utils.results import SimulationResultsSaver, normalize_tags
from qubx.utils.runner.configs import (
    ExchangeConfig,
    LiveConfig,
    LoggingConfig,
    PrefetchConfig,
    RestorerConfig,
    StorageConfig,
    StrategyConfig,
    WarmupConfig,
    load_strategy_config_from_yaml,
    resolve_aux_config,
)
from qubx.utils.runner.factory import (
    construct_multi_storage,
    construct_storage,
    create_data_type_storages,
    create_exporters,
    create_metric_emitters,
    create_notifiers,
    create_state_persistence,
)
from qubx.utils.s3 import S3Client, is_account_uri, is_cloud_path
from qubx.utils.throttler import InstrumentThrottler
from qubx.utils.time import convert_seconds_to_str, to_timedelta, to_timestamp

from .accounts import AccountConfigurationManager


def _inject_warmup_rate_limiters(warmup: WarmupConfig | None, rate_limiters: dict | None) -> None:
    """
    Inject rate limiters into warmup storage configs.

    Mirrors the aux_configs injection done in ``create_strategy_context`` — without this,
    warmup data fetches (e.g. via ``CcxtStorage``) bypass the per-exchange rate limiter
    and can be rate-limited by the exchange with no retry, producing empty bars and
    corrupting downstream indicators (see xLydianSoftware/Qubx#264).

    Args:
        warmup: Warmup config. If None or no rate_limiters, this is a no-op.
        rate_limiters: Dict of rate limiters keyed by exchange name (from ``RateLimitManager``).
    """
    if warmup is None or not rate_limiters:
        return
    warmup.data.args["rate_limiters"] = rate_limiters
    for typed_cfg in warmup.custom_data or []:
        for sc in typed_cfg.storages:
            sc.args["rate_limiters"] = rate_limiters


def _cleanup_event_loop(loop: asyncio.AbstractEventLoop | None) -> None:
    """
    Cleanup the shared event loop.

    Args:
        loop: The event loop to cleanup. If None, does nothing.
    """
    if loop is None:
        return

    try:
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
            logger.debug("Shared event loop stopped")
    except Exception as e:
        logger.warning(f"Failed to cleanup event loop: {e}")


def run_strategy_yaml(
    config_file: Path,
    account_file: Path | None = None,
    paper: bool = False,
    restore: bool = False,
    blocking: bool = False,
    no_color: bool = False,
    no_emission: bool = False,
    no_notifiers: bool = False,
    no_exporters: bool = False,
    config_overrides: Path | None = None,
) -> IStrategyContext:
    """
    Run the strategy with the given configuration file.

    Args:
        config_file (Path): The path to the configuration file.
        account_file (Path, optional): The path to the account configuration file. Defaults to None.
        paper (bool, optional): Whether to run in paper trading mode. Defaults to False.
        no_color (bool, optional): Whether to disable colored logging. Defaults to False.
    """
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    if account_file is not None and not account_file.exists():
        raise FileNotFoundError(f"Account configuration file not found: {account_file}")

    # Built-in connectors (ccxt/tardis) are discovered via entry points (group
    # qubx.exchange_plugins); load_plugins handles @storage/@reader + config-listed modules.
    from qubx.plugins import load_plugins  # noqa: I001

    acc_manager = AccountConfigurationManager(account_file, config_file.parent, search_qubx_dir=True)
    stg_config = load_strategy_config_from_yaml(config_file, overrides_path=config_overrides)

    # Load plugins from configuration
    load_plugins(stg_config.plugins)

    return run_strategy(
        stg_config,
        acc_manager,
        paper=paper,
        restore=restore,
        blocking=blocking,
        no_color=no_color,
        no_emission=no_emission,
        no_notifiers=no_notifiers,
        no_exporters=no_exporters,
    )


def run_strategy_yaml_in_jupyter(
    config_file: Path,
    account_file: Path | None = None,
    paper: bool = False,
    restore: bool = False,
    no_emission: bool = False,
    no_notifiers: bool = False,
    no_exporters: bool = False,
) -> None:
    """
    Run a strategy in a Jupyter notebook.

    Args:
        config_file: Path to the strategy configuration file
        account_file: Path to the account configuration file
        paper: Whether to run in paper trading mode
        restore: Whether to restore the strategy state
    """
    if not config_file.exists():
        logger.error(f"Configuration file not found: {config_file}")
        return
    try:
        import nest_asyncio

        nest_asyncio.apply()
    except ImportError:
        logger.error("Can't find <r>nest_asyncio</r> module - try to install it first")
        return

    try:
        from jupyter_console.app import ZMQTerminalIPythonApp
    except ImportError:
        logger.error(
            "Can't find <r>ZMQTerminalIPythonApp</r> module - try to install <g>jupyter-console</g> package first"
        )
        return

    class TerminalRunner(ZMQTerminalIPythonApp):
        def __init__(self, **kwargs) -> None:
            self.init_code = kwargs.pop("init_code")
            super().__init__(**kwargs)

        def init_banner(self):
            pass

        def initialize(self, argv=None):
            super().initialize(argv=[])
            self.shell.run_cell(self.init_code)

    _base = Path(__file__).parent.absolute()
    with open(_base / "_jupyter_runner.pyt", "r") as f:
        content = f.read()

    content_with_values = content.format_map(
        {
            "config_file": config_file,
            "account_file": account_file,
            "paper": paper,
            "restore": restore,
            "no_emission": no_emission,
            "no_notifiers": no_notifiers,
            "no_exporters": no_exporters,
        }
    )
    logger.info("Running in Jupyter console")
    TerminalRunner.launch_instance(init_code=content_with_values)


def run_strategy(
    config: StrategyConfig,
    account_manager: AccountConfigurationManager,
    paper: bool = False,
    restore: bool = False,
    blocking: bool = False,
    no_color: bool = False,
    no_emission: bool = False,
    no_notifiers: bool = False,
    no_exporters: bool = False,
) -> IStrategyContext:
    """
    Run a strategy with the given configuration.

    Args:
        config (StrategyConfig): The configuration of the strategy.
        account_manager (AccountManager): The account manager to use.
        paper (bool, optional): Whether to run in paper trading mode. Defaults to False.
        blocking (bool, optional): Whether to block the main thread. Defaults to False.
        no_color (bool, optional): Whether to disable colored logging. Defaults to False.

    Returns:
        IStrategyContext: The strategy context.
    """
    # Validate that live configuration exists
    if not config.live:
        raise ValueError("Live configuration is required for strategy execution")

    # Install uvloop and create shared event loop
    install_uvloop()
    loop = asyncio.new_event_loop()
    loop_thread = Thread(target=loop.run_forever, daemon=True, name="SharedEventLoop")
    loop_thread.start()
    logger.debug("Shared event loop started in background thread")

    register_accounts(account_manager)

    _live_time_provider = LiveTimeProvider()
    QubxLogConfig.bind_time_provider(_live_time_provider)
    QubxLogConfig.setup_logger(level=QubxLogConfig.get_log_level(), colorize=not no_color)

    # Start control server early so liveness probe works during init/warmup
    _control_server = None
    _health_ctx_ref: list[IStrategyContext | None] = [None]  # mutable ref for closure
    _control_port = qubx_settings.control_port or qubx_settings.health_port

    if _control_port:
        from qubx.control import ControlServer

        def _ready_check() -> bool:
            c = _health_ctx_ref[0]
            return c is not None and c._strategy_state.is_on_warmup_finished_called

        _control_server = ControlServer(_control_port, ready_check=_ready_check)
        _control_server.start()

    # Resolve strategy identity once — BOT_ID takes precedence over config name.
    # This identity is used for state restoration, logging, metric emission, and persistence.
    stg_name = qubx_settings.bot_id or _get_strategy_name(config)

    # Restore state if configured
    restored_state = (
        _restore_state(
            restorer_config=config.live.warmup.restorer if config.live.warmup else None,
            logging_config=config.live.logging if config.live.logging else None,
            strategy_name=stg_name,
        )
        if restore
        else None
    )

    # Resolve aux config with live section override (needed for both warmup and live context)
    aux_configs = resolve_aux_config(config.aux, getattr(config.live, "aux", None))

    # Create the strategy context
    ctx = create_strategy_context(
        config=config,
        account_manager=account_manager,
        paper=paper,
        restored_state=restored_state,
        stg_name=stg_name,
        no_color=no_color,
        aux_configs=aux_configs,
        loop=loop,
        no_emission=no_emission,
        no_notifiers=no_notifiers,
        no_exporters=no_exporters,
    )
    _health_ctx_ref[0] = ctx  # expose to control server ready_check

    if _control_server:
        _control_server.attach_context(ctx)

    try:
        _run_warmup(
            ctx=ctx,
            restored_state=restored_state,
            exchanges=config.live.exchanges,
            warmup=config.live.warmup,
            prefetch_config=config.live.prefetch,
            live_time_provider=_live_time_provider,
            account_manager=account_manager,
            enable_funding=config.live.warmup.enable_funding if config.live.warmup else False,
            maint_margin_rate=config.live.account_manager.maint_margin_rate,
            aux_configs=aux_configs,
        )
    except KeyboardInterrupt:
        logger.info("Warmup interrupted by user")
        _cleanup_event_loop(loop)
        return ctx
    except Exception as e:
        logger.error(f"Warmup failed: {e}")
        _cleanup_event_loop(loop)
        raise e

    _apply_base_live_subscription(ctx)

    # Start the strategy context
    if blocking:
        try:
            ctx.start(blocking=True)
        except KeyboardInterrupt:
            logger.info("Stopped by user")
        finally:
            ctx.stop()
            if _control_server:
                _control_server.stop()
            _cleanup_event_loop(loop)
    else:
        ctx.start()

    return ctx


def _infer_restorer_from_logger(logging_config: LoggingConfig, strategy_name: str) -> RestorerConfig | None:
    """Infer a matching state restorer config from the logger config."""
    logger_type = logging_config.logger
    args = logging_config.args

    if logger_type == "PostgresLogsWriter":
        return RestorerConfig(
            type="PostgresStateRestorer",
            parameters={
                "strategy_name": strategy_name,
                "postgres_uri": args.get("postgres_uri", "postgresql://localhost:5432/qubx_logs"),
                "table_prefix": args.get("table_prefix", "qubx_logs"),
            },
        )
    elif logger_type == "CsvFileLogsWriter":
        return RestorerConfig(
            type="CsvStateRestorer",
            parameters={
                "strategy_name": strategy_name,
                "base_dir": args.get("log_folder", "logs"),
            },
        )

    return None


def _restore_state(
    restorer_config: RestorerConfig | None,
    logging_config: LoggingConfig | None = None,
    strategy_name: str = "",
) -> RestoredState | None:
    if restorer_config is None and logging_config is not None:
        restorer_config = _infer_restorer_from_logger(logging_config, strategy_name)

    if restorer_config is None:
        restorer_config = RestorerConfig(type="CsvStateRestorer", parameters={"base_dir": "logs"})

    state_restorer = create_state_restorer(
        restorer_config.type,
        restorer_config.parameters,
    )

    state = state_restorer.restore_state()
    logger.info(
        f"<yellow>Restored state with {len(state.positions)} positions "
        f"and {sum(len(s) for s in state.instrument_to_signal_positions.values())} signals</yellow>"
    )
    logger.info("<yellow> - Positions:</yellow>")
    for position in state.positions.values():
        logger.info(f"<yellow>   - {position}</yellow>")
    return state


def create_strategy_context(
    config: StrategyConfig,
    account_manager: AccountConfigurationManager,
    paper: bool,
    restored_state: RestoredState | None,
    stg_name: str,
    no_color: bool = False,
    aux_configs: list[StorageConfig] | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    no_emission: bool = False,
    no_notifiers: bool = False,
    no_exporters: bool = False,
) -> IStrategyContext:
    """
    Create a strategy context from the given configuration.

    Args:
        stg_name: Strategy identity — BOT_ID when running on the platform,
                  otherwise derived from the config name. Resolved once by the
                  caller and used consistently for logging, metrics, state
                  persistence, and state restoration.
    """
    # Validate that live configuration exists
    if not config.live:
        raise ValueError("Live configuration is required for strategy execution")

    # --- Platform identity from unified settings ---
    _bot_id = qubx_settings.bot_id
    _run_mode = "paper" if paper else "live"

    # Generate run_id once to be shared between logging and metric emissions
    run_id = f"{socket.gethostname()}-{str(int(time.time() * 10**9))}"

    if isinstance(config.strategy, list):
        _strategy_class = reduce(lambda x, y: x + y, [class_import(x) for x in config.strategy])
    elif isinstance(config.strategy, str):
        _strategy_class = class_import(config.strategy)
    else:
        _strategy_class = config.strategy

    _logging = _setup_strategy_logging(stg_name, config.live.logging, run_id)
    _instance_id = qubx_settings.instance_id or socket.gethostname()
    _platform_tags: dict[str, str] = {}
    if _bot_id:
        _platform_tags["bot_id"] = _bot_id
    _platform_tags["instance_id"] = _instance_id

    # Bind platform identity to all log messages
    QubxLogConfig.bind_platform_identity(_bot_id, _instance_id)

    # Create metric emitters with run_id as a tag
    if no_emission:
        logger.info("Metric emission disabled via CLI flag")
        _metric_emitter = None
    else:
        _metric_emitter = (
            create_metric_emitters(config.live.emission, stg_name, run_id, extra_tags=_platform_tags)
            if config.live.emission
            else None
        )

    # Create lifecycle notifiers
    if no_notifiers:
        logger.info("Lifecycle notifiers disabled via CLI flag")
        _notifier = None
    else:
        _notifier = create_notifiers(config.live.notifiers, stg_name) if config.live.notifiers else None

    # Create strategy initializer
    _initializer = BasicStrategyInitializer()

    _time = LiveTimeProvider()
    _chan = CtrlChannel("databus", sentinel=(None, None, None, None))
    _sched = BasicScheduler(_chan, lambda: _time.time().item())

    # Create health metrics monitor with emitter
    _health_monitor = BaseHealthMonitor(
        _time, emitter=_metric_emitter, channel=_chan, **config.live.health.model_dump()
    )

    # Rate limiting (backend, IP discovery, per-exchange limiters)
    _rl_manager = RateLimitManager(config.live.rate_limiting, loop)

    _exchange_to_tcc: dict[str, TransactionCostsCalculator] = {}
    _exchange_to_data_provider = {}
    _connectors: dict[str, IConnector] = {}
    _base_currencies: dict[str, str] = {}
    # - account -> the markets it trades, for accounts trading more than their own
    _account_markets: dict[str, tuple[str, ...]] = {}
    _ignore_assets: dict[str, tuple[str, ...]] = {}
    _instruments = []

    for venue_name, exchange_config in config.live.exchanges.items():
        # Canonicalize ONCE at the config boundary: BINANCE.PM is a portfolio-margin
        # account trading BINANCE.UM instruments, so every framework-facing dict
        # (connectors/tcc/base currencies -> AM states) is keyed by the canonical
        # (instrument-universe) exchange the instruments carry. The configured venue
        # name survives only for credentials/settings lookups and venue plumbing.
        exchange_name = canonical_exchange(venue_name)
        if exchange_name in _connectors:
            raise ValueError(
                f"Exchange {venue_name} maps to canonical exchange {exchange_name}, "
                "which is already configured — configure only one of them"
            )
        try:
            # scopes account pools to this account; data-only venues have no entry and fall back
            # to a per-process scope id rather than sharing one bucket across unrelated accounts
            _venue_api_key = account_manager.get_exchange_credentials(venue_name).api_key
        except KeyError:
            _venue_api_key = None
        rate_limiter = _rl_manager.get_or_create(venue_name, exchange_config.connector, api_key=_venue_api_key)
        _commissions = exchange_config.paper.commissions if paper and exchange_config.paper else None
        _exchange_to_tcc[exchange_name] = (tcc := _create_tcc(exchange_name, venue_name, account_manager, _commissions))
        markets = _account_markets_of(venue_name, exchange_name, exchange_config)
        ignore_assets = _ignore_assets_of(venue_name, exchange_config, markets)
        if ignore_assets:
            _ignore_assets[exchange_name] = ignore_assets
        if len(markets) > 1:
            # - one venue account trading several markets: one AccountState; each market keeps its fees
            _account_markets[exchange_name] = markets
            for market in markets[1:]:
                _exchange_to_tcc[market] = _create_tcc(market, venue_name, account_manager, _commissions)
        # Both paper and live use a REAL market-data provider (live quotes/OHLC); only paper's
        # *execution* is simulated. The data provider may come from a different source than the
        # connector (e.g. an xdata data service + a venue connector) — it is resolved by the
        # optional ``data_provider`` field, which defaults to ``connector``.
        _base_ctx = BuildContext(
            exchange_name=venue_name,
            time_provider=_time,
            channel=_chan,
            credentials=account_manager,
            health_monitor=_health_monitor,
            loop=loop,
            rate_limiter=rate_limiter,
            params=dict(exchange_config.params),
        )
        _dp_name = (exchange_config.data_provider or exchange_config.connector).lower()
        _data_provider = ConnectorRegistry.get_data_provider(_dp_name, _base_ctx)
        _exchange_to_data_provider[exchange_name] = _data_provider
        # Per-exchange connector: paper wraps the OME in a SimulatedConnector (synchronous
        # execution); live builds the real connector. Everything downstream is identical.
        if paper:
            _connectors[exchange_name] = _create_paper_connector(
                exchange_name, time_provider=_time, channel=_chan, tcc=tcc
            )
            # - each further market simulates its own execution and fees, booked into the account
            for market in markets[1:]:
                _connectors[market] = _create_paper_connector(
                    market, time_provider=_time, channel=_chan, tcc=_exchange_to_tcc[market]
                )
        else:
            if _rl_manager.is_enabled and rate_limiter is None:
                logger.warning(
                    f"[{venue_name}] connector '{exchange_config.connector}' declares no rate limits — "
                    "venue calls are unthrottled (add rate_limits() to the plugin)."
                )
            _conn_ctx = ConnectorBuildContext(
                **vars(_base_ctx),
                data_provider=_data_provider,
                markets=markets,
                ignore_assets=ignore_assets,
            )
            _connectors[exchange_name] = ConnectorRegistry.get_connector(exchange_config.connector.lower(), _conn_ctx)
        _instruments.extend(_create_instruments_for_exchange(exchange_name, exchange_config))
        _base_currencies[exchange_name] = _resolve_base_currency(
            venue_name, exchange_config, config.live, account_manager
        )

    # Use provided aux_configs or resolve if not provided (for backwards compatibility)
    if aux_configs is None:
        aux_configs = resolve_aux_config(config.aux, getattr(config.live, "aux", None))

    # Inject rate limiters into aux storage args (for CcxtStorage, LighterStorage, etc.)
    if _rl_manager.rate_limiters and aux_configs:
        for sc in aux_configs:
            sc.args["rate_limiters"] = _rl_manager.rate_limiters

    # - create aux storage from config
    _aux_storage = construct_multi_storage(aux_configs)

    # - construct CachedStorage(CachedReader) here instead of CachedPrefetchReader.
    if _aux_storage is not None and config.live.prefetch:
        prefetch_config = config.live.prefetch
        if prefetch_config.enabled:
            _aux_storage = CachedStorage(
                _aux_storage,
                prefetch_period=prefetch_config.prefetch_period,
                cache_factory=lambda: MemoryCache(max_size_mb=prefetch_config.cache_size_mb),
            )

    # - when no any aux storage is configured let's use empty one
    # - we don't raise an exception here because some strategies may not require aux data
    # - but if strategy asks for aux data it would rise an error with a clear message about missing aux storage configuration
    if _aux_storage is None:
        _aux_storage = NoConfiguredStorage(
            f"Strategy {config.name or ''} is trying to access aux data bit no auxiliary storage configured for live mode"
        )

    # - central account manager: paper uses SimulatedAccountManager (synchronous execution, no ticks).
    #   NB: the `account_manager` function param is the credentials manager — keep them distinct (`_am`).
    _configured = {canonical_exchange(venue) for venue in config.live.exchanges}
    if clash := {m for markets in _account_markets.values() for m in markets[1:]} & _configured:
        raise ValueError(f"market(s) {sorted(clash)} are traded on another account and also configured on their own")
    _am_cls = SimulatedAccountManager if paper else AccountManager
    _am = _am_cls(
        connectors=_connectors,
        base_currencies=_base_currencies,
        time=_time,
        cfg=AccountManagerConfig(**config.live.account_manager.model_dump()),
        account_id=stg_name,
        tcc=_exchange_to_tcc,
        default_instrument_leverage=config.live.default_instrument_leverage,
        account_markets=_account_markets,
        ignore_assets=_ignore_assets,
        read_only=config.live.read_only,
    )
    # Paper seeds the configured initial capital per exchange (no venue to query); live seeds
    # nothing here — balances/positions come from the venue snapshot. Restored state (positions
    # + balances persisted across restarts) is injected into the AM for both modes.
    if paper:
        for venue_name, exchange_config in config.live.exchanges.items():
            _capital = exchange_config.paper.capital if exchange_config.paper else None
            _seed_paper_capital(_am, canonical_exchange(venue_name), venue_name, account_manager, _capital)
    if restored_state is not None:
        _inject_restored_state(_am, restored_state)

    _initializer = BasicStrategyInitializer(simulation=next(iter(_exchange_to_data_provider.values())).is_simulation)

    # paper twins rehearse transfers against simulated balances; a strategy's on_init may override (its responsibility)
    if paper:
        _initializer.set_transfer_manager(SimulationTransferManager(_am, _time))

    # Create exporters if configured
    if no_exporters:
        logger.info("Trade exporters disabled via CLI flag")
        _exporter = None
    else:
        _exporter = create_exporters(config.live.exporters, stg_name, _am) if config.live.exporters else None

    # Create data throttler from config
    _data_throttler = _create_data_throttler(config.live.throttling) if config.live.throttling else None

    # Create state persistence if configured
    _state_persistence = create_state_persistence(config.live.state, stg_name)
    _state_snapshot_interval = config.live.state.snapshot_interval if config.live.state else None

    _rate_limiting_config = config.live.rate_limiting

    logger.info(f"- Strategy: <blue>{stg_name}</blue>\n- Mode: {_run_mode}\n- Parameters: {config.parameters}")

    ctx = StrategyContext(
        strategy=_strategy_class,  # type: ignore
        connectors=_connectors,
        data_providers=list(_exchange_to_data_provider.values()),
        account_manager=_am,
        scheduler=_sched,
        channel=_chan,
        time_provider=_time,
        instruments=_instruments,
        logging=_logging,
        config=config.parameters,
        aux_data_storage=_aux_storage,
        exporter=_exporter,
        emitter=_metric_emitter,
        notifier=_notifier,
        initializer=_initializer,
        strategy_name=stg_name,
        health_monitor=_health_monitor,
        restored_state=restored_state,
        data_throttler=_data_throttler,
        state_persistence=_state_persistence,
        state_snapshot_interval=_state_snapshot_interval,
        rate_limiting_config=_rate_limiting_config,
        market_cache_config=config.live.market_cache,
        event_loop=loop,
        read_only=config.live.read_only,
        fit_executor=config.live.fit_executor,
        fit_soft_deadline_s=config.live.fit_soft_deadline_s,
    )

    # Set context for metric emitters to enable is_live tag and time access
    if _metric_emitter is not None:
        _metric_emitter.set_context(ctx)

    # Register rate limiters from manager on context (for metrics emission)
    ctx._rate_limiters = _rl_manager.rate_limiters
    ctx._rl_manager = _rl_manager  # prevent GC

    return ctx


def _get_strategy_name(cfg: StrategyConfig) -> str:
    if cfg.name is not None:
        return cfg.name
    if isinstance(cfg.strategy, list):
        return "_".join(map(lambda x: x.split(".")[-1], cfg.strategy))
    elif isinstance(cfg.strategy, str):
        return cfg.strategy.split(".")[-1]
    else:
        return cfg.strategy.__class__.__name__


def _setup_strategy_logging(
    stg_name: str,
    log_config: LoggingConfig,
    run_id: str,
) -> StrategyLogging:
    if not hasattr(log_config, "args") or not isinstance(log_config.args, dict):
        log_config.args = {}
    log_id = time.strftime("%Y%m%d%H%M%S", time.gmtime())
    log_folder = log_config.args.get("log_folder", "logs")
    run_folder = f"{log_folder}/run_{log_id}"
    logger.add(
        f"{run_folder}/strategy/{stg_name}_{{time}}.log",
        format=file_formatter,
        rotation="100 MB",
        colorize=False,
        # - same gate as the stdout sink: a bare level= drops every QUBX_DEBUG_AREAS line,
        #   so area DEBUG reached the console but never the persisted run log.
        level=QubxLogConfig.sink_level(),
        filter=QubxLogConfig.area_filter(),
    )

    _log_writer_name = log_config.logger

    logger.debug(f"Setup <g>{_log_writer_name}</g> logger...")

    override_params = {
        "account_id": "account",
        "strategy_id": stg_name,
        "run_id": run_id,
        "log_folder": run_folder,
    }
    _log_writer_params = {**override_params, **log_config.args}

    _log_writer = create_logs_writer(_log_writer_name, _log_writer_params)
    stg_logging = StrategyLogging(
        logs_writer=_log_writer,
        positions_log_freq=log_config.position_interval,
        portfolio_log_freq=log_config.portfolio_interval,
        heartbeat_freq=log_config.heartbeat_interval,
        positions_log_on_change=log_config.position_log_on_change,
    )
    return stg_logging


def _create_tcc(
    exchange_name: str,
    venue_name: str,
    account_manager: AccountConfigurationManager,
    commissions: str | None = None,
) -> TransactionCostsCalculator:
    # Settings (commission tier) live under the configured venue name (e.g. BINANCE.PM);
    # the fee schedule is looked up by the canonical exchange whose instruments are traded.
    # - a tier passed in (the config's paper block) wins over the accounts file
    if commissions is None:
        commissions = account_manager.get_exchange_settings(venue_name).commissions
    tcc = lookup.find_fees(exchange_name, commissions)
    assert tcc is not None, f"Can't find fees calculator for {exchange_name} exchange"
    return tcc


def _account_markets_of(venue_name: str, account: str, exchange_config: ExchangeConfig) -> tuple[str, ...]:
    """The markets an account trades, its own first: ``ExchangeConfig.markets``, checked against
    what the venue allows (``ExchangePlugin.extra_markets``), else only its own."""
    if not exchange_config.markets:
        return (account,)
    markets = tuple(dict.fromkeys(m.upper() for m in exchange_config.markets))
    if account not in markets:
        raise ValueError(f"{venue_name}: markets {list(markets)} must include the account's own market {account}")
    extra = tuple(m for m in markets if m != account)
    allowed = ConnectorRegistry.get_plugin(exchange_config.connector).extra_markets(venue_name)
    if refused := [m for m in extra if m not in allowed]:
        raise ValueError(f"{venue_name}: cannot trade {refused} (allowed besides {account}: {list(allowed) or 'none'})")
    return (account, *extra)


def _ignore_assets_of(venue_name: str, exchange_config: ExchangeConfig, markets: tuple[str, ...]) -> tuple[str, ...]:
    """``ExchangeConfig.ignore_assets``, upper-cased: coins of an account's further (spot) markets, so only an
    account that trades one may set it."""
    if not exchange_config.ignore_assets:
        return ()
    if len(markets) < 2:
        raise ValueError(f"{venue_name}: ignore_assets needs an account that also trades a spot market (markets)")
    return tuple(dict.fromkeys(a.upper() for a in exchange_config.ignore_assets))


def _resolve_base_currency(
    exchange_name: str,
    exchange_config: ExchangeConfig,
    live_config: LiveConfig,
    account_manager: AccountConfigurationManager,
) -> str:
    # Resolve base_currency with priority: per-exchange YAML > global YAML > accounts.toml
    if exchange_config.base_currency is not None:
        return exchange_config.base_currency
    if live_config.base_currency is not None:
        return live_config.base_currency
    return account_manager.get_exchange_settings(exchange_name).base_currency


def _create_paper_connector(
    exchange_name: str,
    time_provider: ITimeProvider,
    channel: CtrlChannel,
    tcc: TransactionCostsCalculator,
) -> IConnector:
    """Build a paper-trading connector: a SimulatedConnector wrapping the OME-backed exchange.

    Execution is simulated synchronously (no event loop), while market data still comes from
    the real CcxtDataProvider built alongside it.
    """
    return SimulatedConnector(
        channel=channel,
        exchange_name=exchange_name,
        time_provider=time_provider,
        tcc=tcc,
    )


def _inject_restored_state(account_manager: AccountManager, restored_state: RestoredState) -> None:
    """Seed the central AccountManager's per-exchange state from restored state.

    RestoredState carries persisted positions and balances (no open orders — the venue
    snapshot reconciles those live). Positions keep the persisted accounting fields
    (commissions, r_pnl, cumulative_funding, funding history). Records for exchanges
    the AM doesn't manage are skipped (seed_* returns False).
    """
    for position in restored_state.positions.values():
        account_manager.seed_position(position)
    for balance in restored_state.balances:
        account_manager.seed_balance(balance.exchange, balance)


def _seed_paper_capital(
    account_manager: SimulatedAccountManager,
    exchange_name: str,
    venue_name: str,
    credentials_manager: AccountConfigurationManager,
    capital: float | None = None,
) -> None:
    """
    Seed the per-exchange account state with the paper starting capital.

    ``capital`` (the config's paper block) wins; without it the accounts file's
    ``initial_capital`` is used. The base currency comes from the AM's state — already
    resolved from config at construction — so seeding can't drift from the AM's own
    base-currency view. ``exchange_name`` is the canonical AM state key; ``venue_name``
    is the configured name the accounts-file settings live under.
    """
    base_currency = account_manager.get_base_currency(exchange_name)
    if capital is None:
        capital = credentials_manager.get_exchange_settings(venue_name).initial_capital
    account_manager.seed_balance(
        exchange_name,
        Balance(exchange=exchange_name, currency=base_currency, total=capital, free=capital, locked=0.0),
    )


def _create_instruments_for_exchange(exchange_name: str, exchange_config: ExchangeConfig) -> list[Instrument]:
    exchange_name = canonical_exchange(exchange_name)
    symbols = exchange_config.universe
    instruments = []
    for symbol in symbols:
        _e, _mt, _s = Instrument.parse_notation(symbol)
        # - use exchange from notation if provided, otherwise use section exchange
        _exch = _e.upper() if _e else exchange_name
        instr = lookup.find_symbol(_exch, _s.upper(), market_type=_mt)
        if instr is not None:
            instruments.append(instr)
    return instruments


def _create_data_throttler(throttling_config):
    """
    Create data throttler from throttling configuration.

    Args:
        throttling_config: ThrottlingConfig object with throttle settings

    Returns:
        InstrumentThrottler configured with per-data-type frequency limits, or None if disabled
    """
    if not throttling_config or not throttling_config.enabled:
        return None

    # Build config dict: {data_type: max_frequency_hz}
    throttle_cfg_dict = {}
    for throttle_cfg in throttling_config.throttles:
        if throttle_cfg.enabled:
            throttle_cfg_dict[throttle_cfg.data_type] = throttle_cfg.max_frequency_hz
            logger.info(
                f"Throttling <y>{throttle_cfg.data_type}</y>: max {throttle_cfg.max_frequency_hz} Hz per instrument"
            )

    if not throttle_cfg_dict:
        return None

    return InstrumentThrottler(throttle_cfg_dict)


@dataclass(frozen=True)
class WarmupResult:
    """Captures the outcome of a warmup simulation for validation."""

    requested_start_ns: int
    requested_stop_ns: int
    data_start_ns: int | None
    data_stop_ns: int | None
    initial_capital: float
    final_capital: float

    @property
    def requested_duration_ns(self) -> int:
        return self.requested_stop_ns - self.requested_start_ns

    @property
    def data_duration_ns(self) -> int:
        if self.data_start_ns is not None and self.data_stop_ns is not None:
            return self.data_stop_ns - self.data_start_ns
        return 0

    @property
    def coverage_ratio(self) -> float:
        if self.requested_duration_ns <= 0:
            return 1.0
        if self.data_start_ns is None:
            return 0.0
        return max(0.0, self.data_duration_ns / self.requested_duration_ns)

    @property
    def has_data(self) -> bool:
        return self.data_start_ns is not None


def _validate_warmup_result(result: WarmupResult, min_coverage_ratio: float = 0.5) -> None:
    """Validate that warmup simulation produced usable state for live trading."""
    if not result.has_data:
        raise WarmupValidationError(
            f"Warmup received no data at all. "
            f"Requested window: {to_timedelta(result.requested_duration_ns, unit='ns')}. "
            f"Check your warmup data source configuration."
        )

    if result.coverage_ratio < min_coverage_ratio:
        data_start_gap = to_timedelta(result.data_start_ns - result.requested_start_ns, unit="ns")
        data_end_gap = to_timedelta(result.requested_stop_ns - result.data_stop_ns, unit="ns")
        raise WarmupValidationError(
            f"Warmup data coverage insufficient: "
            f"received {to_timedelta(result.data_duration_ns, unit='ns')} "
            f"of requested {to_timedelta(result.requested_duration_ns, unit='ns')} "
            f"({result.coverage_ratio:.1%} coverage, minimum required: {min_coverage_ratio:.0%}). "
            f"Data started {data_start_gap} late, ended {data_end_gap} early. "
            f"Check your warmup data source — it may have a max_history limit "
            f"that is shorter than the warmup period."
        )

    if result.final_capital <= 0:
        raise WarmupValidationError(
            f"Warmup resulted in non-positive capital: {result.final_capital:.2f} "
            f"(started with {result.initial_capital:.2f}). "
            f"This typically means the warmup simulation traded with insufficient data, "
            f"causing unrealistic losses. Check warmup data coverage and indicator warmup periods."
        )

    if result.initial_capital > 0 and result.final_capital < result.initial_capital * 0.5:
        logger.warning(
            f"<red>Warmup capital dropped significantly: "
            f"{result.initial_capital:.2f} -> {result.final_capital:.2f} "
            f"({(1 - result.final_capital / result.initial_capital):.1%} loss). "
            f"Review warmup data coverage and strategy behavior during warmup.</red>"
        )


def _sync_account_snapshot_before_warmup(ctx: IStrategyContext, timeout: float = 15.0) -> None:
    """Seed the live account state before the warmup simulation runs.

    Live connectors only connect at ctx.start() — after warmup — so without this the
    warmup simulation is seeded with get_total_capital() == 0 and every capital-dependent
    code path (sizing, rebalancing) runs against an unfunded account. Connector REST
    snapshots don't need connect(): request one per exchange and drain the resulting
    account events straight into the AccountManager until every exchange has applied one.
    """
    if ctx.is_paper_trading:
        # paper capital is seeded at construction; no venue snapshot ever arrives
        return
    account = ctx.account
    if not isinstance(account, AccountManager) or account.is_synced():
        return

    connectors = list(ctx._connectors.values())
    if not connectors:
        return
    channel = connectors[0].channel

    logger.info("<yellow>Requesting account snapshots to seed warmup capital...</yellow>")
    for connector in connectors:
        connector.request_snapshot(include_orders=False)

    deadline = time.monotonic() + timeout
    while not account.is_synced() and time.monotonic() < deadline:
        try:
            event = channel.receive(timeout=1)
        except QueueTimeout:
            continue
        if isinstance(event, AccountMessage):
            account.apply(event)
        else:
            # pre-start only connectors produce events, so nothing else should flow here
            logger.debug(f"pre-warmup account sync: dropping non-account event {type(event)}")

    if not account.is_synced():
        raise WarmupValidationError(
            f"Account snapshots not applied within {timeout:.0f}s — cannot seed warmup capital; "
            "check venue connectivity and credentials"
        )
    logger.info(f"<yellow>Warmup capital seeded from account snapshots: {account.get_total_capital():,.2f}</yellow>")


def _run_warmup(
    ctx: IStrategyContext,
    restored_state: RestoredState | None,
    exchanges: dict[str, ExchangeConfig],
    warmup: WarmupConfig | None,
    prefetch_config: PrefetchConfig,
    live_time_provider,
    account_manager: AccountConfigurationManager | None = None,
    enable_funding: bool = False,
    maint_margin_rate: float = DEFAULT_MAINTENANCE_MARGIN,
    aux_configs: list[StorageConfig] | None = None,
    trading_sessions_time: str | None = None,
) -> None:
    """
    Run the warmup period for the strategy.
    """
    if warmup is None:
        return

    initializer = ctx.initializer
    warmup_period = initializer.get_warmup()

    # - find start time for warmup
    if (start_time_finder := initializer.get_start_time_finder()) is None:
        initializer.set_start_time_finder(start_time_finder := TimeFinder.LAST_SIGNAL)

    current_time = ctx.time()
    warmup_start_time = current_time
    if restored_state is not None:
        warmup_start_time = start_time_finder(current_time, restored_state)
        time_delta = to_timedelta(current_time - warmup_start_time)
        if time_delta.total_seconds() > 0:
            logger.info(f"<yellow>Start time finder estimated to go back in time by {time_delta}</yellow>")

    if warmup_period is not None:
        logger.info(f"<yellow>Warmup period is set to {to_timedelta(warmup_period)}</yellow>")
        warmup_start_time -= warmup_period

    if warmup_start_time == current_time:
        # if start time is the same as current time, we don't need to run warmup
        return

    logger.info(f"<yellow>Warmup start time: {warmup_start_time}</yellow>")

    # - seed real capital before the sim setup below reads ctx.account.get_total_capital()
    _sync_account_snapshot_before_warmup(ctx)

    # - inject rate limiters into warmup storage configs (for CcxtStorage, LighterStorage, etc.)
    #   mirrors the aux_configs injection done in create_strategy_context.
    #   without this, warmup OHLCV fetches bypass the configured per-exchange rate limiter.
    _inject_warmup_rate_limiters(warmup, getattr(ctx, "_rate_limiters", None))

    # - resolve warmup data sources (mirrors SimulationConfig layout)
    # - warmup.data is required (StorageConfig, not None) so construct_storage always returns IStorage
    _warmup_data_storage = construct_storage(warmup.data)
    assert _warmup_data_storage is not None, f"Failed to construct warmup data storage from: {warmup.data}"
    _warmup_custom_data = create_data_type_storages(warmup.custom_data) if warmup.custom_data else None
    # - use resolved live/global aux configs (passed from caller)
    _warmup_aux_storage = construct_multi_storage(aux_configs) if aux_configs else None

    # - create instruments
    instruments = []
    for exchange_name, exchange_config in exchanges.items():
        instruments.extend(_create_instruments_for_exchange(exchange_name, exchange_config))
    if restored_state is not None:
        instruments.extend(restored_state.instrument_to_signal_positions.keys())

    assert isinstance(ctx.initializer, BasicStrategyInitializer)
    # stash: warmup force-assigns a sim manager into this shared initializer
    _live_transfer_manager = ctx.initializer.get_transfer_manager()

    logger.info(f"<yellow>Running warmup from {warmup_start_time} to {current_time}</yellow>")
    try:
        ctx.initializer.simulation = True
        # - accounts trading several markets warm up the same way
        _accounts = ctx.account.get_account_markets() if isinstance(ctx.account, AccountManager) else {}
        _warmup_setup = SimulationSetup(
            setup_type=SetupTypes.STRATEGY,
            name=ctx.strategy_name,
            generator=ctx.strategy,
            tracker=None,
            instruments=instruments,
            # ctx.exchanges are already canonical (the runner canonicalizes at the config boundary)
            exchanges=[m for ex in ctx.exchanges for m in _accounts.get(ex, (ex,))],
            capital=ctx.account.get_total_capital(),
            base_currency=ctx.account.get_base_currency(),
            commissions=None,  # TODO: get commissions from somewhere
            enable_funding=enable_funding,
            maint_margin_rate=maint_margin_rate,
        )
        _warmup_setup.set_accounts(_accounts)
        warmup_runner = SimulationRunner(
            setup=_warmup_setup,
            data_config=recognize_simulation_data_config(
                data_storage=_warmup_data_storage,
                custom_data=_warmup_custom_data,
                aux_data_storage=_warmup_aux_storage,
                prefetch_config=prefetch_config,
                trading_sessions_time=trading_sessions_time,
            ),
            start=to_timestamp(warmup_start_time),
            stop=to_timestamp(current_time),
            emitter=ctx.emitter,
            notifier=ctx.notifier,
            strategy_state=ctx._strategy_state,
            initializer=ctx.initializer,
            warmup_mode=True,
        )
        _initial_capital = ctx.account.get_total_capital()

        ctx._strategy_state.is_warmup_in_progress = True
        QubxLogConfig.bind_phase("warmup")
        QubxLogConfig.bind_time_provider(warmup_runner.ctx)

        warmup_runner.run(catch_keyboard_interrupt=False, close_data_readers=True)
    finally:
        # Restore the live time provider
        QubxLogConfig.bind_time_provider(live_time_provider)
        # Set back the context for metric emitters to use live context
        if ctx.emitter is not None:
            ctx.emitter.set_context(ctx)
        ctx._strategy_state.is_warmup_in_progress = False
        ctx.initializer.simulation = False
        # unconditional: a warmup-force-assigned sim manager must never linger past warmup
        ctx.initializer.set_transfer_manager(_live_transfer_manager)
        QubxLogConfig.bind_phase("live")

    logger.info("<yellow>Warmup completed</yellow>")

    data_range = warmup_runner.data_time_range
    warmup_result = WarmupResult(
        requested_start_ns=to_timestamp(warmup_start_time).value,
        requested_stop_ns=to_timestamp(current_time).value,
        data_start_ns=data_range[0] if data_range else None,
        data_stop_ns=data_range[1] if data_range else None,
        initial_capital=_initial_capital,
        final_capital=warmup_runner.ctx.account.get_total_capital(),
    )
    _validate_warmup_result(warmup_result)

    # - reset the strategy ctx to point back to live context
    if hasattr(ctx.strategy, "ctx"):
        setattr(ctx.strategy, "ctx", ctx)

    # - create a restored state based on warmup runner context
    warmup_account = warmup_runner.ctx.account

    # - get the instruments from the warmup runner context
    _instruments = warmup_runner.ctx.instruments
    _positions = warmup_account.get_positions()
    _positions = {k: v for k, v in _positions.items() if k in _instruments and v is not None and v.quantity is not None}
    _orders = warmup_account.get_orders()
    instrument_to_orders = defaultdict(list)
    for o in _orders.values():
        if o.instrument in _instruments:
            instrument_to_orders[o.instrument].append(o)

    # - find instruments with nonzero positions from restored state and add them to the context
    if restored_state is not None:
        restored_positions = {k: p for k, p in restored_state.positions.items() if p.is_open()}
        # - if there is no warmup position for a restored position, then create a new zero position
        for pos in restored_positions.values():
            if pos.instrument not in _positions:
                _positions[pos.instrument] = Position(pos.instrument)

    # - set the warmup positions and orders
    ctx.set_warmup_positions(_positions)
    ctx.set_warmup_orders(instrument_to_orders)
    ctx.set_warmup_active_targets(warmup_runner.ctx.get_active_targets())

    # - subscribe to new subscriptions that could have been added during warmup
    live_subscriptions = ctx.get_subscriptions()
    warmup_subscriptions = warmup_runner.ctx.get_subscriptions()
    new_subscriptions = set(warmup_subscriptions) - set(live_subscriptions)

    for sub in new_subscriptions:
        ctx.subscribe(sub)

    # - update cache in the original context (only for instruments with positions)
    live_cache = ctx.get_market_data_cache()
    warmup_cache = warmup_runner.ctx.get_market_data_cache()
    live_cache.set_state_from(warmup_cache, instruments=list(_positions.keys()))


def _apply_base_live_subscription(ctx: IStrategyContext) -> None:
    """Apply base_live_subscription if it differs from the base subscription."""
    base_subscription = ctx.initializer.get_base_subscription()
    base_live_subscription = ctx.initializer.get_base_live_subscription()
    if base_live_subscription is not None and base_live_subscription != base_subscription:
        logger.info(f"Setting base live subscription from {base_subscription} to {base_live_subscription}")
        ctx.set_base_subscription(base_live_subscription)
        ctx.subscribe(base_live_subscription)


def _import_strategy_class(stg: str | list[str]):
    """Import and return the strategy class from a dotted path string (or list of strings)."""
    match stg:
        case list():
            stg_cls = reduce(lambda x, y: x + y, [class_import(x) for x in stg])
            return stg_cls, stg
        case str():
            return class_import(stg), [stg]
        case _:
            raise SimulationConfigError(f"Invalid strategy type: {stg}")


def _build_sim_params(
    cfg: StrategyConfig,
    start: str | None = None,
    stop: str | None = None,
) -> tuple[dict, dict[str, object]]:
    """
    Build the simulate() kwargs from a StrategyConfig.

    Returns:
        (data_kwargs, sim_params) where data_kwargs contains 'data' and 'custom_data'
        keys, and sim_params contains all other simulate() keyword arguments.
    """
    sim = cfg.simulation
    assert sim is not None

    # - resolve storages
    data = construct_storage(sim.data)
    data_i = create_data_type_storages(sim.custom_data) if sim.custom_data else {}

    sim_params: dict[str, object] = {
        "instruments": sim.instruments,
        "capital": sim.capital,
        "commissions": sim.commissions,
        "start": start or sim.start,
        "stop": stop or sim.stop,
        "enable_funding": sim.enable_funding,
        "enable_inmemory_emitter": sim.enable_inmemory_emitter,
    }

    # - the simulation's own rate wins, else the live account's, so a backtest margins like the bot
    if sim.maint_margin_rate is not None:
        sim_params["maint_margin_rate"] = sim.maint_margin_rate
    elif cfg.live is not None:
        sim_params["maint_margin_rate"] = cfg.live.account_manager.maint_margin_rate

    if sim.base_currency is not None:
        sim_params["base_currency"] = sim.base_currency
    if sim.debug is not None:
        sim_params["debug"] = sim.debug
    if sim.portfolio_log_freq is not None:
        sim_params["portfolio_log_freq"] = sim.portfolio_log_freq
    if sim.n_jobs is not None:
        sim_params["n_jobs"] = sim.n_jobs
    if sim.run_separate_instruments:
        sim_params["run_separate_instruments"] = True
    if sim.prefetch is not None:
        sim_params["prefetch_config"] = sim.prefetch
    if sim.trading_session is not None:
        sim_params["trading_sessions_time"] = sim.trading_session
    if sim.accounts:
        sim_params["accounts"] = sim.accounts
    if sim.emit_at_bar_close is not None:
        sim_params["emit_at_bar_close"] = sim.emit_at_bar_close

    # - resolve aux_data
    aux_configs = resolve_aux_config(cfg.aux, getattr(sim, "aux", None))
    if aux_configs:
        sim_params["aux_data"] = construct_multi_storage(aux_configs)

    return {"data": data, "custom_data": data_i}, sim_params


def _safe_store_results(
    results_saver: "SimulationResultsSaver",
    test_res: list,
    sim_time_sec: int,
    cloud_log_file: str | None,
    save_path: str | None,
    yaml_name: str,
    strategy_full_classes: str | list[str],
    simulation_name: str,
    sim_start: str,
    sim_stop: str,
    v_id: str,
    config_file: Path,
    tags: list[str],
    descr: str,
    is_variation: bool,
) -> None:
    """
    Store simulation results, falling back to a local temp directory if cloud storage is unavailable.

    If ``save_path`` is a cloud URI and writing fails (network issue, credentials, etc.),
    results are saved to ``{tempdir}/backtests/`` so completed simulations are never lost.
    Any cloud log file is copied to the fallback run directory before the temp file is removed.
    For non-cloud failures the exception is re-raised as usual.
    """
    try:
        results_saver.store_simulation_results(test_res, sim_time_sec, log_file=cloud_log_file)
    except Exception as _store_err:
        if save_path is not None and is_cloud_path(save_path):
            _fallback_base = str(Path(tempfile.gettempdir()) / "backtests")
            logger.warning(
                f"[simulate_strategy] Failed to save results to cloud storage ({save_path}): {_store_err}"
                f"\n  → Falling back to local storage: {_fallback_base}"
            )
            _fallback_saver = SimulationResultsSaver(
                name=yaml_name,
                strategy_class=strategy_full_classes,
                config_name=simulation_name,
                sim_start=sim_start,
                sim_stop=sim_stop,
                save_path=_fallback_base,
                run_id=v_id,
                config_file=str(config_file),
                tags=tags,
                description=descr,
                is_variation=is_variation,
                storage_options=None,  # - local, no cloud credentials needed
            )
            # - cloud log file: copy to fallback run_dir instead of uploading
            _fallback_log: str | None = None
            if cloud_log_file is not None:
                try:
                    makedirs(_fallback_saver.run_dir)
                    _dst = Path(_fallback_saver.run_dir) / f"{simulation_name}.log"
                    shutil.copy2(cloud_log_file, str(_dst))
                    os.unlink(cloud_log_file)
                    logger.info(f"[simulate_strategy] Log saved locally: {_dst}")
                except Exception as _log_err:
                    logger.warning(f"[simulate_strategy] Could not copy log to fallback dir: {_log_err}")
            _fallback_saver.store_simulation_results(test_res, sim_time_sec, log_file=_fallback_log)
            print(f" > Results saved locally (cloud fallback): {green(_fallback_saver.run_dir)}")
        else:
            raise


def simulate_strategy(
    config_file: Path,
    save_path: str | None = None,
    start: str | None = None,
    stop: str | None = None,
    report: str | None = None,
    storage_options: dict | None = None,
    name: str | None = None,
    log_file: str | None = None,
):
    """
    Simulate a strategy from the CLI with result saving, logging, and variation support.

    Args:
        config_file: Path to the strategy configuration file
        save_path: Path to save the simulation results. Always uses parquet-based storage.
                   Supports local paths and cloud URIs (s3://, gs://, az://).
                   When set, simulation logs are automatically written alongside results.
        start: Start time for the simulation
        stop: Stop time for the simulation
        report: Ignored (kept for backward compatibility — parquet storage has no separate report)
        storage_options: Cloud storage credentials dict. None = uses default_s3_account from settings.
        name: Override the run name used for output folder construction. When provided, takes
              precedence over the 'name:' field in the config file. Useful for distinguishing
              runs (e.g. 'smoketest', '01_reference') without editing the config.
    """
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file for simualtion not found: {config_file}")

    # - resolve account URI (e.g. r2:backtests) → s3:// + credentials before any path use
    if save_path is not None and is_account_uri(save_path) and storage_options is None:
        _client, _s3_key = S3Client.from_uri(save_path)
        storage_options = _client.storage_options
        save_path = f"s3://{_s3_key}"

    cfg = load_strategy_config_from_yaml(config_file)

    # Load plugins from configuration
    from qubx.plugins import load_plugins

    load_plugins(cfg.plugins)

    if cfg.simulation is None:
        raise ValueError("Simulation configuration is required")

    if cfg.simulation.run_separate_instruments and cfg.simulation.variate:
        raise ValueError("Run separate instruments is not supported with variate")

    stg_cls, _strategy_full_classes = _import_strategy_class(cfg.strategy)

    simulation_name = config_file.stem
    _v_id = to_timestamp("now").strftime("%Y%m%d_%H%M%S")

    # - resolve run name: CLI --name > config 'name:' field > config filename stem
    _yaml_name = name or cfg.name or simulation_name
    if name:
        logger.info(f"Run name overridden via CLI: <g>{name}</g>")

    # - create simulation setup
    if cfg.simulation.variate:
        # - get conditions for variations if exists
        cond = cfg.simulation.variate.pop("with", None)
        conditions = []
        dict2lambda = lambda a, d: eval(f"lambda {a}: {d}")  # noqa: E731
        if cond:
            for a, c in cond.items():
                conditions.append(dict2lambda(a, c))

        # - if a parameter is of type list, then transform it to list of lists to avoid invalid variation
        for k, v in cfg.parameters.items():
            if isinstance(v, list):
                cfg.parameters[k] = [v]

        experiments = variate(stg_cls, **(cfg.parameters | cfg.simulation.variate), conditions=conditions)
        experiments = {f"{_yaml_name}.{_v_id}.[{k}]": v for k, v in experiments.items()}
        print(f"Parameters variation is configured. There are {len(experiments)} simulations to run.")
        _n_jobs = -1
    else:
        strategy = stg_cls(**cfg.parameters)
        experiments = {_yaml_name: strategy}
        _n_jobs = 1

    data_kwargs, sim_params = _build_sim_params(cfg, start=start, stop=stop)

    # - normalize description and tags from config
    _descr: str = ""
    if cfg.description is not None:
        _descr = "\n".join(cfg.description) if isinstance(cfg.description, list) else str(cfg.description)

    _tags = normalize_tags(cfg.tags)

    # - always use parquet-based storage; S3 creds resolved inside SimulationResultsSaver
    _use_storage = save_path is not None

    # - run simulation
    print(f" > Run simulation for [{red(simulation_name)}] ::: {sim_params['start']} - {sim_params['stop']}")
    sim_params["n_jobs"] = sim_params.get("n_jobs", _n_jobs)

    # - create simulation results saver first (needed for run_dir to set up local log path)
    _results_saver: SimulationResultsSaver | None = None
    if _use_storage:
        _results_saver = SimulationResultsSaver(
            name=_yaml_name,
            strategy_class=_strategy_full_classes,
            config_name=simulation_name,
            sim_start=cfg.simulation.start,
            sim_stop=cfg.simulation.stop,
            save_path=save_path,
            run_id=_v_id,
            config_file=str(config_file),
            tags=_tags,
            description=_descr,
            is_variation=bool(cfg.simulation.variate),
            storage_options=storage_options,
        )
        _results_saver.write_pending()

    # - resolve log file path (after saver so we can use run_dir for the local case)
    _log_file: str | None = None
    _cloud_log_file: str | None = None  # - set only for cloud; uploaded by saver, deleted on failure
    if log_file:
        # - explicit log file path from CLI --log-file
        _log_file = log_file
        print(f" > Logging to file {green(_log_file)} ...")
    elif save_path is not None:
        _is_cloud = is_cloud_path(save_path)

        if _is_cloud:
            _tmp = tempfile.NamedTemporaryFile(suffix=".log", delete=False)
            _tmp.close()
            _log_file = _cloud_log_file = _tmp.name
            print(f" > Logging to temp file (will upload to {green(save_path)} after simulation) ...")
        elif _results_saver is not None:
            # - local with storage: write directly into run_dir (already the right destination)
            makedirs(_results_saver.run_dir)
            _log_file = str(Path(_results_saver.run_dir) / f"{simulation_name}.log")
            print(f" > Logging to file {green(_log_file)} ...")
        else:
            # - local without storage: fall back to results/simulation_name/
            _log_dir = Path(makedirs("results/")) / simulation_name
            makedirs(str(_log_dir))
            _log_file = str(_log_dir / f"{simulation_name}.log")
            print(f" > Logging to file {green(_log_file)} ...")

    _t_sim_start = time.monotonic()
    try:
        test_res = simulate(experiments, **data_kwargs, log_file=_log_file, **sim_params)  # type: ignore
    except Exception as e:
        if _results_saver is not None:
            _results_saver.write_failed(e, log_file=_cloud_log_file)
        raise

    _sim_time_sec = int(round(time.monotonic() - _t_sim_start))

    # - attach simulation wall-clock time (raw seconds) to every result
    for _r in test_res:
        _r.simulation_time_sec = _sim_time_sec

    if _results_saver is not None:
        # - for cloud: pass temp log file so saver uploads it; for local it's already in run_dir
        _safe_store_results(
            results_saver=_results_saver,
            test_res=test_res,
            sim_time_sec=_sim_time_sec,
            cloud_log_file=_cloud_log_file,
            save_path=save_path,
            yaml_name=_yaml_name,
            strategy_full_classes=_strategy_full_classes,
            simulation_name=simulation_name,
            sim_start=cfg.simulation.start,
            sim_stop=cfg.simulation.stop,
            v_id=_v_id,
            config_file=config_file,
            tags=_tags,
            descr=_descr,
            is_variation=bool(cfg.simulation.variate),
        )
    elif _use_storage is False and len(test_res) > 0:
        # - no saver (no output path) — just log timing
        print(f" > Simulation finished in {green(convert_seconds_to_str(_sim_time_sec))}")

    return test_res
