import asyncio
from collections import defaultdict

# CCXT exceptions are now handled in ConnectionManager
from qubx import logger
from qubx.connectors.ccxt.utils import ccxt_convert_timeframe_to_exchange_format, instrument_to_ccxt_symbol
from qubx.connectors.plugin import BuildContext
from qubx.core.basics import DataType, Instrument, InstrumentChanges, ITimeProvider
from qubx.core.interfaces import IDataProvider
from qubx.core.series import Bar, Quote
from qubx.utils.misc import AsyncThreadLoop
from qubx.utils.time import to_timedelta, to_timestamp

from .connection_manager import ConnectionManager
from .exchange_manager import ExchangeManager
from .handlers import DataTypeHandlerFactory
from .handlers.ohlc import OhlcDataHandler
from .subscription_config import SubscriptionConfiguration
from .subscription_manager import SubscriptionManager
from .subscription_orchestrator import SubscriptionOrchestrator
from .warmup_service import WarmupService

MARKETS_LOAD_TIMEOUT_SECONDS = 60.0


class CcxtDataProvider(IDataProvider):
    time_provider: ITimeProvider
    _exchange_manager: ExchangeManager
    _last_quotes: dict[Instrument, Quote | None]
    _warmup_timeout: int

    def __init__(
        self,
        ctx: BuildContext,
        *,
        max_ws_retries: int = 10,
        warmup_timeout: int = 120,
        orderbook_limit: int | None = None,
        **kwargs,
    ):
        from qubx.connectors.ccxt.factory import get_ccxt_exchange_manager

        settings = ctx.credentials.get_exchange_settings(ctx.exchange_name)
        self._exchange_manager = get_ccxt_exchange_manager(
            exchange=ctx.exchange_name,
            use_testnet=settings.testnet,
            health_monitor=ctx.health_monitor,
            time_provider=ctx.time_provider,
            loop=ctx.loop,
            **kwargs,
        )
        self.orderbook_limit = orderbook_limit

        # Attach rate limiter to exchange manager (overrides CCXT's built-in throttle)
        if ctx.rate_limiter is not None:
            self._exchange_manager.attach_rate_limiter(ctx.rate_limiter)

        self.time_provider = ctx.time_provider
        self.channel = ctx.channel
        self.max_ws_retries = max_ws_retries
        self._warmup_timeout = warmup_timeout
        self._health_monitor = ctx.health_monitor
        self._exchange_id = str(self._exchange_manager.exchange.name)

        self._subscription_manager = SubscriptionManager()
        self._connection_manager = ConnectionManager(
            exchange_id=self._exchange_id,
            exchange_manager=self._exchange_manager,
            max_ws_retries=max_ws_retries,
            subscription_manager=self._subscription_manager,
        )
        self._subscription_orchestrator = SubscriptionOrchestrator(
            exchange_id=self._exchange_id,
            subscription_manager=self._subscription_manager,
            connection_manager=self._connection_manager,
            exchange_manager=self._exchange_manager,
        )
        self._data_type_handler_factory = DataTypeHandlerFactory(
            data_provider=self,
            exchange_manager=self._exchange_manager,
            exchange_id=self._exchange_id,
        )
        self._warmup_service = WarmupService(
            handler_factory=self._data_type_handler_factory,
            channel=ctx.channel,
            exchange_id=self._exchange_id,
            exchange_manager=self._exchange_manager,
            warmup_timeout=warmup_timeout,
        )
        self._last_quotes = defaultdict(lambda: None)

        self._exchange_manager.start_monitoring()
        self._exchange_manager.register_recreation_callback(self._handle_exchange_recreation)

        logger.info(f"<yellow>{self._exchange_id}</yellow> Initialized")

    @property
    def _loop(self) -> AsyncThreadLoop:
        """Get current AsyncThreadLoop for the exchange."""
        return AsyncThreadLoop(self._exchange_manager.exchange.asyncio_loop)

    @property
    def is_simulation(self) -> bool:
        return False

    def is_connected(self) -> bool:
        """
        Check if the data provider is currently connected to the exchange.

        Returns:
            bool: True if any stream is enabled (indicating active connection), False otherwise
        """
        return any(self._connection_manager._is_stream_enabled.values())

    def is_instrument_listed(self, instrument: Instrument) -> bool:
        markets = getattr(self._exchange_manager.exchange, "markets", None)
        if not markets:  # None or empty => not loaded / can't tell => fail-open
            return True
        market = markets.get(instrument_to_ccxt_symbol(instrument))
        if market is None:
            return False
        # A present-but-inactive market (e.g. Binance SETTLING / active=False during a
        # delisting) is not tradeable -> treat as not listed so the gone-settle path can
        # flatten held positions. Missing/None active fails open (treated as listed).
        return market.get("active") is not False

    def subscribe(
        self,
        subscription_type: str,
        instruments: list[Instrument],
        reset: bool = False,
    ) -> None:
        if not instruments:
            # In case of no instruments, do nothing, unsubscribe should handle this case
            return

        with self._subscription_manager.transition():
            # An instrument nothing streams yet starts without a quote. The entry its previous
            # subscription left in _last_quotes (or a tick that landed while that stream was shutting
            # down) is days old by the time a universe re-adds it, and a stale quote defeats the
            # no-quote parking in processing.py: the executor anchors on it (Qubx#466). Instruments
            # already streaming under another type, or restated by a reset resubscribe, keep theirs.
            self._forget_quotes_of_unstreamed(instruments)

            # Delegate to subscription manager for state management
            _updated_instruments = self._subscription_manager.add_subscription(subscription_type, instruments, reset)

            # Get handler from factory
            _sub_type, _params = DataType.from_str(subscription_type)
            handler = self._data_type_handler_factory.get_handler(_sub_type)
            if handler is None:
                raise ValueError(f"{self._exchange_id}: Subscription type {subscription_type} is not supported")

            # Delegate to orchestrator for complex subscription logic (clean facade pattern)
            self._subscription_orchestrator.execute_subscription(
                subscription_type=subscription_type,
                instruments=_updated_instruments,
                handler=handler,
                exchange=self._exchange_manager.exchange,
                channel=self.channel,
                **_params,
            )

    def unsubscribe(self, subscription_type: str, instruments: list[Instrument]) -> None:
        """Unsubscribe from instruments and handle partial/complete unsubscription."""
        with self._subscription_manager.transition():
            # Get current instruments before removal (check both active and pending)
            current_instruments = set(self._subscription_manager.get_subscribed_instruments(subscription_type))

            # Early exit if no subscription exists
            if not current_instruments:
                logger.debug(f"No active subscription for {subscription_type}")
                self._forget_quotes_of_unstreamed(instruments)
                return

            # Remove instruments from subscription manager
            self._subscription_manager.remove_subscription(subscription_type, instruments)

            # Get remaining instruments after removal
            remaining_instruments = set(self._subscription_manager.get_subscribed_instruments(subscription_type))

            if not remaining_instruments:
                # Complete unsubscription - no instruments left
                config = SubscriptionConfiguration(
                    subscription_type=subscription_type,
                    channel=self.channel,
                    stream_name=f"cleanup_{subscription_type}",
                )
                self._subscription_orchestrator.execute_unsubscription(config)
            elif remaining_instruments != current_instruments:
                # Partial unsubscription - resubscribe with remaining instruments
                logger.info(
                    f"Partial unsubscription for {subscription_type}, resubscribing with {len(remaining_instruments)} instruments"
                )
                # important to update subscription manager
                self.subscribe(subscription_type, list(remaining_instruments), reset=True)

            # After the stream swap. A bulk stream is stopped synchronously, so none of its ticks can
            # land after this; individual streams stop asynchronously (wait=False) and a last tick of a
            # leaving instrument can still slip in — the forget on its next subscribe covers that.
            self._forget_quotes_of_unstreamed(instruments)

    def _forget_quotes_of_unstreamed(self, instruments: list[Instrument]) -> None:
        """Drop the last quote of every given instrument that no subscription of any type carries.

        A quote is only meaningful while the instrument streams. The simulated provider has always
        cleared it on unsubscribe and on a fresh subscribe; live kept the final tick forever, so a
        pruned instrument re-entering the universe days later was priced off it (Qubx#466).
        """
        streaming = self._subscription_manager.get_all_subscribed_instruments()
        for instrument in instruments:
            if instrument not in streaming:
                self.forget_quote(instrument)

    def get_subscriptions(self, instrument: Instrument | None = None) -> list[str]:
        """Get list of active subscription types (delegated to subscription manager)."""
        return self._subscription_manager.get_subscriptions(instrument)

    def get_subscribed_instruments(self, subscription_type: str | None = None) -> list[Instrument]:
        """Get list of subscribed instruments (delegated to subscription manager)."""
        return self._subscription_manager.get_subscribed_instruments(subscription_type)

    def has_subscription(self, instrument: Instrument, subscription_type: str) -> bool:
        """Check if instrument has active subscription (delegated to subscription manager)."""
        return self._subscription_manager.has_subscription(instrument, subscription_type)

    def has_pending_subscription(self, instrument: Instrument, subscription_type: str) -> bool:
        """Check if instrument has pending subscription (delegated to subscription manager)."""
        return self._subscription_manager.has_pending_subscription(instrument, subscription_type)

    def warmup(self, warmups: dict[tuple[str, Instrument], str]) -> None:
        """Execute warmup (delegated to warmup service)."""
        self._warmup_service.execute_warmup(warmups)

    def get_quote(self, instrument: Instrument) -> Quote | None:
        return self._last_quotes.get(instrument, None)

    def forget_quote(self, instrument: Instrument) -> None:
        self._last_quotes.pop(instrument, None)

    def get_ohlc(self, instrument: Instrument, timeframe: str, nbarsback: int) -> list[Bar]:
        """Get historical OHLC data (delegated to OhlcDataHandler)."""
        # Get OHLC handler from factory
        ohlc_handler = self._data_type_handler_factory.get_handler("ohlc")
        if ohlc_handler is None:
            raise ValueError(f"{self._exchange_id}: OHLC handler not available")

        # Cast to specific handler type to access get_historical_ohlc method
        if not isinstance(ohlc_handler, OhlcDataHandler):
            raise ValueError(f"{self._exchange_id}: Expected OhlcDataHandler, got {type(ohlc_handler)}")

        # Use async thread loop to call the async handler method
        async def _get_historical():
            return await ohlc_handler.get_historical_ohlc(instrument, timeframe, nbarsback)

        return self._loop.submit(_get_historical()).result(60)

    def on_instruments_changed(self, changes: InstrumentChanges) -> None:
        # - ccxt keeps its own markets (precision, active, new symbols); re-read them off the strategy thread
        if not any(i.exchange.upper() == self.exchange() for i in changes.updated + changes.listed):
            return

        def _done(future) -> None:
            if (e := future.exception()) is not None:  # unbounded-result-ok: done callback, already complete
                logger.warning(f"<yellow>{self._exchange_id}</yellow> Failed to reload markets: {e}")
            else:
                logger.info(
                    f"<yellow>{self._exchange_id}</yellow> Markets reloaded "
                    f"({len(self._exchange_manager.exchange.markets or {})})"
                )

        reload = asyncio.wait_for(
            self._exchange_manager.exchange.load_markets(reload=True), timeout=MARKETS_LOAD_TIMEOUT_SECONDS
        )
        self._loop.submit(reload).add_done_callback(_done)

    def start(self):
        # Eagerly load markets so is_instrument_listed() is authoritative before the
        # initial set_universe (in paper mode no account processor loads them). ccxt
        # caches markets, so this is idempotent with the account processor's load.
        try:
            # Bounded: a hang here wedges startup with no diagnostic at all.
            self._loop.run_sync(self._exchange_manager.exchange.load_markets(), timeout=MARKETS_LOAD_TIMEOUT_SECONDS)
            logger.info(
                f"<yellow>{self._exchange_id}</yellow> Markets loaded "
                f"({len(self._exchange_manager.exchange.markets or {})})"
            )
        except Exception as e:
            logger.warning(
                f"<yellow>{self._exchange_id}</yellow> Failed to eagerly load markets: {e} "
                "(continuing, listing checks will fail-open)"
            )

    def close(self):
        """Properly close all connections and clean up resources."""
        try:
            # Stop all active subscriptions
            active_subscriptions = list(self._subscription_manager.get_subscriptions())
            for subscription_type in active_subscriptions:
                try:
                    # Create minimal config for cleanup
                    async def dummy_subscriber():
                        pass

                    config = SubscriptionConfiguration(
                        subscription_type=subscription_type,
                        channel=self.channel,
                        subscriber_func=dummy_subscriber,  # Dummy async func for cleanup
                        stream_name="cleanup",  # Dummy stream name for cleanup
                    )
                    self._subscription_orchestrator.execute_unsubscription(config)
                except Exception as e:
                    logger.error(f"Error stopping subscription {subscription_type}: {e}")

            # Stop ExchangeManager monitoring
            self._exchange_manager.stop_monitoring()

            # Close exchange connection
            if hasattr(self._exchange_manager.exchange, "close"):
                future = self._loop.submit(self._exchange_manager.exchange.close())  # type: ignore
                # Wait for 5 seconds for connection to close
                future.result(5)
            else:
                del self._exchange_manager

            # Note: AsyncThreadLoop stop is handled by its own lifecycle

        except Exception as e:
            logger.error(f"Error during close: {e}")

    def _handle_exchange_recreation(self) -> None:
        """Handle exchange recreation by resubscribing to all active subscriptions."""
        logger.info(
            f"<yellow>{self._exchange_id}</yellow> Handling exchange recreation - resubscribing to active subscriptions"
        )

        # Get snapshot of current subscriptions before cleanup
        active_subscriptions = self._subscription_manager.get_subscriptions()

        resubscription_data = []
        for subscription_type in active_subscriptions:
            instruments = self._subscription_manager.get_subscribed_instruments(subscription_type)
            if instruments:
                resubscription_data.append((subscription_type, instruments))

        logger.info(
            f"<yellow>{self._exchange_id}</yellow> Found {len(resubscription_data)} active subscriptions to recreate"
        )

        # Track success/failure counts for reporting
        successful_resubscriptions = 0
        failed_resubscriptions = 0

        # Clean resubscription: unsubscribe then subscribe for each subscription type
        for subscription_type, instruments in resubscription_data:
            try:
                logger.info(
                    f"<yellow>{self._exchange_id}</yellow> Resubscribing to {subscription_type} with {len(instruments)} instruments"
                )

                self.unsubscribe(subscription_type, instruments)

                # Resubscribe with reset=True to ensure clean state
                self.subscribe(subscription_type, instruments, reset=True)

                successful_resubscriptions += 1
                logger.debug(f"<yellow>{self._exchange_id}</yellow> Successfully resubscribed to {subscription_type}")

            except Exception as e:
                failed_resubscriptions += 1
                logger.error(f"<yellow>{self._exchange_id}</yellow> Failed to resubscribe to {subscription_type}: {e}")
                # Continue with other subscriptions even if one fails

        # Report final status
        total_subscriptions = len(resubscription_data)
        if failed_resubscriptions == 0:
            logger.info(
                f"<yellow>{self._exchange_id}</yellow> Exchange recreation resubscription completed successfully ({total_subscriptions}/{total_subscriptions})"
            )
        else:
            logger.warning(
                f"<yellow>{self._exchange_id}</yellow> Exchange recreation resubscription completed with errors ({successful_resubscriptions}/{total_subscriptions} successful)"
            )

    @property
    def subscribed_instruments(self) -> set[Instrument]:
        """Get all subscribed instruments (delegated to subscription manager)."""
        return set(self._subscription_manager.get_all_subscribed_instruments())

    @property
    def is_read_only(self) -> bool:
        _key = self._exchange_manager.exchange.apiKey
        return _key is None or _key == ""

    def _time_msec_nbars_back(self, timeframe: str, nbarsback: int = 1) -> int:
        now = to_timestamp(self.time_provider.time())
        delta = to_timedelta(timeframe) * nbarsback
        return int((now - delta).value // 1_000_000)

    def _get_exch_timeframe(self, timeframe: str) -> str:
        ccxt_tf = ccxt_convert_timeframe_to_exchange_format(timeframe)
        if ccxt_tf is None or ccxt_tf not in self._exchange_manager.exchange.timeframes:
            raise ValueError(f"timeframe {timeframe} is not supported by {self._exchange_manager.exchange.name}")

        return ccxt_tf

    def _get_exch_symbol(self, instrument: Instrument) -> str:
        return f"{instrument.base}/{instrument.quote}:{instrument.settle}"

    def exchange(self) -> str:
        return self._exchange_id.upper()
