"""Simple unit tests for CcxtDataProvider focusing on core functionality."""

import asyncio
import concurrent.futures
import threading
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest

from qubx.connectors.ccxt.data import MARKETS_LOAD_TIMEOUT_SECONDS, CcxtDataProvider
from qubx.connectors.ccxt.handlers.ohlc import OhlcDataHandler
from qubx.connectors.plugin import BuildContext
from qubx.core.basics import CtrlChannel, Instrument, InstrumentChanges, MarketType
from qubx.core.series import Bar, Quote
from qubx.health.dummy import DummyHealthMonitor


@pytest.fixture
def btc_instrument():
    return Instrument(
        symbol="BTCUSDT",
        market_type=MarketType.SWAP,
        exchange="TEST",
        base="BTC",
        quote="USDT",
        settle="USDT",
        exchange_symbol="BTCUSDT",
        tick_size=0.01,
        lot_size=0.001,
        min_size=0.001,
    )


@pytest.fixture
def mock_exchange():
    # Create mock raw exchange
    raw_exchange = Mock()
    raw_exchange.name = "TEST"
    raw_exchange.apiKey = None  # This makes is_read_only return True
    raw_exchange.asyncio_loop = asyncio.new_event_loop()
    raw_exchange.find_timeframe = Mock(return_value="1m")
    raw_exchange.close = AsyncMock()

    # Create mock ExchangeManager that wraps the raw exchange
    exchange_manager = Mock()
    exchange_manager.exchange = raw_exchange  # This is the key part!
    exchange_manager.force_recreation = Mock(return_value=True)
    exchange_manager.reset_recreation_count_if_needed = Mock()
    exchange_manager._exchange_name = "TEST"

    return exchange_manager


@pytest.fixture
def mock_time_provider():
    return Mock()


@pytest.fixture
def ctrl_channel():
    channel = CtrlChannel("test")
    channel.control.set()
    return channel


@pytest.fixture
def mock_credentials():
    """Create a mock credentials provider (runner's AccountConfigurationManager)."""
    credentials = Mock()
    settings = Mock()
    settings.testnet = False
    credentials.get_exchange_settings = Mock(return_value=settings)
    return credentials


@pytest.fixture
def data_provider(mock_exchange, mock_time_provider, ctrl_channel, mock_credentials):
    ctx = BuildContext(
        exchange_name="TEST",
        time_provider=mock_time_provider,
        channel=ctrl_channel,
        credentials=mock_credentials,
        health_monitor=DummyHealthMonitor(),
        loop=Mock(),
    )
    with patch("qubx.connectors.ccxt.factory.get_ccxt_exchange_manager", return_value=mock_exchange):
        return CcxtDataProvider(ctx, max_ws_retries=3, warmup_timeout=10)


class TestBasicFunctionality:
    """Test basic data provider functionality."""

    def test_initialization(self, data_provider):
        """Test that data provider initializes correctly."""
        assert data_provider._exchange_id == "TEST"
        assert data_provider.is_simulation is False
        assert data_provider.exchange() == "TEST"

    def test_subscribe_calls_orchestrator(self, data_provider, btc_instrument):
        """Test that subscribe calls the orchestrator with correct parameters."""
        mock_handler = Mock()

        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=mock_handler):
            with patch.object(data_provider._subscription_orchestrator, "execute_subscription") as mock_orchestrator:
                data_provider.subscribe("trades", [btc_instrument])

                mock_orchestrator.assert_called_once()
                call_args = mock_orchestrator.call_args
                assert call_args.kwargs["subscription_type"] == "trades"
                assert btc_instrument in call_args.kwargs["instruments"]

    def test_subscribe_unsupported_type_raises_error(self, data_provider, btc_instrument):
        """Test that subscribing to unsupported type raises error."""
        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=None):
            with pytest.raises(ValueError, match="Subscription type .* is not supported"):
                data_provider.subscribe("unsupported", [btc_instrument])

    def test_unsubscribe_empty_does_nothing(self, data_provider, btc_instrument):
        """Test that unsubscribing from empty subscription does nothing."""
        # Mock to return empty list (no subscriptions)
        with patch.object(data_provider._subscription_manager, "get_subscribed_instruments", return_value=[]):
            with patch.object(data_provider._subscription_orchestrator, "execute_unsubscription") as mock_unsub:
                data_provider.unsubscribe("trades", [btc_instrument])
                mock_unsub.assert_not_called()

    def test_quote_management(self, data_provider, btc_instrument):
        """Test quote getting and setting."""
        # Initially no quote
        assert data_provider.get_quote(btc_instrument) is None

        # Set a quote
        test_quote = Quote(
            time=1234567890,
            bid=50000.0,
            ask=50001.0,
            bid_size=1.0,
            ask_size=1.0,
        )
        data_provider._last_quotes[btc_instrument] = test_quote

        # Get the quote
        retrieved = data_provider.get_quote(btc_instrument)
        assert retrieved == test_quote

    def test_is_read_only_property(self, data_provider):
        """Test read-only property based on API key."""
        # With API key
        data_provider._exchange_manager.exchange.apiKey = "test_key"
        assert data_provider.is_read_only is False

        # Without API key
        data_provider._exchange_manager.exchange.apiKey = None
        assert data_provider.is_read_only is True

        # With empty API key
        data_provider._exchange_manager.exchange.apiKey = ""
        assert data_provider.is_read_only is True

    def test_get_ohlc_success(self, data_provider, btc_instrument):
        """Test successful OHLC data retrieval."""
        # Create a real OhlcDataHandler mock
        mock_ohlc_handler = Mock(spec=OhlcDataHandler)
        expected_bars = [
            Bar(time=1234567890, open=50000, high=50100, low=49900, close=50050, volume=100),
        ]
        mock_ohlc_handler.get_historical_ohlc = AsyncMock(return_value=expected_bars)

        # Mock the async loop submission to return immediately
        mock_future = Mock()
        mock_future.result.return_value = expected_bars

        # Create a mock AsyncThreadLoop
        mock_async_thread_loop = Mock()
        mock_async_thread_loop.submit.return_value = mock_future

        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=mock_ohlc_handler):
            # Patch AsyncThreadLoop in the data module
            with patch("qubx.connectors.ccxt.data.AsyncThreadLoop", return_value=mock_async_thread_loop):
                bars = data_provider.get_ohlc(btc_instrument, "1m", 1)
                assert len(bars) == 1
                assert bars[0].open == 50000

    def test_get_ohlc_no_handler_raises_error(self, data_provider, btc_instrument):
        """Test OHLC retrieval when handler is not available."""
        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=None):
            with pytest.raises(ValueError, match="OHLC handler not available"):
                data_provider.get_ohlc(btc_instrument, "1m", 10)

    def test_get_ohlc_wrong_handler_type_raises_error(self, data_provider, btc_instrument):
        """Test OHLC retrieval when wrong handler type is returned."""
        mock_wrong_handler = Mock()  # Not an OhlcDataHandler

        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=mock_wrong_handler):
            with pytest.raises(ValueError, match="Expected OhlcDataHandler"):
                data_provider.get_ohlc(btc_instrument, "1m", 10)

    def test_start_loads_markets(self, data_provider):
        """start() should eagerly load markets via the async loop, with a timeout."""
        data_provider._exchange_manager.exchange.load_markets = Mock(return_value="markets_coro")
        data_provider._exchange_manager.exchange.markets = {"BTC/USDT:USDT": {}}

        # - _loop is a property; patch it so run_sync(...) is fully mocked
        mock_loop = Mock()
        with patch.object(type(data_provider), "_loop", new_callable=PropertyMock, return_value=mock_loop):
            data_provider.start()

        # - load_markets coroutine must have been created and run on the loop, bounded
        data_provider._exchange_manager.exchange.load_markets.assert_called_once()
        mock_loop.run_sync.assert_called_once_with("markets_coro", timeout=MARKETS_LOAD_TIMEOUT_SECONDS)

    def test_start_swallows_load_markets_error(self, data_provider):
        """start() must not raise if markets load fails or times out (listing checks fail-open)."""
        mock_loop = Mock()
        mock_loop.run_sync.side_effect = concurrent.futures.TimeoutError()
        data_provider._exchange_manager.exchange.load_markets = Mock(return_value="markets_coro")

        with patch.object(type(data_provider), "_loop", new_callable=PropertyMock, return_value=mock_loop):
            # - should not raise
            data_provider.start()

        mock_loop.run_sync.assert_called_once()

    def test_instrument_changes_reload_markets(self, data_provider, btc_instrument):
        exchange = data_provider._exchange_manager.exchange
        exchange.load_markets = AsyncMock()
        exchange.markets = {}
        mock_loop = Mock()
        submitted = concurrent.futures.Future()
        mock_loop.submit.side_effect = lambda coro: (submitted.set_result(asyncio.run(coro)), submitted)[1]

        with patch.object(type(data_provider), "_loop", new_callable=PropertyMock, return_value=mock_loop):
            data_provider.on_instruments_changed(InstrumentChanges(updated=[btc_instrument]))

        exchange.load_markets.assert_awaited_once_with(reload=True)

    def test_instrument_changes_of_other_exchanges_are_ignored(self, data_provider, btc_instrument):
        mock_loop = Mock()
        other = replace(btc_instrument, exchange="OTHER")
        with patch.object(type(data_provider), "_loop", new_callable=PropertyMock, return_value=mock_loop):
            data_provider.on_instruments_changed(InstrumentChanges(updated=[other], listed=[other]))
        mock_loop.submit.assert_not_called()

    def test_close_calls_exchange_close(self, data_provider):
        """Test that close method calls exchange close."""
        with patch.object(data_provider._subscription_manager, "get_subscriptions", return_value=[]):
            data_provider.close()
            data_provider._exchange_manager.exchange.close.assert_called_once()

    def test_close_handles_errors_gracefully(self, data_provider):
        """Test that close handles errors without raising."""
        # Make exchange.close raise an error
        data_provider._exchange_manager.exchange.close.side_effect = Exception("Connection error")

        with patch.object(data_provider._subscription_manager, "get_subscriptions", return_value=[]):
            # Should not raise
            data_provider.close()

            # Exchange close should have been attempted
            data_provider._exchange_manager.exchange.close.assert_called_once()


class TestUnsubscriptionLogic:
    """Test unsubscription logic with proper mocking."""

    def test_complete_unsubscription(self, data_provider, btc_instrument):
        """Test complete unsubscription when no instruments remain."""
        # Mock subscription manager to return the instrument, then empty after removal
        with patch.object(data_provider._subscription_manager, "get_subscribed_instruments") as mock_get_subs:
            # First call returns btc_instrument, second call (after removal) returns empty
            mock_get_subs.side_effect = [[btc_instrument], []]

            with patch.object(data_provider._subscription_manager, "remove_subscription"):
                with patch.object(data_provider._subscription_orchestrator, "execute_unsubscription") as mock_unsub:
                    data_provider.unsubscribe("trades", [btc_instrument])

                    # Should call unsubscription since no instruments remain
                    mock_unsub.assert_called_once()

    def test_partial_unsubscription(self, data_provider, btc_instrument):
        """Test partial unsubscription triggers resubscription without collapsing desired set."""
        eth_instrument = Instrument(
            symbol="ETHUSDT",
            market_type=MarketType.SWAP,
            exchange="TEST",
            base="ETH",
            quote="USDT",
            settle="USDT",
            exchange_symbol="ETHUSDT",
            tick_size=0.01,
            lot_size=0.001,
            min_size=0.001,
        )

        with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=Mock()):
            with patch.object(data_provider._subscription_orchestrator, "execute_subscription") as mock_exec:
                # Seed subscription state with two instruments
                data_provider.subscribe("trades", [btc_instrument, eth_instrument])

                # Now remove BTC => should resubscribe with remaining ETH only (via subscribe(reset=True))
                data_provider.unsubscribe("trades", [btc_instrument])

                # Expect two execute_subscription calls:
                # - initial subscribe: BTC+ETH
                # - partial-unsub rebuild: ETH only
                assert mock_exec.call_count == 2
                initial_set = mock_exec.call_args_list[0].kwargs["instruments"]
                remaining_set = mock_exec.call_args_list[1].kwargs["instruments"]

                assert btc_instrument in initial_set and eth_instrument in initial_set
                assert eth_instrument in remaining_set and btc_instrument not in remaining_set


def _make_instrument(idx: int) -> Instrument:
    """Create deterministic unique instruments for bulk subscription regression tests."""
    base = f"ASSET{idx}"
    quote = "USD"
    return Instrument(
        symbol=f"{base}{quote}",
        market_type=MarketType.SWAP,
        exchange="TEST",
        base=base,
        quote=quote,
        settle=quote,
        exchange_symbol=f"{base}{quote}",
        tick_size=0.01,
        lot_size=0.001,
        min_size=0.001,
    )


def test_stale_recovery_does_not_collapse_bulk_subscription_set(data_provider):
    """
    Regression test for the observed live issue:
    bulk N instruments -> unsubscribe(stale) triggers rebuild to N-1 -> subscribe(stale) must rebuild to N (not 1).
    """
    instruments = [_make_instrument(i) for i in range(40)]
    stale = instruments[0]

    with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=Mock()):
        with patch.object(data_provider._subscription_orchestrator, "execute_subscription") as mock_exec:
            data_provider.subscribe("quote", instruments)
            data_provider.unsubscribe("quote", [stale])  # rebuild to 39
            data_provider.subscribe("quote", [stale])  # rebuild back to 40 (union)

            sizes = [len(call.kwargs["instruments"]) for call in mock_exec.call_args_list]
            assert sizes == [40, 39, 40]

            # Provider state should also reflect the full desired set.
            assert len(data_provider.get_subscribed_instruments("quote")) == 40


def test_a_concurrent_universe_change_cannot_interleave_with_a_transition(data_provider):
    """The stale-data watchdog thread and the strategy thread both drive subscriptions. Computing
    the instrument set and rebuilding the stream that serves it is one read-modify-write: a churn
    landing in the middle rebuilds from a half-updated set and can empty a subscription type
    outright, with no resubscribe to follow.
    """
    instruments = [_make_instrument(i) for i in range(6)]
    parked = threading.Event()
    release = threading.Event()

    def park(**kwargs):
        if not parked.is_set():
            parked.set()
            release.wait(2.0)

    with patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=Mock()):
        with patch.object(data_provider._subscription_orchestrator, "execute_subscription", side_effect=park):
            first = threading.Thread(target=lambda: data_provider.subscribe("quote", instruments), daemon=True)
            first.start()
            assert parked.wait(5.0), "the first transition never started"

            churn_done = threading.Event()

            def churn():
                data_provider.unsubscribe("quote", instruments[:2])
                churn_done.set()

            second = threading.Thread(target=churn, daemon=True)
            second.start()

            assert not churn_done.wait(0.3), (
                "a universe change mutated the subscription set while another transition was mid-flight"
            )

            release.set()
            assert churn_done.wait(5.0)
            first.join(5.0)
            second.join(5.0)
            assert not first.is_alive() and not second.is_alive()


class TestDelegation:
    """Test that data provider correctly delegates to composed components."""

    def test_get_subscriptions_delegates_to_manager(self, data_provider, btc_instrument):
        """Test that get_subscriptions delegates to subscription manager."""
        with patch.object(
            data_provider._subscription_manager, "get_subscriptions", return_value=["trades"]
        ) as mock_get_subs:
            result = data_provider.get_subscriptions()
            mock_get_subs.assert_called_once_with(None)
            assert result == ["trades"]

            # Test with instrument parameter
            data_provider.get_subscriptions(btc_instrument)
            mock_get_subs.assert_called_with(btc_instrument)

    def test_has_subscription_delegates_to_manager(self, data_provider, btc_instrument):
        """Test that has_subscription delegates to subscription manager."""
        with patch.object(data_provider._subscription_manager, "has_subscription", return_value=True) as mock_has_sub:
            result = data_provider.has_subscription(btc_instrument, "trades")
            mock_has_sub.assert_called_once_with(btc_instrument, "trades")
            assert result is True

    def test_has_pending_subscription_delegates_to_manager(self, data_provider, btc_instrument):
        """Test that has_pending_subscription delegates to subscription manager."""
        with patch.object(
            data_provider._subscription_manager, "has_pending_subscription", return_value=False
        ) as mock_has_pending:
            result = data_provider.has_pending_subscription(btc_instrument, "trades")
            mock_has_pending.assert_called_once_with(btc_instrument, "trades")
            assert result is False

    def test_warmup_delegates_to_service(self, data_provider, btc_instrument):
        """Test that warmup delegates to warmup service."""
        warmups = {("ohlc", btc_instrument): "1m"}
        with patch.object(data_provider._warmup_service, "execute_warmup") as mock_warmup:
            data_provider.warmup(warmups)
            mock_warmup.assert_called_once_with(warmups)


class TestIsInstrumentListed:
    def test_listed_when_symbol_in_markets(self, data_provider, btc_instrument):
        from qubx.connectors.ccxt.utils import instrument_to_ccxt_symbol

        sym = instrument_to_ccxt_symbol(btc_instrument)
        data_provider._exchange_manager.exchange.markets = {sym: {"id": "x"}}
        assert data_provider.is_instrument_listed(btc_instrument) is True

    def test_not_listed_when_symbol_absent(self, data_provider, btc_instrument):
        data_provider._exchange_manager.exchange.markets = {"OTHER/USDT:USDT": {}}
        assert data_provider.is_instrument_listed(btc_instrument) is False

    def test_fail_open_when_markets_empty(self, data_provider, btc_instrument):
        data_provider._exchange_manager.exchange.markets = {}
        assert data_provider.is_instrument_listed(btc_instrument) is True

    def test_fail_open_when_markets_none(self, data_provider, btc_instrument):
        data_provider._exchange_manager.exchange.markets = None
        assert data_provider.is_instrument_listed(btc_instrument) is True

    def test_not_listed_when_market_inactive(self, data_provider, btc_instrument):
        """A present-but-inactive market (e.g. Binance SETTLING / active=False during a
        delisting) is not tradeable -> treat as not listed so the gone-settle path can
        flatten held positions without trying to trade out of a dead market."""
        from qubx.connectors.ccxt.utils import instrument_to_ccxt_symbol

        sym = instrument_to_ccxt_symbol(btc_instrument)
        data_provider._exchange_manager.exchange.markets = {sym: {"id": "x", "active": False}}
        assert data_provider.is_instrument_listed(btc_instrument) is False

    def test_listed_when_market_active_unset(self, data_provider, btc_instrument):
        """Missing/None active flag fails open (treated as listed) -- only an explicit
        active=False marks the market untradeable."""
        from qubx.connectors.ccxt.utils import instrument_to_ccxt_symbol

        sym = instrument_to_ccxt_symbol(btc_instrument)
        data_provider._exchange_manager.exchange.markets = {sym: {"id": "x", "active": None}}
        assert data_provider.is_instrument_listed(btc_instrument) is True


class TestLastQuoteLifecycle:
    """A last quote lives exactly as long as some subscription streams the instrument (Qubx#466).

    Live kept the final tick of an unsubscribed instrument forever; when the universe re-added it
    days later the executor anchored on that price. The simulated provider has always forgotten it.
    """

    @staticmethod
    def _quote(price: float) -> Quote:
        return Quote(time=1234567890, bid=price - 0.5, ask=price + 0.5, bid_size=1.0, ask_size=1.0)

    @staticmethod
    def _eth() -> Instrument:
        return Instrument(
            symbol="ETHUSDT",
            market_type=MarketType.SWAP,
            exchange="TEST",
            base="ETH",
            quote="USDT",
            settle="USDT",
            exchange_symbol="ETHUSDT",
            tick_size=0.01,
            lot_size=0.001,
            min_size=0.001,
        )

    @pytest.fixture
    def provider(self, data_provider):
        with (
            patch.object(data_provider._data_type_handler_factory, "get_handler", return_value=Mock()),
            patch.object(data_provider._subscription_orchestrator, "execute_subscription"),
            patch.object(data_provider._subscription_orchestrator, "execute_unsubscription"),
        ):
            yield data_provider

    def test_unsubscribing_the_last_type_forgets_the_quote(self, provider, btc_instrument):
        provider.subscribe("quote", [btc_instrument])
        provider._last_quotes[btc_instrument] = self._quote(100.0)

        provider.unsubscribe("quote", [btc_instrument])

        assert provider.get_quote(btc_instrument) is None
        assert btc_instrument not in provider._last_quotes

    def test_quote_survives_while_another_type_still_streams(self, provider, btc_instrument):
        provider.subscribe("quote", [btc_instrument])
        provider.subscribe("trade", [btc_instrument])
        quote = self._quote(100.0)
        provider._last_quotes[btc_instrument] = quote

        provider.unsubscribe("trade", [btc_instrument])
        assert provider.get_quote(btc_instrument) is quote

        provider.unsubscribe("quote", [btc_instrument])
        assert provider.get_quote(btc_instrument) is None

    def test_partial_unsubscription_keeps_the_remaining_instruments_quotes(self, provider, btc_instrument):
        eth = self._eth()
        provider.subscribe("trade", [btc_instrument, eth])
        eth_quote = self._quote(10.0)
        provider._last_quotes[btc_instrument] = self._quote(100.0)
        provider._last_quotes[eth] = eth_quote

        # - the remainder is restated through subscribe(reset=True): that must not count as new
        provider.unsubscribe("trade", [btc_instrument])

        assert provider.get_quote(btc_instrument) is None
        assert provider.get_quote(eth) is eth_quote

    def test_a_re_added_instrument_starts_without_a_quote(self, provider, btc_instrument):
        provider.subscribe("quote", [btc_instrument])
        provider.unsubscribe("quote", [btc_instrument])
        # - a tick of the old stream landing after the unsubscribe (or any other leftover)
        provider._last_quotes[btc_instrument] = self._quote(216.88)

        provider.subscribe("quote", [btc_instrument])

        assert provider.get_quote(btc_instrument) is None

    def test_adding_a_type_to_a_streaming_instrument_keeps_its_quote(self, provider, btc_instrument):
        provider.subscribe("quote", [btc_instrument])
        quote = self._quote(100.0)
        provider._last_quotes[btc_instrument] = quote

        provider.subscribe("trade", [btc_instrument])

        assert provider.get_quote(btc_instrument) is quote

    def test_unsubscribing_an_unknown_type_still_forgets_an_unstreamed_quote(self, provider, btc_instrument):
        provider._last_quotes[btc_instrument] = self._quote(100.0)

        provider.unsubscribe("orderbook", [btc_instrument])

        assert provider.get_quote(btc_instrument) is None

    def test_warmup_after_a_re_add_prices_off_the_fetched_bars_not_the_old_tick(self, provider, btc_instrument):
        """Re-add + warmup: the OHLC warmup writes a quote from the last fetched bar's close, stamped
        with the fetch time. With the current (in-progress) bar in the fetch that is the latest trade;
        the tick of the instrument's previous life never gets a say."""
        import numpy as np

        provider.subscribe("quote", [btc_instrument])
        provider._last_quotes[btc_instrument] = self._quote(216.88)  # - last tick before the prune
        provider.unsubscribe("quote", [btc_instrument])

        provider.subscribe("quote", [btc_instrument])  # - re-added days later
        assert provider.get_quote(btc_instrument) is None

        fetch_time = np.datetime64("2026-11-22T00:06:49.300", "ns")
        provider.time_provider.time.return_value = fetch_time
        handler = OhlcDataHandler(
            data_provider=provider, exchange_manager=provider._exchange_manager, exchange_id="TEST"
        )
        bars = [[1, 186.0, 186.5, 185.5, 186.2, 10.0], [2, 186.2, 186.3, 185.8, 185.87, 3.0]]  # - last = current bar
        handler._update_quote(btc_instrument, bars)

        quote = provider.get_quote(btc_instrument)
        assert quote is not None
        assert quote.mid_price() == pytest.approx(185.87)
        assert quote.time == fetch_time.astype("datetime64[ns]").view("int64")
