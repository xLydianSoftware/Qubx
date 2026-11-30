"""Market data from the ccxt feed arrives in base units: contract amounts are scaled by contract_size."""

import asyncio
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from qubx.connectors.ccxt.exchanges import OkxFutures
from qubx.connectors.ccxt.handlers.liquidation import LiquidationDataHandler
from qubx.connectors.ccxt.handlers.ohlc import OhlcDataHandler
from qubx.connectors.ccxt.handlers.open_interest import OpenInterestDataHandler
from qubx.connectors.ccxt.handlers.orderbook import OrderBookDataHandler
from qubx.connectors.ccxt.handlers.quote import QuoteDataHandler
from qubx.connectors.ccxt.handlers.trade import TradeDataHandler
from qubx.connectors.ccxt.utils import (
    ccxt_convert_open_interest,
    ccxt_convert_orderbook,
    ccxt_convert_ticker,
    ccxt_convert_trade,
    ccxt_size_scale,
)
from qubx.core.basics import DataType, Instrument, MarketType
from qubx.utils.marketdata.ccxt import ccxt_symbol_to_instrument

OKX_BTC_CT_VAL = 0.01


def _okx_btc_swap_market() -> dict:
    return {
        "id": "BTC-USDT-SWAP",
        "symbol": "BTC/USDT:USDT",
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "baseId": "BTC",
        "quoteId": "USDT",
        "settleId": "USDT",
        "type": "swap",
        "spot": False,
        "margin": False,
        "swap": True,
        "future": False,
        "option": False,
        "contract": True,
        "linear": True,
        "inverse": False,
        "subType": "linear",
        "active": True,
        "taker": 0.0005,
        "maker": 0.0002,
        "contractSize": OKX_BTC_CT_VAL,
        "expiry": None,
        "expiryDatetime": None,
        "strike": None,
        "optionType": None,
        "precision": {"amount": 0.01, "price": 0.1},
        "limits": {
            "amount": {"min": 0.01, "max": None},
            "price": {"min": None, "max": None},
            "cost": {"min": None, "max": None},
        },
        "info": {"instId": "BTC-USDT-SWAP", "ctVal": "0.01", "ctMult": "1"},
        "created": None,
    }


def _swap(exchange: str, symbol: str, base: str, contract_size: float = 1.0, inverse: bool = False) -> Instrument:
    return Instrument(
        symbol=symbol,
        market_type=MarketType.SWAP,
        exchange=exchange,
        base=base,
        quote="USD" if inverse else "USDT",
        settle=base if inverse else "USDT",
        exchange_symbol=symbol,
        tick_size=0.1,
        lot_size=1.0,
        min_size=1.0,
        contract_size=contract_size,
        inverse=inverse,
    )


@pytest.fixture
def offline_okx() -> OkxFutures:
    exchange = OkxFutures()
    exchange.set_markets([_okx_btc_swap_market()])
    return exchange


@pytest.fixture
def okx_btc() -> Instrument:
    return ccxt_symbol_to_instrument("okx", _okx_btc_swap_market())


@pytest.fixture
def data_provider():
    dp = Mock()
    dp.time_provider.time.return_value = np.datetime64("2026-11-30T00:00:00", "ns")
    dp.has_subscription.return_value = False
    dp._last_quotes = {}
    dp.orderbook_limit = None
    return dp


# - venues whose ccxt amounts are already in base units
UNIT_CONTRACT_VENUES = [
    _swap("BINANCE.UM", "BTCUSDT", "BTC"),
    _swap("BYBIT.F", "BTCUSDT", "BTC"),
    _swap("HYPERLIQUID.F", "BTCUSDC", "BTC"),
]


def _ccxt_trade(amount: float, side: str = "buy") -> dict:
    return {"timestamp": 1764460800000, "price": 91000.0, "amount": amount, "side": side}


def _ccxt_book(bids: list, asks: list) -> dict:
    return {"symbol": "BTC/USDT:USDT", "datetime": "2026-11-30T00:00:00Z", "bids": bids, "asks": asks}


class TestSizeScale:
    def test_okx_instrument_carries_ct_val(self, okx_btc):
        assert okx_btc.contract_size == OKX_BTC_CT_VAL
        assert ccxt_size_scale(okx_btc) == OKX_BTC_CT_VAL

    def test_ct_mult_is_part_of_the_scale(self):
        market = _okx_btc_swap_market()
        market["info"]["ctMult"] = "10"
        assert ccxt_size_scale(ccxt_symbol_to_instrument("okx", market)) == pytest.approx(0.1)

    @pytest.mark.parametrize("instrument", UNIT_CONTRACT_VENUES, ids=str)
    def test_unit_contract_venues_are_not_scaled(self, instrument):
        assert ccxt_size_scale(instrument) == 1.0

    def test_inverse_contracts_are_left_in_contracts(self):
        assert ccxt_size_scale(_swap("BINANCE.CM", "BTCUSD", "BTC", contract_size=100.0, inverse=True)) == 1.0


class TestTrades:
    def test_one_okx_btc_contract_arrives_as_001(self, offline_okx, okx_btc, data_provider):
        # - an OKX trades-channel row of one contract, through ccxt's own parser
        raw = {
            "instId": "BTC-USDT-SWAP",
            "tradeId": "1",
            "px": "91000",
            "sz": "1",
            "side": "buy",
            "ts": "1764460800000",
        }
        ccxt_trade = offline_okx.parse_trade(raw, offline_okx.market("BTC/USDT:USDT"))
        assert ccxt_trade["amount"] == 1.0

        channel = Mock()
        TradeDataHandler(data_provider, Mock(), "OKX.F")._process_trade([ccxt_trade], okx_btc, "trade", channel)

        instrument, _, trade, historical = channel.send.call_args[0][0]
        assert instrument is okx_btc and not historical
        assert trade.size == pytest.approx(0.01)
        assert trade.price == 91000.0

    @pytest.mark.parametrize("instrument", UNIT_CONTRACT_VENUES, ids=str)
    def test_unit_contract_venues_unchanged(self, instrument, data_provider):
        channel = Mock()
        TradeDataHandler(data_provider, Mock(), "X")._process_trade([_ccxt_trade(1.5)], instrument, "trade", channel)
        assert channel.send.call_args[0][0][2].size == 1.5

    def test_warmup_trades_are_scaled(self, okx_btc, data_provider):
        em = Mock()
        em.exchange.fetch_trades = AsyncMock(return_value=[_ccxt_trade(3.0), _ccxt_trade(5.0, "sell")])
        data_provider._time_msec_nbars_back.return_value = 0
        channel = Mock()

        asyncio.run(TradeDataHandler(data_provider, em, "OKX.F").warmup({okx_btc}, channel, warmup_period="1h"))

        instrument, dtype, trades, historical = channel.send.call_args[0][0]
        assert dtype == DataType.TRADE and historical
        assert [t.size for t in trades] == pytest.approx([0.03, 0.05])

    def test_converter_default_leaves_amount_alone(self):
        assert ccxt_convert_trade(_ccxt_trade(2.0)).size == 2.0


class TestOrderBook:
    BOOK = _ccxt_book(bids=[[91000.0, 10.0], [90999.9, 20.0]], asks=[[91000.1, 30.0], [91000.2, 40.0]])

    def test_top_level_book_is_scaled(self, okx_btc):
        ob = ccxt_convert_orderbook(self.BOOK, okx_btc, levels=1, tick_size_pct=0)
        assert ob is not None
        assert ob.bids[0] == pytest.approx(0.10) and ob.asks[0] == pytest.approx(0.30)

    def test_aggregated_book_levels_are_scaled(self, okx_btc):
        ob = ccxt_convert_orderbook(self.BOOK, okx_btc, levels=5, tick_size_pct=0)
        assert ob is not None
        assert ob.bids.sum() == pytest.approx(0.30) and ob.asks.sum() == pytest.approx(0.70)
        assert ob.top_bid == 91000.0 and ob.top_ask == 91000.1

    def test_synthetic_quote_from_the_book_is_in_base_units(self, okx_btc, data_provider):
        channel = Mock()
        handler = OrderBookDataHandler(data_provider, Mock(), "OKX.F")
        assert handler._process_orderbook(self.BOOK, okx_btc, "orderbook", channel, depth=1, tick_size_pct=0)
        quote = data_provider._last_quotes[okx_btc]
        assert quote.bid_size == pytest.approx(0.10) and quote.ask_size == pytest.approx(0.30)

    @pytest.mark.parametrize("instrument", UNIT_CONTRACT_VENUES, ids=str)
    def test_unit_contract_venues_unchanged(self, instrument):
        ob = ccxt_convert_orderbook(self.BOOK, instrument, levels=5, tick_size_pct=0)
        assert ob is not None
        assert ob.bids.sum() == pytest.approx(30.0) and ob.asks.sum() == pytest.approx(70.0)


class TestQuotes:
    TICKER = {"datetime": "2026-11-30T00:00:00Z", "bid": 91000.0, "ask": 91000.1, "bidVolume": 7.0, "askVolume": 9.0}

    def test_bid_ask_sizes_are_scaled(self, okx_btc, data_provider):
        em = Mock()
        em.exchange.has = {"watchBidsAsks": True}
        em.exchange.watch_bids_asks = AsyncMock(return_value={"BTC/USDT:USDT": self.TICKER})
        em.exchange.markets = {}
        channel = Mock()
        data_provider._last_quotes = {okx_btc: None}

        config = QuoteDataHandler(data_provider, em, "OKX.F").prepare_subscription("q", "quote", channel, {okx_btc})
        asyncio.run(config.subscriber_func())

        quote = channel.send.call_args[0][0][2]
        assert quote.bid_size == pytest.approx(0.07) and quote.ask_size == pytest.approx(0.09)

    def test_missing_sizes_stay_zero(self):
        quote = ccxt_convert_ticker({**self.TICKER, "bidVolume": None, "askVolume": None}, OKX_BTC_CT_VAL)
        assert quote.bid_size == 0.0 and quote.ask_size == 0.0

    def test_default_scale_leaves_sizes_alone(self):
        quote = ccxt_convert_ticker(self.TICKER)
        assert quote.bid_size == 7.0 and quote.ask_size == 9.0


class TestLiquidations:
    def test_liquidation_quantity_is_scaled(self, okx_btc, data_provider):
        em = Mock()
        em.exchange.watch_liquidations_for_symbols = AsyncMock(
            return_value=[
                {"symbol": "BTC/USDT:USDT", "datetime": "2026-11-30T00:00:00Z", "price": 91000.0, "contracts": 4.0}
            ]
        )
        em.exchange.markets = {}
        channel = Mock()

        config = LiquidationDataHandler(data_provider, em, "OKX.F").prepare_subscription(
            "liq", "liquidation", channel, {okx_btc}
        )
        asyncio.run(config.subscriber_func())

        assert channel.send.call_args[0][0][2].quantity == pytest.approx(0.04)


class TestOpenInterest:
    def test_amount_is_scaled_and_usd_value_kept(self):
        oi = ccxt_convert_open_interest(
            "BTCUSDT",
            {"openInterestAmount": 300.0, "openInterestValue": 273_000.0, "timestamp": 1764460800000},
            OKX_BTC_CT_VAL,
        )
        assert oi.open_interest == pytest.approx(3.0)
        assert oi.open_interest_usd == 273_000.0

    def test_unit_contract_amount_unchanged(self):
        oi = ccxt_convert_open_interest("BTCUSDT", {"openInterestAmount": 300.0, "timestamp": 1764460800000})
        assert oi.open_interest == 300.0

    def test_poll_scales_amount_and_the_usd_fallback(self, okx_btc, data_provider):
        em = Mock()
        em.exchange.fetch_open_interest = AsyncMock(
            return_value={"symbol": "BTC/USDT:USDT", "openInterestAmount": 300.0, "openInterestValue": None}
        )
        em.exchange.fetch_ticker = AsyncMock(return_value={"last": 91000.0})
        em.exchange.market.return_value = _okx_btc_swap_market()
        em.exchange.name = "okx"
        data_provider.get_subscribed_instruments.return_value = [okx_btc]
        data_provider._connection_manager.is_stream_enabled.side_effect = [True, False]
        channel = Mock()

        config = OpenInterestDataHandler(data_provider, em, "OKX.F").prepare_subscription(
            "oi", "open_interest", channel, {okx_btc}
        )
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(config.subscriber_func())

        instrument, _, oi, _ = channel.send.call_args[0][0]
        assert instrument == okx_btc
        assert oi.open_interest == pytest.approx(3.0)
        assert oi.open_interest_usd == pytest.approx(3.0 * 91000.0)


class TestOhlcv:
    def test_bar_volume_is_not_scaled(self, offline_okx, data_provider):
        # - OKX candle: ts, o, h, l, c, vol (contracts), volCcy (coin), volCcyQuote, confirm
        raw = ["1764460800000", "91000", "91100", "90900", "91050", "628", "6.28", "571480", "1"]
        ohlcv = offline_okx.parse_ohlcv(raw, offline_okx.market("BTC/USDT:USDT"))
        assert ohlcv[5] == pytest.approx(6.28)

        bar = OhlcDataHandler(data_provider, Mock(), "OKX.F")._convert_ohlcv_to_bar(ohlcv)
        assert bar.volume == pytest.approx(6.28)
