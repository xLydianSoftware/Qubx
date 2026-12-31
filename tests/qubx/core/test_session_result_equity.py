import pandas as pd
import pytest

from qubx.core.metrics import TradingSessionResult, _transfer_offsets, split_cumulative_pnl
from qubx.utils.results import _capital_from_meta

INDEX = pd.date_range("2026-01-01", periods=4, freq="1h")


def _transfers(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index("timestamp")


def test_off_grid_transfer_lands_on_next_bar():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 100.0,
                "to_amount": 100.0,
                "status": "completed",
            }
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [0.0, 0.0, 100.0, 100.0]
    assert list(_transfer_offsets(tl, "A", INDEX)) == [0.0, 0.0, -100.0, -100.0]


def test_two_transfers_in_one_bar_sum():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 100.0,
                "to_amount": 100.0,
                "status": "completed",
            },
            {
                "timestamp": pd.Timestamp("2026-01-01 01:30"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 50.0,
                "to_amount": 50.0,
                "status": "completed",
            },
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [0.0, 0.0, 150.0, 150.0]


def test_transfer_before_first_bar_counts_from_the_start():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2025-12-31 23:00"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 10.0,
                "to_amount": 10.0,
                "status": "completed",
            }
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [10.0, 10.0, 10.0, 10.0]


def test_transfer_after_last_bar_is_ignored():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-02 00:00"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 10.0,
                "to_amount": 10.0,
                "status": "completed",
            }
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [0.0, 0.0, 0.0, 0.0]


def test_non_completed_transfers_excluded():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 100.0,
                "to_amount": 100.0,
                "status": "pending",
            },
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 7.0,
                "to_amount": 7.0,
                "status": "failed",
            },
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [0.0, 0.0, 0.0, 0.0]


def test_converted_transfer_credits_destination_amount():
    tl = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 100.0,
                "to_amount": 99.0,
                "status": "completed",
            }
        ]
    )
    assert list(_transfer_offsets(tl, "B", INDEX)) == [0.0, 0.0, 99.0, 99.0]
    assert list(_transfer_offsets(tl, "A", INDEX)) == [0.0, 0.0, -100.0, -100.0]


def test_capital_by_exchange_round_trips():
    meta = {"capital": 100_000.0, "capital_by_exchange": '{"BINANCE.UM": 60000.0, "HYPERLIQUID.F": 40000.0}'}
    assert _capital_from_meta(meta, ["BINANCE.UM", "HYPERLIQUID.F"]) == {
        "BINANCE.UM": 60_000.0,
        "HYPERLIQUID.F": 40_000.0,
    }


def test_legacy_scalar_capital_splits_evenly():
    meta = {"capital": 100_000.0}
    assert _capital_from_meta(meta, ["BINANCE.UM", "HYPERLIQUID.F"]) == {
        "BINANCE.UM": 50_000.0,
        "HYPERLIQUID.F": 50_000.0,
    }


def test_single_exchange_capital_stays_scalar():
    assert _capital_from_meta({"capital": 100_000.0}, ["BINANCE.UM"]) == 100_000.0


def test_malformed_capital_by_exchange_falls_back_to_even_split():
    meta = {"capital": 100_000.0, "capital_by_exchange": "not-json"}
    assert _capital_from_meta(meta, ["A", "B"]) == {"A": 50_000.0, "B": 50_000.0}


def _two_venue_result(capital, transfers: pd.DataFrame | None = None) -> TradingSessionResult:
    idx = INDEX
    portfolio = pd.DataFrame(
        {
            "BINANCE.UM:BTCUSDT_PnL": [0.0, 10.0, 10.0, 10.0],
            "BINANCE.UM:BTCUSDT_Commissions": [0.0, 1.0, 0.0, 0.0],
            "BINANCE.UM:BTCUSDT_Value": [1000.0, 1000.0, 1000.0, 1000.0],
            "HYPERLIQUID.F:BTCUSDC_PnL": [0.0, -10.0, -10.0, -10.0],
            "HYPERLIQUID.F:BTCUSDC_Commissions": [0.0, 1.0, 0.0, 0.0],
            "HYPERLIQUID.F:BTCUSDC_Value": [-1000.0, -1000.0, -1000.0, -1000.0],
        },
        index=idx,
    )
    return TradingSessionResult(
        id=0,
        name="t",
        start=idx[0],
        stop=idx[-1],
        exchanges=["BINANCE.UM", "HYPERLIQUID.F"],
        instruments=[],
        capital=capital,
        base_currency="USDT",
        commissions=None,
        portfolio_log=portfolio,
        executions_log=pd.DataFrame(),
        signals_log=pd.DataFrame(),
        targets_log=pd.DataFrame(),
        strategy_class="test",
        transfers_log=transfers,
    )


def _assert_reconciles(result: TradingSessionResult) -> None:
    per_exchange = result.get_equity_per_exchange().sum(axis=1)
    pd.testing.assert_series_equal(per_exchange, result.get_equity(), check_names=False)


def test_per_exchange_equity_reconciles_in_memory():
    _assert_reconciles(_two_venue_result({"BINANCE.UM": 50_000.0, "HYPERLIQUID.F": 50_000.0}))


def test_per_exchange_equity_reconciles_after_legacy_scalar_load():
    capital = _capital_from_meta({"capital": 100_000.0}, ["BINANCE.UM", "HYPERLIQUID.F"])
    _assert_reconciles(_two_venue_result(capital))


def test_transfer_moves_capital_from_source_to_destination_venue():
    # Sum-equals-total is tautological here (the two legs are exact negatives), so it holds even
    # if the transfer is misaligned or dropped — the with/without comparison is what catches that.
    transfer_amount = 5_000.0
    transfers = _transfers(
        [
            {
                "timestamp": pd.Timestamp("2026-01-01 01:02"),
                "from_exchange": "BINANCE.UM",
                "to_exchange": "HYPERLIQUID.F",
                "amount": transfer_amount,
                "to_amount": transfer_amount,
                "status": "completed",
            }
        ]
    )
    result = _two_venue_result({"BINANCE.UM": 50_000.0, "HYPERLIQUID.F": 50_000.0}, transfers)
    _assert_reconciles(result)

    with_transfers = result.get_equity_per_exchange()
    without_transfers = result.get_equity_per_exchange(with_transfers=False)
    source_effect = (with_transfers["BINANCE.UM"] - without_transfers["BINANCE.UM"]).iloc[-1]
    dest_effect = (with_transfers["HYPERLIQUID.F"] - without_transfers["HYPERLIQUID.F"]).iloc[-1]
    assert source_effect == pytest.approx(-transfer_amount)
    assert dest_effect == pytest.approx(transfer_amount)


def test_per_exchange_equity_reconciles_after_slicing():
    result = _two_venue_result({"BINANCE.UM": 50_000.0, "HYPERLIQUID.F": 50_000.0})
    _assert_reconciles(result[INDEX[1] :])


def test_first_commission_after_empty_rows_is_kept():
    running = pd.DataFrame(
        {"X:A_PnL": [float("nan"), 0.0, 3.0, 3.0], "X:A_Commissions": [float("nan"), 5.0, 7.0, 7.0]}, INDEX
    )
    split = split_cumulative_pnl(running)
    assert split["X:A_Commissions"].tolist()[1:] == [5.0, 2.0, 0.0]
    assert split["X:A_PnL"].sum() == 3.0
    assert split.iloc[0].isna().all()


def test_split_keeps_the_change_over_a_gap():
    running = pd.DataFrame({"X:A_PnL": [1.0, float("nan"), 4.0, 6.0]}, INDEX)
    assert split_cumulative_pnl(running)["X:A_PnL"].fillna(0.0).tolist() == [1.0, 0.0, 3.0, 2.0]


@pytest.mark.parametrize("cut", range(4))
def test_slice_continues_the_equity_of_the_whole(cut: int):
    log = pd.DataFrame(
        {
            "X:A_PnL": [1.0, 10.0, -4.0, 2.0],
            "X:A_Commissions": [5.0, 2.0, 0.0, 1.0],
            "X:A_Funding": [0.5, 0.7, 0.7, 1.0],
        },
        INDEX,
    )
    none = pd.DataFrame(index=INDEX[:0])
    whole = TradingSessionResult(
        0, "x", INDEX[0], INDEX[-1], ["X"], [], 1000.0, "USDT", None, log, none, none, none, "x"
    )
    part = whole[INDEX[cut] :]
    pd.testing.assert_series_equal(part.equity, whole.equity.iloc[cut:], check_freq=False)
    assert part.portfolio_log["X:A_Commissions"].sum() == log["X:A_Commissions"].iloc[cut:].sum()
    paid_before = log["X:A_Funding"].iloc[cut - 1] if cut else 0.0
    assert part.portfolio_log["X:A_Funding"].iloc[-1] == pytest.approx(1.0 - paid_before)


@pytest.mark.parametrize("moved_at", ["2026-01-01 00:30", "2026-01-01 01:30", "2026-01-01 02:00", "2026-01-01 02:30"])
@pytest.mark.parametrize("cut", range(4))
def test_slice_continues_the_equity_of_each_exchange(cut: int, moved_at: str):
    log = pd.DataFrame(
        {
            "A:X_PnL": [1.0, 10.0, -4.0, 2.0],
            "A:X_Commissions": [5.0, 2.0, 0.0, 1.0],
            "B:X_PnL": [0.0, -3.0, 5.0, 1.0],
            "B:X_Commissions": [0.0, 1.0, 1.0, 0.0],
        },
        INDEX,
    )
    moved = _transfers(
        [
            {
                "timestamp": pd.Timestamp(moved_at),
                "from_exchange": "A",
                "to_exchange": "B",
                "amount": 100.0,
                "to_amount": 100.0,
                "status": "completed",
            }
        ]
    )
    none = pd.DataFrame(index=INDEX[:0])
    capital = {"A": 600.0, "B": 400.0}
    whole = TradingSessionResult(
        0,
        "x",
        INDEX[0],
        INDEX[-1],
        ["A", "B"],
        [],
        capital,
        "USDT",
        None,
        log,
        none,
        none,
        none,
        "x",
        transfers_log=moved,
    )
    part = whole[INDEX[cut] :]
    pd.testing.assert_frame_equal(
        part.get_equity_per_exchange(), whole.get_equity_per_exchange().iloc[cut:], check_freq=False
    )
