"""One description of a run says what `load`, `simulate` and `sweep` are told by hand."""

import inspect
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import pytest
import qx
from given import given
from qx import Stream, ta
from qx.schedule import Every
from test_data import BOTH, fake  # noqa: F401
from test_paper import walk  # noqa: F401

START, STOP = "2024-02-01", "2024-02-02"


@dataclass(frozen=True)
class Swing(qx.Strategy):
    size: float = 10.0

    def data(self):
        return {"px": Stream("ohlc", "1min", ("open", "high", "low", "close"), history="1D")}

    def schedule(self):
        return Every("1h")

    def signals(self, d):
        return given(up=d.px.close - d.px.close.shift(60))

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            if np.isfinite(x.up[i]):
                orders.target(i, self.size * np.sign(x.up[i]))


class Foresight(Swing):
    def signals(self, d):
        return given(up=d.px.close - d.px.close.values[-1].mean())


class Pair(NamedTuple):
    close: qx.Panel
    fixed: np.ndarray


class Idle(Swing):
    def signals(self, d):
        return given(up=d.px.close * np.nan)


class Waits(Swing):
    def decide(self, x, book, orders):
        pass


def test_a_run_is_load_and_simulate(walk):  # noqa: F811
    run = qx.Run(Swing(), BOTH, 50_000, impact=None, settings={"spread_bps": 2.0})
    market = qx.load(Swing().data(), BOTH, START, STOP)
    by_hand = qx.simulate(Swing(), market, START, STOP, capital=50_000, spread_bps=2.0)
    result = run.simulate(START, STOP)
    pd.testing.assert_frame_equal(result.fills, by_hand.fills)
    pd.testing.assert_series_equal(result.equity, by_hand.equity)
    table = run.sweep({"size": [5.0, 10.0]}, START, STOP)
    assert table.price.tolist() == pytest.approx([result.metrics.price / 2, result.metrics.price])


def test_a_universe_may_be_a_function_of_the_strategy(walk, tmp_path):  # noqa: F811
    @dataclass(frozen=True)
    class Few(Swing):
        coins: int = 1

    asked = []

    def first(strategy, start, stop):
        asked.append((strategy.coins, start, stop))
        return BOTH[: strategy.coins]

    run = qx.Run(Few(), first, impact=None)
    assert run.market(START, STOP).names == tuple(BOTH[:1]) and asked == [(1, START, STOP)]
    alone = [qx.Run(Few(), BOTH[:n], impact=None).simulate(START, STOP).metrics.price for n in (1, 2)]
    assert run.simulate(START, STOP).metrics.price == alone[0]
    table = run.sweep({"coins": [1, 2]}, START, STOP)
    assert table.price.tolist() == pytest.approx([alone[1]] * 2), "one market, with what the largest needs"
    with pytest.raises(ValueError, match="cannot hold universe, a function"):
        run.save(tmp_path / "no.yaml")
    with pytest.raises(ValueError, match="give universe as names"):
        run.paper("x.db", "1h")


def test_impact_is_a_coefficient(walk):  # noqa: F811
    once, twice = (qx.Run(Swing(), BOTH, impact=c).simulate(START, STOP) for c in (1.0, 2.0))
    assert len(once.fills) and not len(once.refused)
    assert twice.metrics.slippage == pytest.approx(2 * once.metrics.slippage)


def test_check_tells_when_the_history_is_too_short_for_the_signals(walk):  # noqa: F811
    @dataclass(frozen=True)
    class Slow(Swing):
        history: str = "1D"

        def data(self):
            return {"px": Stream("ohlc", "1min", ("open", "high", "low", "close"), history=self.history)}

        def signals(self, d):
            return given(up=d.px.close - ta.ema(d.px.close, 50))

    assert "long enough" in qx.Run(Slow(), BOTH).check(START, STOP)["history"]
    assert "too short in data(): " in qx.Run(Slow(history="1h"), BOTH).check(START, STOP)["history"]
    assert "up for 2 of 2" in qx.Run(Slow(history="1h"), BOTH).check(START, STOP)["history"]


def test_check_tells_what_would_spoil_a_long_run(walk):  # noqa: F811
    about = qx.Run(Swing(), BOTH).check(START, STOP)
    assert about["instruments"] == 2 and about["fills"] > 10 and "is used from" in about["px"]
    with pytest.raises(ValueError, match="see the future"):
        qx.Run(Foresight(), BOTH).check(START, STOP)
    with pytest.raises(ValueError, match="every order in .* was refused: .* x beyond the leverage"):
        qx.Run(Swing(), BOTH, settings={"leverage": 1e-6}).check(START, STOP)
    with pytest.raises(ValueError, match="up never has a value"):
        qx.Run(Idle(), BOTH).check(START, STOP)
    slow = qx.Run(Waits(), BOTH).check(START, STOP)
    assert "no order was sent" in slow["fills"] and "long enough" in slow["history"]
    with pytest.raises(ValueError, match="give check\\(\\) a longer time"):
        qx.Run(Swing(), BOTH).check("2024-02-01 00:10", "2024-02-01 00:20")


def test_a_run_without_prices_is_an_error_and_one_whose_prices_end_early_warns(walk, caplog):  # noqa: F811
    run = qx.Run(Swing(), BOTH, impact=None)
    market = run.market(START, STOP)
    with pytest.raises(ValueError, match="no prices of any instrument in 2025"):
        qx.simulate(Swing(), market, "2025-01-01", "2025-02-01")
    with pytest.raises(ValueError, match="is not before the stop"):
        run.simulate(STOP, START)
    with pytest.raises(ValueError, match="is not before the stop"):
        run.check(STOP, START)
    assert not caplog.records
    qx.simulate(Swing(), market, START, "2024-03-01")
    assert "prices end at 2024-02-02 00:00:00, long before" in caplog.text


def test_check_refuses_a_stream_without_rows(walk, monkeypatch):  # noqa: F811
    table = qx.Run(Swing(), BOTH).market(START, STOP).px
    monkeypatch.setattr(type(table.columns), "used", ())
    monkeypatch.setattr(type(table), "rows", lambda self: qx.Rows(np.empty(0), np.empty(0), {"close": np.empty(0)}))
    with pytest.raises(ValueError, match="no data in .* for: px.close"):
        qx.Run(Swing(), BOTH).check(START, STOP)


def test_the_result_of_a_chain_says_its_stages(walk):  # noqa: F811
    chain = qx.chain.Chain(streams=Swing().data(), every="1h", signal=lambda d: d.px.close * 0 + 1)
    result = qx.Run(chain, BOTH).simulate(START, STOP)
    assert str(chain) in repr(result)


def test_capital_by_exchange_is_an_account_each(walk):  # noqa: F811
    exchange = BOTH[0].partition(":")[0]
    alone = qx.Run(Swing(), BOTH).simulate(START, STOP)
    shared = qx.Run(Swing(), BOTH, capital={exchange: 100_000.0, "ELSEWHERE": 5.0}).simulate(START, STOP)
    assert list(shared.equities) == [exchange, "ELSEWHERE"] and (shared.equities["ELSEWHERE"] == 5).all()
    np.testing.assert_allclose(shared.equities[exchange], alone.equity)
    with pytest.raises(ValueError, match="no capital for the account BINANCE.UM; there is some for: ELSEWHERE"):
        qx.Run(Swing(), BOTH, capital={"ELSEWHERE": 5.0}).simulate(START, STOP)


def test_only_a_run_on_bars_has_to_name_data():
    class Blind(Swing):
        def data(self):
            return {}

    qx.Run(Blind(), BOTH, fills=("quotes", "trades"))
    with pytest.raises(ValueError, match="names no data"):
        qx.Run(Blind(), BOTH)


def test_signals_are_what_decide_reads(walk):  # noqa: F811
    run = qx.Run(Swing(), BOTH)
    up = run.signals(START, STOP).up
    assert len(up.end) == 24 and up.end[-1] == pd.Timestamp(STOP).value
    close = run.market(START, STOP).px.close
    np.testing.assert_array_equal(up.values, (close - close.shift(60)).at(up.end).values)


def test_signals_of_pandas_are_refused_with_what_to_write(walk):  # noqa: F811
    @dataclass(frozen=True)
    class Pandas(Swing):
        one: bool = False

        def signals(self, d):
            frame = d.px.close.frame().pct_change()
            return given(up=frame.iloc[:, 0] if self.one else frame)

    for one, kind in ((False, "DataFrame"), (True, "Series")):
        with pytest.raises(TypeError, match=rf"'up' is a pandas {kind}: .* d.px.close.like\(up.to_numpy\(\)\)"):
            qx.Run(Pandas(one=one), BOTH).simulate(START, STOP)


def test_forgotten_history_is_named_when_nothing_trades(walk):  # noqa: F811
    @dataclass(frozen=True)
    class Forgot(Swing):
        def data(self):
            return {"px": qx.bars("1min")}

        def signals(self, d):
            return given(up=ta.sma(d.px.close, 1440) - d.px.close)

    with pytest.raises(ValueError, match=r"up never has a value: is the history in data\(\) long enough"):
        qx.Run(Forgot(), BOTH).check(START, "2024-02-01 12:00")


def test_a_run_says_what_to_write_instead():
    class Louder(Swing):
        size = 20.0

    with pytest.raises(TypeError, match=r"Louder.size has no type, so it is ignored: size: float = 20.0"):
        Louder().check()
    with pytest.raises(ValueError, match="no setting is called 'spread'; there are: leverage"):
        qx.Run(Swing(), BOTH, settings={"spread": 1.0})
    with pytest.raises(TypeError, match=r"such as Swing\(\)"):
        qx.Run(Swing, BOTH)  # ty: ignore[invalid-argument-type]  the error is the test
    with pytest.raises(ValueError, match="names no data"):
        qx.Run(qx.Strategy(), BOTH)
    with pytest.raises(ValueError, match="no capital for the account"):
        qx.Run(Swing(), BOTH, capital={"a": 1.0}).paper("x.db", "1h")
    with pytest.raises(ValueError, match="live there are these events"):
        qx.Run(Swing(), BOTH, fills=("quotes",)).paper("x.db", "1h")

    assert inspect.signature(qx.Run).parameters["impact"].default == "usual", "as help shows it"
    with pytest.raises(ValueError, match="impact is 'much'; it can be 'usual'"):
        qx.Run(Swing(), BOTH, impact=cast(Any, "much"))
    with pytest.raises(ValueError, match="leave out impact"):
        qx.Run(Swing(), BOTH, fills=("quotes",), impact=1.0)
    assert qx.Run(Swing(), BOTH, fills=("quotes",)).impact is None
    with pytest.raises(ValueError, match=r"write Run\(\.\.\., impact=\.\.\.\)"):
        qx.Run(Swing(), BOTH, settings={"impact_bps": None})
    with pytest.raises(ValueError, match="on events an order has a way to go"):
        qx.Run(Swing(), BOTH, fills=("quotes", "trades"), latency=None).paper("x.db", "1h")


def test_a_sweep_names_the_parameters_there_are(walk):  # noqa: F811
    with pytest.raises(TypeError, match="Swing has no parameter sise; it has: size"):
        qx.Run(Swing(), BOTH).sweep({"sise": [1.0]}, START, STOP)


def test_a_result_says_first_what_it_cost(walk):  # noqa: F811
    assert repr(qx.Run(Swing(), BOTH, impact=None).simulate(START, STOP)).startswith("no slippage")
    assert "refused:" not in repr(qx.Run(Swing(), BOTH).simulate(START, STOP))
    early = repr(qx.Run(Swing(), BOTH).simulate("2024-01-20", "2024-01-21"))
    assert "orders refused: their spread or impact was unknown" in early.splitlines()[0]


def test_a_run_comes_back_from_its_file(tmp_path):
    fees = {"BINANCE.UM": qx.Fees(0.0, np.float64(0.001))}
    run = qx.Run(Swing(size=3.0), BOTH, 5e4, latency=("200ms", "50ms"), fees=fees, settings={"spread_bps": 2.0})
    run.save(tmp_path / "swing.yaml")
    assert qx.Run.load(tmp_path / "swing.yaml") == run
    text = (tmp_path / "swing.yaml").read_text()
    (tmp_path / "typo.yaml").write_text(text.replace("latency:", "latencey:"))
    with pytest.raises(ValueError, match="a run has no latencey; it has: strategy, universe"):
        qx.Run.load(tmp_path / "typo.yaml")
    (tmp_path / "typo.yaml").write_text(text.replace("size:", "sise:"))
    with pytest.raises(TypeError, match="it has: size"):
        qx.Run.load(tmp_path / "typo.yaml")
    with pytest.raises(ValueError, match="cannot hold settings.spread_bps, a Panel"):
        spread = qx.Panel(np.ones((1, 2)), np.array([0]), tuple(BOTH))
        qx.Run(Swing(), BOTH, settings={"spread_bps": spread}).save(tmp_path / "no.yaml")


def test_a_result_comes_back_from_its_folder(walk, tmp_path):  # noqa: F811
    run = qx.Run(Swing(), BOTH)
    result = run.simulate(START, STOP)
    result.save(tmp_path / "a")
    again = qx.Result.load(tmp_path / "a")
    pd.testing.assert_frame_equal(again.fills, result.fills)
    pd.testing.assert_frame_equal(again.equities, result.equities)
    assert asdict(again.metrics) == pytest.approx(asdict(result.metrics), nan_ok=True)
    assert again.about == result.about
    assert again.about and again.about["data"].keys() >= {"binance_perp.candles_1m"} and "qx" in again.about["code"]
    assert qx.Run.load(tmp_path / "a") == run
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "a")
    with pytest.raises(ValueError, match="simulate with qx.Run"):
        qx.simulate(Swing(), run.market(START, STOP), START, STOP).save(tmp_path / "b")


def test_two_runs_side_by_side(walk, tmp_path):  # noqa: F811
    a, b = (qx.Run(Swing(size), BOTH).simulate(START, STOP) for size in (10.0, 20.0))
    a.save(tmp_path / "a")
    same = qx.compare(tmp_path / "a", a)
    assert same.fills.same.all() and not len(same.settings) and "set the same" in repr(same)
    other = qx.compare(tmp_path / "a", b)
    assert other.settings.loc["run.parameters.size"].tolist() == [10.0, 20.0]
    assert not other.fills.same.any() and len(other.fills) == len(a.fills)
    gain = b.equity.iloc[-1] - a.equity.iloc[-1]
    assert other.pnl.change.sum() == pytest.approx(gain)
    assert "run.parameters.size" in repr(other)


def test_a_delay_that_bars_cannot_show_warns(walk, caplog):  # noqa: F811
    at_once = qx.Run(Swing(), BOTH).simulate(START, STOP)
    assert not caplog.records
    for latency, same in (("20s", True), ("21s", False), ("1min", False)):
        r = qx.Run(Swing(), BOTH, latency=latency).simulate(START, STOP)
        assert "is within a bar of 0 days 00:01:00" in caplog.text
        assert r.equity.equals(at_once.equity) == same
        caplog.clear()
    later = qx.Run(Swing(), BOTH, latency="61s").simulate(START, STOP)
    assert not caplog.records and not later.equity.equals(at_once.equity)
