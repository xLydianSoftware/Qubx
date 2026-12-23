"""One book over two exchanges with an account on each: paper does what a simulation of the same hours does."""

import shutil
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import qx
from qx.data import About, Fees, Wanted, instruments, settings
from qx.data import lake as lake_files
from qx.live import loop
from qx.live.store import Store
from qx.ops import ts
from replayed import Replayed
from test_data import HOUR, fake, listing, rows  # noqa: F401

HERE, THERE = "BINANCE.UM", "FOO.F"
COINS = ("A", "B", "C")
LEGS = [f"{venue}:{coin}USDT" for coin in COINS for venue in (HERE, THERE)]
START, STOP = pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-05")
COLUMNS = ("funding_rate", "funding_interval_hours")


class Seen(NamedTuple):
    gap: qx.Floats  # per leg: how much more is paid here than there


class Shown(NamedTuple):
    funding: qx.Floats
    fees: qx.Floats
    here: float
    there: float


@dataclass(frozen=True)
class Gap(qx.Strategy[Seen]):
    """Short where the longs pay more, long the same coin on the other exchange; as much as the poorer account bears."""

    def data(self) -> dict[str, qx.Stream]:
        return {"px": qx.bars("1h"), "funding": qx.Stream("funding_1h", "1h", history="2D")}

    def schedule(self) -> qx.Schedule:
        return qx.Every("1h")

    def late(self) -> Literal["skip", "hold"]:
        return "hold"

    def signals(self, d: qx.Market) -> Seen:
        rate = ts.mean(d.funding.funding_rate / d.funding.funding_interval_hours, "6h")
        gap = rate.values[:, 0::2] - rate.values[:, 1::2]
        return Seen(rate.like(np.repeat(gap, 2, axis=1)))

    def decide(self, x: Seen, book: qx.Book, orders: qx.Orders) -> None:
        for i in range(0, len(book.qty), 2):
            side = np.sign(x.gap[i])
            if side * book.qty[i] >= 0 and side != 0:
                qty = side * 0.2 * book.equity.min() / book.mark[i]
                orders.target(i, -qty)
                orders.target(i + 1, qty)

    def shows(self, x: Seen, book: qx.Book) -> Shown:
        return Shown(book.funding, book.fees, book.equity[0], book.equity[1])


CAPITAL = {HERE: 50_000.0, THERE: 30_000.0}
RUN = qx.Run(Gap(), LEGS, capital=CAPITAL, impact=None, fees={THERE: Fees(maker=0.0002, taker=0.0007)})


@pytest.fixture
def lake(fake, monkeypatch):  # noqa: F811
    """Two exchanges with the same coins at nearly the same prices; one pays every 8 hours and one every hour."""
    monkeypatch.setattr(
        instruments, "_snapshot", lambda: [listing(v, f"{c}USDT", c, c) for v in (HERE, THERE) for c in COINS]
    )
    fake.about.clear()
    names, draw = [f"{c}USDT" for c in COINS], np.random.default_rng(5)
    hours = pd.date_range("2024-01-25", "2024-02-06", freq="1h", inclusive="left")
    walk = 100 * np.exp(draw.normal(0, 0.01, (len(COINS), len(hours))).cumsum(axis=1))
    for space, every in (("binance_perp", 8), ("foo_perp", 1)):
        px = rows(names, hours[0], "2024-02-06", "1h", names=())
        px["close"] = (walk * np.exp(draw.normal(0, 0.0005, walk.shape))).ravel()
        px["open"] = px.groupby("symbol").close.shift(1).fillna(100.0)
        px["high"], px["low"] = px[["open", "close"]].max(axis=1), px[["open", "close"]].min(axis=1)
        fake.write(f"{space}.candles_1h", px.assign(volume=1e6), monthly=True)
        rates = rows(names, hours[0], "2024-02-06", "1h", names=("funding_rate",), seed=every)
        rates["funding_rate"] *= 1e-4 * every
        fake.write(f"{space}.funding_1h", rates.assign(funding_interval_hours=float(every)), monthly=True)
        fake.write(f"{space}.funding_payment", rates[rates.timestamp.dt.hour % every == 0], monthly=True)


def on_paper(monkeypatch, path, truth, duration="4D", start=START, **told) -> Store:
    live = Replayed(truth, start.value, **told)
    live.clocked(monkeypatch)
    monkeypatch.setattr(loop, "live_data", lambda: live)
    RUN.paper(str(path), duration)
    assert {"ohlc", "funding"} == set(live.asked)
    return Store(path)


def told(store: Store) -> list[tuple]:
    fills = store.journal("fill")
    return [(f["time"], f["instrument"], f["qty"], f["price"], f["fee"]) for f in fills]


def fills_of(result: qx.Result) -> list[tuple]:
    f = result.fills[result.fills.time < STOP]
    return list(zip(f.time.astype("M8[ns]").astype("i8"), f.instrument, f.qty, f.price, f.fee, strict=True))


def assert_same(mine, his):
    assert len(mine) == len(his) > 50
    for one, other in zip(sorted(mine), sorted(his), strict=True):
        assert one[:2] == other[:2] and one[2:] == pytest.approx(other[2:], rel=1e-9)


@pytest.fixture
def truth(lake):
    return RUN.market(str(START), str(STOP))


def shown(store: Store) -> pd.DataFrame:
    """What it showed at each decision: the funding and fees so far by instrument, and the equity by account."""
    records = {r["time"]: {**r["one"], **r["each"]["funding"]} for r in store.journal("shown")}
    return pd.DataFrame.from_dict(records, orient="index").sort_index()


def test_fills_payments_and_accounts_are_those_of_the_simulation(truth, tmp_path, monkeypatch):
    result = RUN.simulate(str(START), str(STOP))
    store = on_paper(monkeypatch, tmp_path / "a.db", truth, paid=0.5)
    assert_same(told(store), fills_of(result))
    # what was paid so far at every hour, so also at those when a payment and a decision have the same time
    mine, his = shown(store), result.shown
    assert len(mine) == 96
    np.testing.assert_allclose(mine[LEGS], his.funding[LEGS], rtol=1e-9)
    assert (np.diff(mine[LEGS], axis=0) != 0).sum() > 200
    np.testing.assert_allclose(mine[["here", "there"]], np.column_stack([his.here, his.there]), rtol=1e-12)
    account = store.journal("account")[-1]
    assert account["accounts"].keys() == {HERE, THERE}


def test_the_journal_has_the_numbers_of_a_result_by_account(truth, tmp_path, monkeypatch):
    kept = []
    trade = loop.Deciding.trade

    async def ends(self, stop):
        await trade(self, stop)
        kept.append(self.standing(self.venue.now))

    monkeypatch.setattr(loop.Deciding, "trade", ends)
    on_paper(monkeypatch, tmp_path / "a.db", truth, paid=0.5)
    (standing,), result = kept, RUN.simulate(str(START), str(STOP))
    parts = result.pnl(by="account")
    for name in (HERE, THERE):
        its = standing["accounts"][name]
        for part in ("price", "fees", "funding"):
            assert its[part] == pytest.approx(parts[part][name]), (name, part)
        assert its["capital"] == CAPITAL[name] and its["equity"] == pytest.approx(result.equities[name].iloc[-1])
    assert standing["equity"] == pytest.approx(result.equity.iloc[-1])


def test_a_payment_that_is_told_after_the_decision_is_in_the_next_one(truth, tmp_path, monkeypatch):
    result = RUN.simulate(str(START), str(STOP))
    store = on_paper(monkeypatch, tmp_path / "a.db", truth, paid=60.0)
    mine, his = told(store), fills_of(result)
    assert [f[:2] for f in sorted(mine)] == [f[:2] for f in sorted(his)]
    # it sizes by an equity that lacks the last payment
    np.testing.assert_allclose([f[2] for f in sorted(mine)], [f[2] for f in sorted(his)], rtol=1e-3)
    paid = shown(store)[LEGS].to_numpy()
    np.testing.assert_allclose(paid[1:], result.shown.funding[LEGS].to_numpy()[:-1], rtol=1e-3, atol=1e-3)


def test_no_leg_trades_alone_while_one_exchange_is_late(truth, tmp_path, monkeypatch):
    late = {(THERE, START.value + k * HOUR): 45.0 for k in range(1, 97) if k % 5 == 0}
    store = on_paper(monkeypatch, tmp_path / "a.db", truth, later=late, paid=0.5)
    held = store.journal("hold")
    assert [h["time"] for h in held] == [time for _, time in late]
    assert {name.partition(":")[0] for h in held for _, name in h["late"]} == {THERE}
    assert not {o["time"] for o in store.journal("order")} & {h["time"] for h in held}
    legs = defaultdict(dict)
    for time, name, qty, *_ in told(store):
        exchange, _, coin = name.partition(":")
        legs[time, coin][exchange] = qty
    assert len(legs) > 20
    for both in legs.values():
        assert both.keys() == {HERE, THERE} and both[HERE] == pytest.approx(-both[THERE], abs=0.002)


def test_a_run_with_two_accounts_goes_on_where_it_ended(truth, tmp_path, monkeypatch):
    whole = on_paper(monkeypatch, tmp_path / "whole.db", truth, paid=0.5)
    on_paper(monkeypatch, tmp_path / "cut.db", truth, "2D", paid=0.5)
    again = START + pd.Timedelta("2D") + pd.Timedelta("90min")
    cut = on_paper(monkeypatch, tmp_path / "cut.db", truth, "45h", start=again, paid=0.5)
    # the decision at 01:00 passed while nothing ran
    missed = START + pd.Timedelta("49h")
    assert missed.value not in {d["time"] for d in cut.journal("decision")}
    before = lambda store: [f for f in told(store) if f[0] < missed.value]
    assert_same(before(cut), before(whole))
    assert len(told(cut)) > len(before(cut)), "it goes on trading"
    with pytest.raises(ValueError, match="began with"):
        replace(RUN, capital=80_000.0).paper(str(tmp_path / "cut.db"), "1h")


def test_an_exchange_or_an_account_that_is_missing_is_named(truth, tmp_path, monkeypatch):
    live = Replayed(truth, START.value)
    live.clocked(monkeypatch)
    with pytest.raises(LookupError, match="no live data of FOO.F; there are of: BINANCE.UM"):
        RUN.paper(str(tmp_path / "a.db"), "1h")
    monkeypatch.setattr(loop, "live_data", lambda: live)
    with pytest.raises(ValueError, match="no capital for the account FOO.F; there is some for: BINANCE.UM"):
        replace(RUN, capital={HERE: 1.0}).paper(str(tmp_path / "b.db"), "1h")
    with pytest.raises(ValueError, match="on events paper trading has one account"):
        replace(RUN, fills=("quotes", "trades")).paper(str(tmp_path / "c.db"), "1h")


class Recent:
    """What the lake had, from elsewhere."""

    def __init__(self, about):
        self.about = dict(about)

    def tables(self) -> list[str]:
        return sorted(self.about)

    def describe(self, table: str, version: int | str | None) -> About:
        return self.about[table]

    def read(self, table: str, part: str, columns: list[str], wanted: Wanted) -> pa.Table:
        return lake_files.read(table, part, columns, wanted)


def test_history_stands_in_the_lakes_place_and_only_on_paper(truth, fake, tmp_path, monkeypatch):  # noqa: F811
    whole = on_paper(monkeypatch, tmp_path / "lake.db", truth, "1D")
    recent = Recent(fake.about)
    fake.about.clear()
    shutil.rmtree(settings.cache_dir())
    monkeypatch.setattr(Replayed, "history", lambda self: recent)
    assert told(on_paper(monkeypatch, tmp_path / "recent.db", truth, "1D")) == told(whole) != []
    with pytest.raises(LookupError, match="the lake has nothing for 'BINANCE.UM'"):
        RUN.simulate(str(START), str(STOP))


def test_a_simulation_asks_no_live_data(lake, monkeypatch):
    def asked():
        raise AssertionError("a simulation asked for live data")

    monkeypatch.setattr(settings, "live_data", asked)
    assert len(RUN.simulate(str(START), str(START + pd.Timedelta("1D"))).fills)
    RUN.check(str(START), str(STOP))
