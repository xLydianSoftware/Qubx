"""A made-up day of coin-settled options: a random walk, a smile, quotes around it and people who trade."""

from dataclasses import replace

import numpy as np
import pandas as pd
from qx import Instrument, Market
from qx.events import marks, merge, quotes, trades
from qx.options import YEAR, greeks, settlements

START = pd.Timestamp("2026-01-05").value
SECOND = 1_000_000_000
DAY = 86_400 * SECOND
PERP = Instrument("DEMO:PERP", tick=0.5, lot=10.0, inverse=True, taker=0.0005, account="BTC", maker=0.0002)
OPTION = Instrument(
    "",
    tick=0.0001,
    tick_from=(0.005, 0.0005),
    lot=0.1,
    taker=0.0003,
    maker=0.0003,
    fee_cap=0.125,
    delivery=0.00015,
    account="BTC",
)


def contracts(expiries: list[int], strikes: list[float]) -> tuple[Instrument, ...]:
    """The perpetual, then for each expiry its future and its calls and puts."""
    out = [PERP]
    for expiry in expiries:
        day = pd.Timestamp(expiry).strftime("%d%b%y").upper()
        out.append(
            Instrument(
                f"DEMO:{day}",
                tick=0.01,
                lot=1.0,
                expiry=expiry,
                account="BTC",
                inverse=True,
                taker=0.0005,
                maker=0.0002,
            )
        )
        for strike in strikes:
            for right, letter in ((1, "C"), (-1, "P")):
                name = f"DEMO:{day}-{strike:g}-{letter}"
                out.append(replace(OPTION, name=name, expiry=expiry, strike=strike, right=right))
    return tuple(out)


def made_up(seed: int = 0, step: int = 10) -> Market:
    """Everything is quoted every `step` seconds; one quote in fifty someone takes. The first expiry is at noon."""
    rng = np.random.default_rng(seed)
    expiries = [START + DAY // 2, START + 9 * DAY, START + 30 * DAY]
    instruments = contracts(expiries, [80_000.0, 90_000.0, 95_000.0, 100_000.0, 105_000.0, 110_000.0, 125_000.0])
    time = START + np.arange(1, 86_400 // step) * step * SECOND
    price = np.round(100_000 * np.exp(np.cumsum(rng.normal(0, 0.5 * np.sqrt(step * SECOND / YEAR), len(time)))), 0)

    parts = [quotes(time, 0, price - 0.5, 1e6, price, 1e6)]
    for i, x in enumerate(instruments):
        if x.expiry is None:
            continue
        now = time[time < x.expiry]
        spot = price[: len(now)]
        if not x.right:
            parts.append(marks(now, i, spot))
            continue
        years = (x.expiry - now) / YEAR
        vol = 0.5 + 0.3 * np.log(x.strike / spot) ** 2 / np.sqrt(years)
        worth = greeks(spot, x.strike, years, vol, x.right).price / spot
        tick = np.where(worth < 0.005, 0.0001, 0.0005)
        bid = np.maximum(np.floor(worth / tick) - 1, 0) * tick
        ask = np.maximum(np.ceil(worth / tick) + 1, 1) * tick
        parts.append(quotes(now, i, bid, np.where(bid > 0, 5.0, 0.0), ask, 5.0))
        taken = np.flatnonzero((rng.random(len(now)) < 0.02) & (bid > 0))
        side = rng.choice([-1, 1], len(taken))
        paid = np.where(side > 0, ask[taken], bid[taken])
        parts.append(trades(now[taken] + SECOND, i, side, paid, rng.integers(1, 80, len(taken)) / 10))
    final = float(price[np.searchsorted(time, expiries[0]) - 1])
    ends = settlements(instruments, {x.name: final for x in instruments if x.expiry == expiries[0]})
    return Market(instruments, merge(*parts), {}, settlements=ends, rates={"BTC": PERP.name})
