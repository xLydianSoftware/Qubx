"""European options on a forward (Black 1976, no interest): prices, greeks, implied volatility, coin settlement.

Everything takes scalars in `decide` and arrays in `signals`. `right` is 1 for a call and -1 for a put, `years` is the
time to expiry, `vol` is per year (0.6 is 60%). Prices are in the currency of the forward; coin-settled venues quote
`price / forward`.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numba import njit, vectorize

from qx.market import Instrument, Settlements

YEAR = 365 * 86_400 * 1_000_000_000  # ns


class Greeks(NamedTuple):
    price: float
    delta: float
    gamma: float
    vega: float  # per 1.00 of volatility
    theta: float  # per year


@njit(cache=True)
def _cdf(x):
    return 0.5 * math.erfc(-x * 0.7071067811865476)


@njit(cache=True)
def _pdf(x):
    return 0.3989422804014327 * math.exp(-0.5 * x * x)


@njit(cache=True)
def black(forward, strike, years, vol, right):
    """One option's price and greeks."""
    spread = vol * math.sqrt(years) if years > 0 else 0.0
    if spread <= 0.0:
        value = right * (forward - strike)
        return Greeks(max(value, 0.0), right * (1.0 if value > 0 else 0.0), 0.0, 0.0, 0.0)
    d1 = math.log(forward / strike) / spread + 0.5 * spread
    price = right * (forward * _cdf(right * d1) - strike * _cdf(right * (d1 - spread)))
    density = _pdf(d1)
    vega = forward * density * math.sqrt(years)
    return Greeks(price, right * _cdf(right * d1), density / (forward * spread), vega, -0.5 * vega * vol / years)


@njit(cache=True)
def _greeks(cells, out):
    for k in range(cells.shape[1]):
        greeks = black(cells[0, k], cells[1, k], cells[2, k], cells[3, k], cells[4, k])
        for g in range(len(out)):
            out[g, k] = greeks[g]


def greeks(forward, strike, years, vol, right) -> Greeks:
    """The same over arrays of any shapes that broadcast."""
    cells = np.stack(np.broadcast_arrays(*(np.asarray(v, float) for v in (forward, strike, years, vol, right))))
    out = np.empty(cells.shape)
    _greeks(cells.reshape(5, -1), out.reshape(5, -1))
    return Greeks(*out)


@vectorize(nopython=True, cache=True)
def implied_vol(price, forward, strike, years, right):
    """The volatility that gives this price. NaN when none does, as for a price below the exercise value."""
    if not (years > 0 and max(right * (forward - strike), 0.0) < price < (forward if right > 0 else strike)):
        return np.nan
    low, high = 0.0, 1.0
    while black(forward, strike, years, high, right).price < price:
        low, high = high, 2 * high
        if high > 1e3:
            return np.nan
    # where vega peaks, from where Newton's steps do not overshoot
    vol = min(max(math.sqrt(2 * abs(math.log(forward / strike)) / years), low + 1e-3), high)
    for _ in range(100):
        now = black(forward, strike, years, vol, right)
        miss = now.price - price
        if miss > 0:
            high = vol
        else:
            low = vol
        step = miss / now.vega if now.vega > 0 else np.inf
        previous, vol = vol, vol - step
        if not low < vol < high:
            vol = 0.5 * (low + high)
        if abs(vol - previous) < 1e-12 * vol:
            break
    return vol


@njit(cache=True)
def years_to(expiry, now):
    return (expiry - now) / YEAR


def settlements(instruments: Sequence[Instrument], prices: dict[str, float]) -> Settlements:
    """
    What contracts pay at expiry. `prices` gives the underlying's delivery price per instrument; an option pays its
    exercise value in coin, a future the delivery price itself.
    """
    rows = []
    for i, x in enumerate(instruments):
        if x.name in prices:
            if x.expiry is None or (strike := x.strike if x.right else 0.0) is None:
                raise ValueError(f"{x.name} has no expiry, or is an option without a strike")
            final = prices[x.name]
            rows.append((x.expiry, i, max(x.right * (final - strike), 0.0) / final if x.right else final))
    return Settlements.of(rows)
