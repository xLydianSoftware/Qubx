"""
Indicators in a chain, `ta.atr(U.ohlc(), 14)`: those of `qx.ta`. Lengths are numbers of bars. `smoother`: "sma", "ema"
or "rma", which is Wilder's.
"""

from collections.abc import Callable
from typing import NoReturn

import qx.ta as over
from qx.chains.expression import Call, Expr, Said
from qx.chains.fields import Bars, bar_of
from qx.chains.values import Value, over_time, together
from qx.panel import Panel, Table

# after how many periods the first values of an average weigh nothing any more
SETTLES = {"sma": 1, "ema": 6, "rma": 12}


def sma(x: Expr, period: int) -> Expr:
    return _call("sma", lambda p: over.sma(p, period), (x,), (period,), period)


def ema(x: Expr, period: int) -> Expr:
    return _call("ema", lambda p: over.ema(p, period), (x,), (period,), period * SETTLES["ema"])


def rma(x: Expr, period: int) -> Expr:
    return _call("rma", lambda p: over.rma(p, period), (x,), (period,), period * SETTLES["rma"])


def highest(x: Expr, period: int) -> Expr:
    return _call("highest", lambda p: over.highest(p, period), (x,), (period,), period)


def lowest(x: Expr, period: int) -> Expr:
    return _call("lowest", lambda p: over.lowest(p, period), (x,), (period,), period)


def std(x: Expr, period: int, ddof: int = 0) -> Expr:
    return _call("std", lambda p: over.std(p, period, ddof), (x,), (period, ddof), period)


def rsi(x: Expr, period: int = 14, smoother: str = "ema") -> Expr:
    average = _average(smoother)
    return _call("rsi", lambda p: over.rsi(p, period, average), (x,), (period, smoother), period * SETTLES[smoother])


def atr(bars: Bars, period: int = 14, smoother: str = "sma", percentage: bool = False) -> Expr:
    """Of whole bars. `percentage`: in percent of the close."""
    average = _average(smoother)

    def how(high: Panel, low: Panel, close: Panel) -> Panel:
        out = over.atr(Table("bars", {"high": high, "low": low, "close": close}), period, average)
        return 100 * out / close if percentage else out

    said = (period, smoother, *([Said("percentage=True")] if percentage else []))
    return _call("atr", how, (bars.high, bars.low, bars.close), said, period * SETTLES[smoother])


def _average(smoother: str) -> Callable[..., Panel]:
    if smoother not in SETTLES:
        raise ValueError(f"smoother={smoother!r}: it can be {', '.join(SETTLES)}")
    return getattr(over, smoother)


def _call(name: str, how: Callable[..., Panel], of: tuple[Expr, ...], said: tuple[object, ...], bars: int) -> Expr:
    def worth(*values: Value) -> Panel:
        return how(*(over_time(v, f"ta.{name}") for v in together(values)))

    # a bar more, as a true range begins at the close before
    return Call(f"ta.{name}", worth, of, said, (bars + 1) * bar_of(of[0]))


def __getattr__(name: str) -> NoReturn:
    raise AttributeError(f"ta has no {name!r}; it has: atr, ema, highest, lowest, rma, rsi, sma, std")
