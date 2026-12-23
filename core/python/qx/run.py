"""Lets a strategy and the engine take turns: the engine runs to the next event, the strategy answers with orders."""

import ctypes
from functools import cache
from typing import Any

import llvmlite.binding as llvm
import numpy as np
from numba import jit, njit, types
from numba.core.errors import TypingError

from qx._kernel import Kernel, addresses
from qx.compiled import prepare
from qx.membership import Rule, confine
from qx.mistakes import in_words
from qx.orders import Book, Event, Fill, News, Orders
from qx.panel import Panel, Rows
from qx.shown import Shown, recorded
from qx.strategy import AnyStrategy, bundle, callbacks

# kinds from here on are streams, mirrored in src/rows.rs
STREAMS = 32
DONE, DECIDE, FILL, DATA, ORDER = range(5)
ERRORS = {
    -1: IndexError("a command names an instrument or account that does not exist, or mixes currencies"),
    -2: RuntimeError("the engine panicked, which is a bug in it; its message is on stderr"),
}

llvm.add_symbol("qx_advance", addresses()[0])
_advance = types.ExternalFunction("qx_advance", types.int64(types.int64))
advance = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64)(addresses()[0])


def in_rows(read: dict[str, Any], woken: list[Rows]) -> tuple[Any, list[tuple[np.ndarray, np.ndarray]]]:
    """
    The `x` of `decide`, which cannot write to it, and per panel, in bytes, its cells and the row that `x` shows, to be
    filled in.

    `woken`: the streams that wake the strategy, in the order of their kinds.
    """
    rows = []

    def shown(value: Any) -> Any:
        if isinstance(value, Panel):
            cells = np.ascontiguousarray(value.values) if value.values.dtype == bool else value.floats()
            now = np.full(value.shape[1], False if cells.dtype == bool else np.nan)
            rows.append((cells.view(np.uint8), now.view(np.uint8)))
            value = now
        elif isinstance(value, Rows):
            kind = next((k for k, rows in enumerate(woken, STREAMS) if rows is value), -1)
            own = {"kind": kind, "time": value.time, "instrument": value.instrument}
            if twice := own.keys() & value.columns.keys():
                raise ValueError(f"a stream has a column {min(twice)!r}, which every row has: name the ones you need")
            value = bundle("Rows", own | value.columns)
        if hasattr(value, "_fields"):
            return type(value)(*map(shown, value))
        if isinstance(value, np.ndarray):
            value = value.view()
            value.flags.writeable = False
        return value

    x = bundle("Signals", {name: shown(value) for name, value in read.items()})
    return x, rows


def at_one_time(read: dict[str, Any]) -> Any:
    """The `x` of a single decision, whose row the signals have."""
    x, rows = in_rows(read, [])
    for cells, now in rows:
        now[:] = cells[0]
    return x


def _loop_over(advance):
    # `state` goes to every callback: `*state` would copy all arguments, 50 ns an event
    def loop(engine, decide, on_fill, on_data, on_order, shows, desk, me, x, book, orders, state, seen, rule):
        fill_ref, fill_num, data_ref, data_num, order_ref = desk
        while True:
            event = advance(engine)
            if event == DATA:
                if on_data is not None:
                    data = Event(data_ref[0], data_ref[1], data_ref[2], data_num[0], data_num[1], data_ref[3])
                    on_data(me, data, x, book, orders, state)
            elif event == DECIDE:
                if decide is not None:
                    decide(me, x, book, orders, state)
                    if shows is not None:
                        shows(me, x, book, *seen)
            elif event == FILL:
                if on_fill is not None:
                    fill = Fill(fill_ref[0], fill_num[0], fill_num[1], fill_ref[1], fill_ref[2])
                    on_fill(me, fill, x, book, orders, state)
            elif event == ORDER:
                if on_order is not None:
                    news = News(order_ref[0], order_ref[1], order_ref[2])
                    on_order(me, news, x, book, orders, state)
            else:
                return event
            if rule is not None:
                confine(orders, book, x.members_, rule[0], rule[1], event == DECIDE)

    return loop


_plain_loop = _loop_over(advance)
_compiled_loop = njit(nogil=True)(_loop_over(_advance))


@cache
def _decides(decide):
    """A `decide` without a state, for the loop, which gives one to all."""
    return decide and (lambda me, x, book, orders, state: decide(me, x, book, orders))


@cache
def _hears(hear):
    """The same for the callbacks that are told something."""
    return hear and (lambda me, what, x, book, orders, state: hear(me, what, x, book, orders))


def in_hand(kernel: Kernel) -> tuple[Book, Orders]:
    """What a callback gets. The kernel takes the orders as soon as it runs again."""
    desk = kernel.desk
    book = Book(**kernel.book, clock=desk["now"], engine=np.array([kernel.address]))
    return book, Orders(*(desk[f] for f in Orders._fields))


def go_on(
    strategy: AnyStrategy,
    kernel: Kernel,
    x: object,
    state: tuple,
    rule: Rule | None,
    compile: bool = True,
    shown: Shown | None = None,
) -> None:
    """Runs to the kernel's stop. `state`: what the callbacks get last, or nothing. `shown`: where `shows` goes."""
    desk = kernel.desk
    book, orders = in_hand(kernel)
    event = tuple(desk[f] for f in ("fill_ref", "fill_num", "data_ref", "data_num", "order_ref"))
    ready = jitted if compile else lambda callback: callback
    decide, *hear, shows = map(ready, callbacks(strategy))
    if not state:
        decide, *hear = map(ready, (_decides(decide), *map(_hears, hear)))
    record = recorded(shows, compile) if shown else None
    seen = (state, shown.cells, shown.count) if shown else ()
    its = state[0] if state else None
    args = (kernel.address, decide, *hear, record, event, strategy.params, x, book, orders, its, seen, rule)
    try:
        if compile:
            prepare(_compiled_loop, args)
        ended = (_compiled_loop if compile else _plain_loop)(*args)
    except TypingError as why:
        given = {"x": x, "book": book, "orders": orders, **({"state": state[0]} if state else {})}
        if mistake := in_words(strategy, why, given):
            raise mistake from None
        raise
    if ended != DONE:
        raise ERRORS[ended]


# a callback that reads outside an array raises
CHECKED = {"nopython": True, "nogil": True, "boundscheck": True}
_jitted: dict = {None: None}


def jitted(function):
    if function not in _jitted:
        options: dict[str, Any] = getattr(function, "targetoptions", {}) | CHECKED
        _jitted[function] = jit(**options)(getattr(function, "py_func", function))
    return _jitted[function]
