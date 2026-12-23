"""
Methods of named tuples that numba can call too, such as `book.total()`.

A callback can call other methods of its strategy, `self.place(orders, i)`: in compiled code `self` is a named tuple of
the parameters, whose class gets the methods. numba compiles one where it is called.
"""

from collections.abc import Callable, Iterable
from functools import cache, wraps
from itertools import count
from types import FunctionType
from typing import Any

from numba import typeof, types
from numba.core.datamodel.models import TupleModel
from numba.extending import overload_method, register_model, typeof_impl

_count = count(1)


class WithMethods(types.NamedTuple):
    """The numba type of a named tuple with methods. Each class has one of its own, as numba finds a method by it."""


def compiled[K: type](kind: K) -> K:
    """Makes the methods of a named tuple callable from numba."""
    own = type(kind.__name__, (WithMethods,), {})
    register_model(own)(TupleModel)
    typeof_impl.register(kind)(lambda values, _: own([typeof(v) for v in values], kind))
    for name, method in vars(kind).items():
        if isinstance(method, FunctionType) and not name.startswith("__"):
            overload_method(own, name)(_always(method))
    return kind


def _always(method: FunctionType) -> Callable:
    return wraps(method)(lambda *args, **kwargs: method)


@cache
def with_methods(params: type, strategy: type, callbacks: Iterable[Callable]) -> type:
    """The class of a strategy's parameters with the methods that its callbacks call, if there are any."""
    methods = _called(strategy, callbacks)
    if not methods:
        return params
    # numba takes two classes with one name and the same fields for one, and would run the methods of the first
    made = type(f"Params{next(_count)}", (params,), {"__slots__": (), "__qualname__": "Params", **methods})
    return compiled(made)


def _called(strategy: type, callbacks: Iterable[Any]) -> dict[str, FunctionType]:
    """By name, also what those methods call in turn."""
    engines = {name for kind in strategy.__mro__ if kind.__module__ == "qx.strategy" for name in vars(kind)}
    found: dict[str, FunctionType] = {}
    waiting = [getattr(f, "py_func", f).__code__ for f in callbacks]
    while waiting:
        for name in waiting.pop().co_names:
            method = getattr(strategy, name, None)
            if isinstance(method, FunctionType) and name not in found and name not in engines:
                found[name] = method
                waiting.append(method.__code__)
    return found
