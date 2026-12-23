"""Keeps the machine code of a run on disk, under a fingerprint of all the Python code it was made from.

numba's own cache looks at the file of one function only. Here the key is the code in memory, not the files: every
function that can be reached from the callbacks, wherever it is defined, and every global value that numba freezes into
the machine code. So an edit anywhere is a miss, also when a process still runs what a file said before the edit. If
something cannot be fingerprinted, nothing is kept. In one process numba keeps the globals that a function was compiled
with: a run raises when they have changed since. The engine is called by the name of its symbol, so a new build of it
needs no new machine code.

This uses numba's internals (`_reduce`, `_rebuild`, `target_context`, `_unique_ids`, `_dispatcher`): pyproject.toml
pins the version it is tested on.
"""

import contextlib
import dis
import hashlib
import itertools
import logging
import os
import pickle
import platform
import secrets
from collections.abc import Callable, Iterator
from enum import IntEnum
from functools import cache, partial, wraps
from pathlib import Path
from threading import Lock
from types import BuiltinFunctionType, CodeType, FunctionType, ModuleType
from typing import Any, overload
from weakref import WeakKeyDictionary

import numba
import numpy as np
from numba import typeof, types
from numba.core import serialize
from numba.core.bytecode import FunctionIdentity
from numba.core.compiler import CompileResult
from numba.core.registry import cpu_target
from numba.core.typing import signature
from numba.np.ufunc.dufunc import DUFunc

from qx.data.settings import cache_dir
from qx.data.store import write_atomic
from qx.methods import WithMethods
from qx.orders import Orders

# numba tells functions apart by a number counted from 1 in every process, and the linker by the names made from it: two
# files with the same name for different code would run each other's. So never `guvectorize(cache=True)`: it keeps two
# files that find each other by such a name, and processes that start together mix theirs
FunctionIdentity._unique_ids = itertools.count(secrets.randbits(60))
# the last one: raise it when files kept so far must not be used again
VERSIONS = (platform.python_version(), numba.__version__, np.__version__, 3)
# their versions stand for their code
INSTALLED = ("numpy", "numba", "math", "builtins")
KEPT = 1000
_one = Lock()  # threads that start the same run wait for the first to compile it
# function -> its code, what it took from outside when we first saw it, and whether that was before it was compiled
_frozen: WeakKeyDictionary[FunctionType, tuple[CodeType, dict[str, Any], bool]] = WeakKeyDictionary()
log = logging.getLogger(__name__)


def prepare(function, args: tuple) -> None:
    """Has a jitted function ready for these arguments: from disk if the same code was compiled before."""
    kinds = tuple(typeof(a) for a in args)
    roots = [function, *(k.dispatcher for k in kinds if isinstance(k, types.Dispatcher))]
    with _one:
        early = _compiled_unseen(roots)
        if kinds not in function.overloads:
            _prepare(function, kinds, roots, early)


@overload
def kept[F: Callable](function: F) -> F: ...
@overload
def kept[F: Callable](*, parallel: bool = False, **options: bool) -> Callable[[F], F]: ...
def kept(function: Callable | None = None, **options: Any) -> Callable:
    """`numba.njit` for a function that Python calls, its machine code kept on disk: `@kept`, `@kept(parallel=True)`."""
    if function is None:
        return partial(kept, **options)
    jitted = numba.njit(**options)(function)

    @wraps(function)
    def call(*args: object) -> Any:
        prepare(jitted, args)
        return jitted(*args)

    return call


def _compiled_unseen(roots: list) -> str | None:
    """A function that was compiled before we saw what it froze. Raises when one has changed since we did."""
    unseen, waiting, met = None, list(roots), set()
    while waiting:
        dispatcher = waiting.pop()
        function = dispatcher.py_func
        if function in met:
            continue
        met.add(function)
        taken = dict(_taken(function))
        waiting += filter(None, map(_dispatcher, taken.values()))
        if function not in _frozen:
            ours = _module(dispatcher).startswith("qx.")
            seen = not dispatcher.overloads or ours
            if not ours and dispatcher.targetoptions.get("boundscheck") is None:
                dispatcher.targetoptions["boundscheck"] = True  # a helper that reads outside an array raises
            _frozen[function] = function.__code__, {n: (v, _mark(v)) for n, v in taken.items()}, seen
        code, then, seen = _frozen[function]
        changed = [name for name, value in taken.items() if name not in then or _differs(value, *then[name])]
        if changed or code is not function.__code__:
            raise RuntimeError(
                f"{function.__qualname__} was compiled before {', '.join(changed) or 'its code'} changed, and numba "
                "keeps the old value: define the function again after the change, or give the value as a parameter"
            )
        if not seen:
            unseen = function.__qualname__
    return unseen


def _dispatcher(value: Any) -> Any:
    """What compiles a function, unless it is numba's or numpy's own."""
    if _module(value).partition(".")[0] in INSTALLED:
        return None
    return value._dispatcher if isinstance(value, DUFunc) else value if hasattr(value, "py_func") else None


def _differs(value: object, then: object, mark: object) -> bool:
    # the cells of an array can change in place
    return (value is not then or isinstance(value, (np.ndarray, tuple))) and _mark(value) != mark


def _mark(value: object) -> Any:
    """Equal as long as compiled code would not differ."""
    if isinstance(value, (FunctionType, DUFunc, type, ModuleType)) or hasattr(value, "py_func"):
        return value
    try:
        return repr(list(_parts(value, {})))
    except Unknown:
        return value


def _prepare(function, kinds: tuple, roots: list, early: str | None) -> None:
    try:
        if early:
            raise Unknown(f"{early}, which was compiled before the run")
        methods = [k.instance_class for k in kinds if isinstance(k, WithMethods)]
        key = fingerprint([*roots, *methods, Orders], kinds)
    except Unknown as unknown:
        log.warning("compiled again in every process: cannot follow %s", unknown)
        return
    path = cache_dir() / "compiled" / key
    if code := _read(path):
        cpu_target.target_context.refresh()
        made = CompileResult._rebuild(cpu_target.target_context, *pickle.loads(code))
        function.add_overload(made._replace(signature=signature(made.signature.return_type, *kinds)))
        return
    function.compile(kinds)
    made = function.overloads[kinds]
    if made.library.has_dynamic_globals:
        log.warning("compiled again in every process: %s holds an address of this one", function.__name__)
    elif not made.lifted:
        code = serialize.dumps(made._reduce())
        write_atomic(path, hashlib.sha256(code).digest() + code)
        _forget_unused(path.parent)


def _forget_unused(folder: Path) -> None:
    """Keeps the files used last. Other processes write and remove files here at the same time."""
    used = {}
    for file in folder.iterdir():
        with contextlib.suppress(FileNotFoundError):
            used[file] = file.stat().st_mtime
    for file in sorted(used, key=lambda file: used[file])[:-KEPT]:
        file.unlink(missing_ok=True)


def _read(path: Path) -> bytes | None:
    """The code, unless there is none or the file is damaged: then it is compiled and written again."""
    try:
        kept = path.read_bytes()
        os.utime(path)  # used now
    except FileNotFoundError:
        return None
    checksum, code = kept[:32], kept[32:]
    return code if code and hashlib.sha256(code).digest() == checksum else None


class Unknown(Exception):
    """A value that compiled code may depend on in ways we cannot see."""


def fingerprint(roots: list, kinds: tuple) -> str:
    machine = cpu_target.target_context.codegen().magic_tuple()
    parts = [repr(part) for root in roots for part in _parts(root, {})]
    return hashlib.sha256("\n".join([repr((VERSIONS, machine)), *map(_kind, kinds), *parts]).encode()).hexdigest()


def _kind(kind: types.Type) -> str:
    """A type with its field names; a callback counts by its code. The kept code names the module of a class."""
    if isinstance(kind, types.NamedTuple | types.NamedUniTuple):
        members = kind.types if isinstance(kind, types.NamedTuple) else [kind.dtype] * len(kind)
        named = ", ".join(f"{name}: {_kind(k)}" for name, k in zip(kind.fields, members, strict=True))
        return f"{kind.instance_class.__module__}.{kind.instance_class.__qualname__}({named})"
    return "callback" if isinstance(kind, types.Dispatcher) else str(kind)


def _parts(value: Any, seen: dict[int, int]) -> Iterator[Any]:
    """Everything that compiled code can take from a value."""
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes, np.generic, types.Type)):
        yield type(value).__name__, value
    elif isinstance(value, np.ndarray) and value.dtype != object:
        yield repr(value.dtype), value.shape, value.tobytes()
    elif isinstance(value, tuple):
        kind = type(value)
        yield len(value), kind.__module__, kind.__qualname__, getattr(kind, "_fields", None)
        for item in value:
            yield from _parts(item, seen)
    elif isinstance(value, types.ExternalFunction):
        yield value.symbol, value.sig
    elif _module(value).partition(".")[0] in INSTALLED:
        yield _module(value), value.__name__
    elif isinstance(value, (np.ufunc, BuiltinFunctionType)):
        yield value.__name__
    elif isinstance(value, DUFunc):
        yield value.types, sorted(value._dispatcher.targetoptions.items())
        yield from _function(value._dispatcher.py_func, seen)
    elif hasattr(value, "py_func"):
        yield sorted(value.targetoptions.items())
        yield from _function(value.py_func, seen)
    elif isinstance(value, type) and issubclass(value, IntEnum):
        yield value.__module__, value.__qualname__, [(name, int(member)) for name, member in value.__members__.items()]
    elif isinstance(value, type) and hasattr(value, "_fields"):
        yield value.__module__, value.__qualname__, value._fields
        for method in vars(value).values():
            if isinstance(method, FunctionType):
                yield from _function(method, seen)
    else:
        # a plain function too: numba would run what @overload put in its place
        raise Unknown(f"{type(value).__name__} {getattr(value, '__name__', value)!r}")


def _module(value: object) -> str:
    return value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", None) or ""


def _function(function: FunctionType, seen: dict[int, int]) -> Iterator[Any]:
    if id(function) in seen:
        yield seen[id(function)]  # which one it is, as two names may have changed places
        return
    seen[id(function)] = len(seen)
    # kept code imports it again
    yield function.__module__
    yield from _code(function.__code__)
    for item in (function.__defaults__, *(value for _, value in _taken(function))):
        yield from _parts(item, seen)


def _taken(function: FunctionType) -> Iterator[tuple[str, Any]]:
    """What the function reads from outside, by name: of `sizes.wanted` in a module `sizes`, that function."""
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or (), strict=True):
        yield name, cell.cell_contents
    for first, *rest in _paths(function.__code__):
        if first not in function.__globals__:
            continue
        name, value = first, function.__globals__[first]
        for attribute in rest:
            if not isinstance(value, ModuleType):
                break
            name, value = f"{name}.{attribute}", getattr(value, attribute)
        yield name, value


@cache
def _paths(code: CodeType) -> tuple[tuple[str, ...], ...]:
    """The globals that the code reads, each with the attributes it reads of it."""
    steps = [step for step in dis.get_instructions(code) if step.opname != "EXTENDED_ARG"]
    found: list[tuple[str, ...]] = []
    for at, step in enumerate(steps):
        if step.opname == "LOAD_GLOBAL":
            attributes = itertools.takewhile(lambda s: s.opname == "LOAD_ATTR", steps[at + 1 :])
            found.append((step.argval, *(s.argval for s in attributes)))
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            found += _paths(constant)
    return tuple(found)


def _code(code: CodeType) -> Iterator[Any]:
    yield code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_exceptiontable
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _code(constant)
        else:
            yield type(constant).__name__, constant
