"""Machine code kept on disk must never be older than the Python code it stands for."""

import hashlib
import os
import subprocess
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path
from threading import Barrier
from typing import Any

import numpy as np
import pytest
from numba import njit, typeof, types, vectorize
from numba.extending import overload
from qx import Panel, compiled, ta
from qx.compiled import Unknown, fingerprint, kept, prepare

STRATEGY = """
from dataclasses import dataclass
import numpy as np
from numba import njit
from qx import Every, Strategy
from {package} import sizes

@dataclass(frozen=True)
class Hold(Strategy):
    def schedule(self):
        return Every("1min")

    def decide(self, x, book, orders):
        orders.target(0, sizes.wanted(book.now()))
"""
RUN = """
import sys
from pathlib import Path
import numpy as np, pandas as pd
from {book} import Hold
{before}
import qx.run
from qx import Instrument, Market, Panel, Table, simulate
minute = 60 * 10**9
end = pd.Timestamp("2024-01-01").value + minute * np.arange(1, 4)
flat = Panel(np.full((3, 1), 100.0), end, ("X:A",))
px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), flat), start=end - minute)
one = Instrument("X:A", 0.01, 0.001, taker=0.0005, maker=0.0002)
r = simulate(Hold(), Market((one,), px, {{"px": px}}), "2024-01-01", pd.Timestamp(end[-1]))
print(r.fills.qty.iloc[0], len(list(Path(sys.argv[1]).glob("**/compiled/*"))))
"""

METHODS = """
    def size(self, k):
        return self.least(k)

    def least(self, k):
        return 1.0
"""

SIZES = """
from numba import njit
from helpers.limits import most

@njit
def wanted(k):
    return most(k) / 2
"""
LIMITS = """
from numba import njit
MOST = {most}

@njit
def most(k):
    return {result}
"""


class Project:
    """A strategy, a helper in another package, and what that helper calls in a third file. Each run is a process."""

    def __init__(self, folder: Path):
        self.folder, self.limits = folder, folder / "helpers" / "limits.py"
        self.limits.parent.mkdir()
        (self.limits.parent / "__init__.py").touch()
        (self.limits.parent / "sizes.py").write_text(SIZES)
        (folder / "book.py").write_text(STRATEGY.format(package="helpers"))
        self.edit("2.0")

    def edit(self, most: str, result: str = "MOST") -> None:
        self.limits.write_text(LIMITS.format(most=most, result=result))

    def run(self, before: str = "", book: str = "book") -> tuple[float, int]:
        """The quantity traded, and how many machine codes are kept."""
        env = os.environ | {"QX_CACHE": str(self.folder / "cache"), "PYTHONDONTWRITEBYTECODE": "1"}
        command = [sys.executable, "-c", RUN.format(before=before, book=book), str(self.folder / "cache")]
        done = subprocess.run(command, cwd=self.folder, env=env, capture_output=True, text=True, check=True)
        quantity, kept = done.stdout.split()
        return float(quantity), int(kept)

    def kept(self) -> Path:
        (path,) = self.folder.glob("cache/**/compiled/*")
        return path


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path)


def test_an_edit_two_calls_deep_is_a_miss(project):
    assert project.run() == (1.0, 1)
    assert project.run() == (1.0, 1)
    project.edit("4.0")  # a constant
    assert project.run() == (2.0, 2)
    project.edit("4.0", result="MOST + 2.0")  # the code
    assert project.run() == (3.0, 3)


def test_an_edit_of_a_method_is_a_miss(project):
    book = project.folder / "book.py"
    book.write_text(book.read_text().replace("sizes.wanted(book.now())", "self.size(1)") + METHODS)
    assert project.run() == (1.0, 1)
    assert project.run() == (1.0, 1)
    book.write_text(book.read_text().replace("return 1.0", "return 3.0"))
    assert project.run() == (3.0, 2)


def test_code_edited_while_a_process_runs_the_old_one_is_not_mixed_up(project):
    edited = LIMITS.format(most="4.0", result="MOST")
    assert project.run(before=f"Path({str(project.limits)!r}).write_text({edited!r})") == (1.0, 1)
    assert project.run() == (2.0, 2)


def test_a_strategy_can_move_to_another_module(project):
    assert project.run() == (1.0, 1)
    (project.folder / "book.py").rename(project.folder / "moved.py")
    assert project.run(book="moved") == (1.0, 2)


@pytest.mark.parametrize("damage", [lambda b: b[: len(b) // 2], lambda b: b[:-9] + b"scrambled", lambda b: b""])
def test_a_damaged_file_is_compiled_and_written_again(project, damage):
    assert project.run() == (1.0, 1)
    path = project.kept()
    good = path.read_bytes()
    path.write_bytes(damage(good))
    assert project.run() == (1.0, 1)
    again = project.kept().read_bytes()
    assert hashlib.sha256(again[32:]).digest() == again[:32]


TWINS = """
import sys
import numpy as np, pandas as pd
from collections import namedtuple
from qx import Every, Instrument, Market, Panel, Strategy, Table, simulate

class Buys(Strategy):
    \"\"\"One coin; its signals come in the order that was asked for.\"\"\"

    def schedule(self):
        return Every("1min")

    order = None

    def signals(self, d):
        value = {"one": 1.0, "two": 2.0}
        return namedtuple("Seen", self.order)(*(d.px.close * 0 + value[name] for name in self.order))
    def decide(self, x, book, orders):
        if book.qty[0] == 0:
            orders.target(0, x.one[0])
            return
        # never reached, but too long to be inlined: the linker finds this function by its name
        for i in range(len(book.qty)):
            orders.limit(i, x.two[i], np.sort(x.one)[0])
            orders.stop(i, x.two[i], np.sort(x.two)[0])
            orders.limit(i, x.one[i], np.sort(x.two * x.one)[0])

end = pd.Timestamp("2024-01-01").value + 60 * 10**9 * np.arange(1, 4)
flat = Panel(np.full((3, 1), 100.0), end, ("X:A",))
px = Table("ohlc", dict.fromkeys(("open", "high", "low", "close"), flat), start=end - 60 * 10**9)
market = Market((Instrument("X:A", 0.01, 0.001, taker=0.0005, maker=0.0002),), px, {"px": px})
for order in sys.argv[1:]:
    strategy = Buys()
    object.__setattr__(strategy, "order", order.split(","))
    print(simulate(strategy, market, "2024-01-01", pd.Timestamp(end[-1])).fills.qty.iloc[0])
"""


def test_codes_kept_by_different_processes_run_side_by_side(tmp_path):
    def run(*orders: str) -> list[str]:
        env = os.environ | {"QX_CACHE": str(tmp_path)}
        command = [sys.executable, "-c", TWINS, *orders]
        return subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout.split()

    assert run("one,two") == run("two,one") == ["1.0"]
    assert run("one,two", "two,one") == ["1.0", "1.0"]


def test_the_engine_counts_by_its_symbol():
    old, new = (types.ExternalFunction(name, types.int64(types.int64)) for name in ("advance", "advance_2"))
    loops = [njit(_calls(engine)) for engine in (old, old, new)]
    first, same, other = (fingerprint([loop], ()) for loop in loops)
    assert first == same != other


def _calls(engine):
    return lambda address: engine(address)


@njit
def inner(x):
    return x + 1


@njit
def outer(x):
    return inner(x) * FACTOR


FACTOR = 2.0


def test_everything_that_can_be_reached_counts(monkeypatch):
    was = fingerprint([outer], ())
    assert fingerprint([outer], ()) == was
    monkeypatch.setitem(globals(), "FACTOR", 3.0)
    other_value = fingerprint([outer], ())
    monkeypatch.setitem(globals(), "FACTOR", np.array([2.0]))
    an_array = fingerprint([outer], ())
    monkeypatch.undo()
    monkeypatch.setitem(globals(), "inner", njit(lambda x: x + 2))
    other_helper = fingerprint([outer], ())
    monkeypatch.setitem(globals(), "inner", njit(fastmath=True)(inner.py_func))
    other_options = fingerprint([outer], ())
    assert len({was, other_value, an_array, other_helper, other_options}) == 5


def test_what_changed_places_counts(monkeypatch):
    keys = set()
    for fields in ("fast slow", "slow fast"):
        monkeypatch.setitem(globals(), "FACTOR", namedtuple("Factors", fields, module="here")(2.0, 3.0))
        keys.add(fingerprint([outer], ()))
    for fields in ("fast", "slow"), ("slow", "fast"):
        monkeypatch.setitem(globals(), "FACTOR", np.array([(1.0, 2.0)], [(f, "f8") for f in fields]))
        keys.add(fingerprint([outer], ()))
    assert len(keys) == 4


class Why(IntEnum):
    CLOSE = 7


@njit
def told(tags):
    tags[0] = Why.CLOSE
    return tags[0]


def test_an_enum_counts_by_the_values_of_its_names(monkeypatch):
    assert told(np.zeros(1, np.int64)) == 7
    keys = {fingerprint([told], ())}
    for members in {"CLOSE": 7}, {"CLOSE": 8}, {"CLOSE": 7, "OPEN": 1}:
        monkeypatch.setitem(globals(), "Why", IntEnum("Why", members, module=__name__))
        keys.add(fingerprint([told], ()))
    assert len(keys) == 3


one, two = njit(lambda x: x + 1), njit(lambda x: x + 2)
choice = one


@njit
def chooses(x):
    return one(x) + two(x) + choice(x)


def test_another_name_for_a_function_counts(monkeypatch):
    was = fingerprint([chooses], ())
    monkeypatch.setitem(globals(), "choice", two)
    assert fingerprint([chooses], ()) != was


def test_a_global_that_changed_after_it_was_compiled_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("QX_CACHE", str(tmp_path))
    helper = njit(lambda x: x * FACTOR)
    caller = lambda: njit(lambda x: helper(x))
    prepare(first := caller(), (1.0,))
    assert first(1.0) == 2.0
    monkeypatch.setitem(globals(), "FACTOR", 3.0)
    for function in (first, caller()):  # the second has never been compiled, but the helper it calls has
        with pytest.raises(RuntimeError, match="compiled before FACTOR changed"):
            prepare(function, (1.0,))
    monkeypatch.undo()
    monkeypatch.setenv("QX_CACHE", str(tmp_path))
    prepare(first, (1.0,))


def test_what_was_compiled_before_we_saw_it_is_not_kept(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("QX_CACHE", str(tmp_path))
    helper = njit(lambda x: x * FACTOR)
    assert helper(1.0) == 2.0
    monkeypatch.setitem(globals(), "FACTOR", 3.0)
    prepare(njit(lambda x: helper(x)), (1.0,))
    assert "compiled before the run" in caplog.text and not list(tmp_path.glob("compiled/*"))


def test_a_vectorized_function_counts_by_its_code(monkeypatch):
    keys = set()
    for function in (lambda x: x + 1, lambda x: x + 2):
        monkeypatch.setitem(globals(), "inner", vectorize(["f8(f8)"], nopython=True)(function))
        keys.add(fingerprint([outer], ()))
        assert fingerprint([outer], ()) in keys
    assert len(keys) == 2


def replaced(x):
    raise NotImplementedError


@overload(replaced)
def _replaced(x):
    return lambda x: x


@njit
def calls_an_overload(x):
    return replaced(x)


def test_what_cannot_be_seen_is_not_kept_and_says_so(caplog):
    with pytest.raises(Unknown):
        fingerprint([calls_an_overload], ())
    prepare(calls_an_overload, (1.0,))
    assert "cannot follow function 'replaced'" in caplog.text


@njit
def reads_a_field(x):
    return x.replaced


def test_a_field_is_not_the_global_of_the_same_name():
    assert fingerprint([reads_a_field], ())


def test_the_files_used_last_are_kept_while_others_come_and_go(tmp_path, monkeypatch):
    monkeypatch.setattr(compiled, "KEPT", 2)
    for age, name in enumerate(("new", "older", "oldest")):
        code = name.encode()
        (tmp_path / name).write_bytes(hashlib.sha256(code).digest() + code)
        os.utime(tmp_path / name, (1e9 - age, 1e9 - age))
    listed = [*tmp_path.iterdir(), tmp_path / "renamed-since"]
    monkeypatch.setattr(Path, "iterdir", lambda folder: iter(listed))

    assert compiled._read(tmp_path / "oldest") == b"oldest"
    assert compiled._read(tmp_path / "renamed-since") is None
    compiled._forget_unused(tmp_path)

    assert {file.name for file in listed if file.exists()} == {"new", "oldest"}


def test_classes_of_the_same_name_in_two_modules_have_code_of_their_own():
    here, there = (namedtuple("Memory", "seen", module=module) for module in ("here", "there"))
    of_values = {fingerprint([outer], (typeof(kind(1.0)),)) for kind in (here, there)}
    of_globals = {repr(list(compiled._parts(kind, {}))) for kind in (here, there)}
    assert len(of_values) == len(of_globals) == 2


def test_threads_that_start_together_compile_once(tmp_path, monkeypatch):
    monkeypatch.setenv("QX_CACHE", str(tmp_path))
    function, together, made = njit(lambda a: a + 1), Barrier(4), []
    compile = function.compile
    monkeypatch.setattr(function, "compile", lambda kinds: (made.append(kinds), compile(kinds)))

    def start(_):
        together.wait()
        prepare(function, (1.0,))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(start, range(4)))
    assert len(made) == 1


def test_indicators_are_kept(caplog):
    x = Panel(np.random.default_rng(0).random((50, 3)), np.arange(1, 51), ("a", "b", "c"))
    for f in (ta.sma, ta.ema, ta.std, ta.highest):
        f(x, 5)
    kept: Any = ta._run.overloads.values()
    assert kept and not any(made.library.has_dynamic_globals for made in kept)
    assert "compiled again" not in caplog.text


KEPT = """
import sys
from pathlib import Path
from typing import NamedTuple
import numpy as np
from numba.core.registry import CPUDispatcher
from qx.compiled import kept

if sys.argv[2] == "again":
    CPUDispatcher.compile = lambda self, kinds: sys.exit("compiled again")

class Size(NamedTuple):
    most: float

@kept(parallel=True)
def scaled(x, size):
    return x * size.most

print(scaled(np.ones(3), Size(2.0)).sum(), scaled.__name__, len(list(Path(sys.argv[1]).glob("**/compiled/*"))))
"""


def test_a_kept_function_is_compiled_in_one_process_only(tmp_path):
    env = os.environ | {"QX_CACHE": str(tmp_path)}
    for turn in ("first", "again"):
        command = [sys.executable, "-c", KEPT, str(tmp_path), turn]
        done = subprocess.run(command, env=env, capture_output=True, text=True)
        assert done.stdout.split() == ["6.0", "scaled", "1"], done.stderr


def test_a_kept_function_raises_when_a_global_changed(tmp_path, monkeypatch):
    monkeypatch.setenv("QX_CACHE", str(tmp_path))
    monkeypatch.setitem(globals(), "LIMIT", 1.0)
    limited = kept(lambda x: x * LIMIT)  # noqa: F821  # ty: ignore[unresolved-reference]  set above
    assert limited(2.0) == 2.0
    monkeypatch.setitem(globals(), "LIMIT", 3.0)
    with pytest.raises(RuntimeError, match="LIMIT"):
        limited(2.0)
