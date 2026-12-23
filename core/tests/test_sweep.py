import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numba
import pytest
from given import given
from qx import Strategy, bars, simulate, ta
from qx.schedule import Every
from qx.sweep import sweep
from test_engine import Cross, market


def test_a_sweep_equals_single_runs():
    m = market(3000, 2)
    table = sweep(Cross(), m, "2024-01-01", "2024-01-03", {"fast": [10, 30], "slow": [100, 240]})
    one = simulate(Cross(fast=10, slow=240), m, "2024-01-01", "2024-01-03").metrics
    assert table.shape[0] == 4
    assert table.loc[(10, 240)].to_dict() == asdict(one)


MADE = []


@dataclass(frozen=True)
class Sized(Strategy):
    """Holds a size; what its signals read depends on `kind`."""

    kind: str = "plain"
    span: int = 5
    level: float = 100.0
    size: float = 1.0

    def data(self):
        return {"px": bars("1min")}

    def schedule(self):
        return Every("1h")

    def signals(self, d):
        if self.level < 0:
            raise ValueError("no such level")
        base = ta.sma(d.px.close, self.span) if self.kind == "average" else self.level
        MADE.append(numba.get_num_threads())
        return given(up=(d.px.close > base) * 1.0)

    def decide(self, x, book, orders):
        orders.target(0, self.size * (1 + x.up[0]))


def single(m, **parameters):
    return asdict(simulate(Sized(**parameters), m, "2024-01-01", "2024-01-03").metrics)


def test_signals_are_made_once_for_all_that_agree_on_what_they_read():
    m = market(3000, 2)
    grid = {"kind": ["plain", "average"], "span": [5, 50], "level": [99.0, 101.0], "size": [1.0, 2.0, 3.0]}
    MADE.clear()
    table = sweep(Sized(), m, "2024-01-01", "2024-01-03", grid, threads=3)
    # `size` is never read, so 8 at most; the first, a plain one, shows that `span` is not either
    assert len(MADE) < 8
    for values, row in zip(table.index.to_frame().to_dict("records"), table.to_dict("records"), strict=True):
        assert row == single(m, **values)


@dataclass(frozen=True)
class Paced(Sized):
    every: str = "1h"


def test_how_often_to_decide_can_be_swept():
    m = market(3000, 2)
    table = sweep(Paced(), m, "2024-01-01", "2024-01-03", {"every": ["1h", "4h"], "size": [1.0, 2.0]})
    for values, row in zip(table.index.to_frame().to_dict("records"), table.to_dict("records"), strict=True):
        run = simulate(Paced(**values), m, "2024-01-01", "2024-01-03")
        assert row == asdict(run.metrics)


@pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 8, reason="needs 8 threads")
def test_makers_share_numbas_threads():
    m = market(3000, 2)
    before = numba.get_num_threads()
    numba.set_num_threads(8)
    MADE.clear()
    sweep(Sized(), m, "2024-01-01", "2024-01-03", {"level": [98.0, 99.0, 100.0]})
    numba.set_num_threads(before)
    assert MADE == [8, 2, 2]


def test_an_error_of_one_variant_ends_the_sweep():
    with pytest.raises(ValueError, match="no such level"):
        sweep(Sized(), market(3000, 2), "2024-01-01", "2024-01-03", {"level": [1.0, 2.0, -1.0], "size": [1.0, 2.0]})


class Writes(Sized):
    def decide(self, x, book, orders):
        x.up[0] = 5.0


def test_shared_signals_cannot_be_written_to():
    with pytest.raises(ValueError, match="read-only"):
        simulate(Writes(), market(3000, 2), "2024-01-01", "2024-01-03", compile=False)


def test_waiting_threads_sleep():
    env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}
    env |= {"NUMBA_THREADING_LAYER": "omp", "OMP_DISPLAY_ENV": "true"}
    done = subprocess.run([sys.executable, "-c", "import qx"], env=env, capture_output=True, text=True, check=True)
    assert "OMP_WAIT_POLICY = 'PASSIVE'" in done.stderr


def test_fewer_threads_when_memory_is_short():
    code = "import test_sweep; test_sweep.big_sweep()"
    env = os.environ | {"QX_MEMORY_GB": "0.05"}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).parent, env=env, capture_output=True, text=True, check=True
    )
    assert "1 threads instead of 3" in done.stderr and "1 threads for signals instead of 2" in done.stderr
    assert done.stdout.split() == ["3", "True"]


def big_sweep() -> None:
    m, span = market(400_000, 12), ("2024-01-01", "2024-10-01")
    table = sweep(Cross(), m, *span, {"fast": [10, 20, 30]})
    one = simulate(Cross(fast=30), m, *span).metrics
    print(len(table), table.iloc[2].to_dict() == asdict(one))
