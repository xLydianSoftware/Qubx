import os
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qx
from given import given
from pandas.util import hash_pandas_object
from qx import ta
from qx._kernel import big_arrays
from qx.memory import roomy
from qx.schedule import Every

MINUTE = 60 * 10**9


@pytest.mark.skipif(sys.platform != "linux", reason="a setting of glibc")
def test_freed_memory_serves_the_next_array():
    def faults() -> int:
        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        np.ones(10_000_000)
        return resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before

    faults()
    assert faults() < 10  # hundreds where the pages are new


class Cross(qx.Strategy):
    def schedule(self):
        return Every("1min")

    def signals(self, d):
        fast, slow = ta.ema(d.px.close, 20), ta.ema(d.px.close, 100)
        side = fast.like(np.where(fast > slow, 1.0, -1.0))
        out = given(side=side, high=ta.highest(d.px.close, 50), gap=fast - slow)
        print("files:", big_arrays()[0])
        return out

    def decide(self, x, book, orders):
        for i in range(len(book.qty)):
            orders.target(i, x.side[i] * (1.0 + (x.high[i] > book.mark[i]) + abs(x.gap[i])))


def run() -> None:
    """Prints how many arrays were files, and a digest of the result."""
    rows, n = 60_000, 40
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 1e-3, (rows, n)), axis=0))
    end, names = MINUTE * np.arange(1, rows + 1), tuple(f"X:{i}" for i in range(n))
    prices = {"open": close, "high": close * 1.001, "low": close * 0.999, "close": close}
    px = qx.Table("px", {c: qx.Panel(v, end, names) for c, v in prices.items()}, start=end - MINUTE)
    market = qx.Market(
        tuple(qx.Instrument(name, tick=0.01, lot=0.001, taker=0.0005, maker=0.0002) for name in names), px, {"px": px}
    )
    result = qx.simulate(Cross(), market, "1970-01-01", str(pd.Timestamp(end[-1])), report="1h")
    tables = [result.fills, result.equities, result.cells.price]
    # ty: ignore[not-callable]  pandas.util finds it when asked
    print(len(result.fills), *(hash_pandas_object(t).sum() for t in tables))


def test_a_run_whose_arrays_are_files_gives_the_same():
    def printed(gigabytes: str) -> list[str]:
        command = [sys.executable, "-c", "import test_memory; test_memory.run()"]
        env = os.environ | {"QX_MEMORY_GB": gigabytes}
        done = subprocess.run(command, cwd=Path(__file__).parent, env=env, capture_output=True, text=True, check=True)
        return done.stdout.splitlines()

    in_memory, in_files = printed("100"), printed("0")
    assert in_memory[0] == "files: 0"
    assert int(in_files[0].split()[1]) >= 5
    assert in_memory[1] == in_files[1]


def test_no_room_on_disk_is_an_error():
    with roomy(), pytest.raises(MemoryError):
        np.empty(10**15)


def test_big_arrays_can_change_their_size():
    with roomy():
        x = np.arange(3_000_000)
        x.resize(4_000_000, refcheck=False)  # ty: ignore[deprecated]  who still does it is safe
        assert (x[:3_000_000] == np.arange(3_000_000)).all() and not x[3_000_000:].any()
        x.resize(10, refcheck=False)  # ty: ignore[deprecated]
    assert (x == np.arange(10)).all()
