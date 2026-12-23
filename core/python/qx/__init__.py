"""One engine for research, simulation and live trading."""

import os

import numba

from qx import chain, impact, memory, ops, ta, tactics, universe
from qx.actions import action
from qx.audit import audit
from qx.compare import compare
from qx.data import Fees, Frames, Parquet, listed, load, tables
from qx.data.settings import cache_dir, memory_limit
from qx.market import Cashflows, Instrument, Limits, Market, Protection, Stream, Transfers, bars
from qx.orders import Book, Event, Fill, News, Orders
from qx.panel import Panel, Rows, Table
from qx.result import Result
from qx.runs import Run
from qx.schedule import DAY, HOUR, At, Every, Schedule, Session
from qx.simulate import simulate
from qx.strategy import Bools, Floats, Ints, StatefulStrategy, Strategy, zeros
from qx.sweep import sweep

# threads that wait must sleep: spinning, they hold the CPU that the thread they wait for needs on a busy machine.
# OpenMP reads this once, when set_num_threads loads it
os.environ.setdefault("OMP_WAIT_POLICY", "passive")
# waking more threads than this costs more than they save
numba.set_num_threads(min(16, numba.get_num_threads()))

memory.files_in(cache_dir(), memory_limit())

__all__ = [
    "DAY",
    "HOUR",
    "At",
    "Book",
    "Bools",
    "Cashflows",
    "Event",
    "Every",
    "Fees",
    "Fill",
    "Floats",
    "Frames",
    "Instrument",
    "Ints",
    "Limits",
    "Market",
    "News",
    "Orders",
    "Panel",
    "Parquet",
    "Protection",
    "Result",
    "Rows",
    "Run",
    "Schedule",
    "Session",
    "StatefulStrategy",
    "Strategy",
    "Stream",
    "Table",
    "Transfers",
    "action",
    "audit",
    "bars",
    "chain",
    "compare",
    "impact",
    "listed",
    "load",
    "ops",
    "simulate",
    "sweep",
    "ta",
    "tables",
    "tactics",
    "universe",
    "zeros",
]
