"""
The local copy of what was read: immutable, memory-mapped Arrow files shared by all processes.

A block holds some symbols and columns of one period of a table, rows sorted by symbol and time. Its folder is named
after the exact parts it was read from, so a republished period is read again and nothing else is.
"""

import contextlib
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from qx._kernel import room_for_arrays
from qx.data.settings import cache_dir, cache_limit
from qx.memory import roomy

if TYPE_CHECKING:
    from qx.data.catalog import SourceTable

TIME = "time"
# raise the number when what the files hold changes: branches share the folder
BLOCKS = "lake-2"
# the periods of parts that still grow are called so; an old copy of one goes when nobody has read it for so long, in s
GROWING, UNUSED = "growing-", 3600.0
# bytes; a panel of fewer is in memory, and so is any while there is room for `AT_LEAST` like it: signals need some too
BIG, AT_LEAST = 16 << 20, 8


@dataclass(frozen=True)
class Block:
    """Rows `offsets[i] .. offsets[i + 1]` are `symbols[i]`'s, in order; `whole`: it has all symbols of its files."""

    symbols: np.ndarray
    offsets: np.ndarray
    whole: bool
    time: np.ndarray
    columns: dict[str, np.ndarray]

    def find(self, symbols: np.ndarray) -> np.ndarray:
        """The run of each symbol; -1 for one that is not here."""
        if not len(self.symbols):
            return np.full(len(symbols), -1)
        run = np.searchsorted(self.symbols, symbols.astype(self.symbols.dtype))
        run = np.minimum(run, len(self.symbols) - 1)
        return np.where(self.symbols[run] == symbols, run, -1)


def encoded(symbols: list[str]) -> np.ndarray:
    """As UTF-8 bytes, which sort as the names do and need no parsing in a file."""
    return np.array([s.encode() for s in symbols], dtype=np.bytes_)


def folder(table: "SourceTable", period: str, where: dict[str, str], parts: list[str]) -> Path:
    # said only when it is not the usual: what was kept before others could be asked for stays good
    whose = [table.key, table.about.seen] if table.key != "symbol" or table.about.seen else []
    return kept(table.name, period, [sorted(parts), sorted(where.items()), *whose])


def kept(name: str, period: str, made_of: list) -> Path:
    key = hashlib.sha256(json.dumps(made_of).encode()).hexdigest()[:16]
    return cache_dir() / BLOCKS / name / f"{period}-{key}"


def read(home: Path) -> list[Block]:
    return [_open(p) for p in sorted(home.glob("*.arrow"))]


def _open(path: Path) -> Block:
    os.utime(path)
    with pa.memory_map(str(path)) as source:
        batch = pa.ipc.open_file(source).get_batch(0)
    about = batch.schema.metadata
    columns = {n: c.to_numpy() for n, c in zip(batch.schema.names, batch.columns, strict=True)}
    return Block(
        np.frombuffer(about[b"symbols"], dtype=about[b"symbol type"].decode()),
        np.frombuffer(about[b"offsets"], dtype=np.int64),
        about[b"whole"] == b"yes",
        columns.pop(TIME),
        columns,
    )


def write(home: Path, symbols: list[str], offsets: np.ndarray, columns: dict[str, np.ndarray], whole: bool) -> None:
    names = encoded(symbols)
    about = {
        "symbols": names.tobytes(),
        "symbol type": names.dtype.str,
        "offsets": offsets.astype(np.int64).tobytes(),
        "whole": "yes" if whole else "no",
    }
    batch = pa.record_batch(columns).replace_schema_metadata(about)
    with _staged(home / f"{time.time_ns():x}-{os.getpid()}.arrow") as staging:
        with pa.OSFile(str(staging), "wb") as sink, pa.ipc.new_file(sink, batch.schema) as writer:
            writer.write_batch(batch)


def write_atomic(path: Path, data: bytes) -> None:
    with _staged(path) as staging:
        staging.write_bytes(data)


@contextlib.contextmanager
def _staged(path: Path):
    """A file written aside and renamed, so readers see all of it or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".staging-")
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, path)
    except BaseException:
        os.unlink(name)
        raise


def blank(shape: tuple[int, int]) -> np.ndarray:
    """NaNs to fill, in memory or, for want of room, in a file without a name, which can leave memory."""
    size = 8 * int(np.prod(shape))
    if size < BIG or AT_LEAST * size < room_for_arrays():
        with roomy():
            return np.full(shape, np.nan)
    cache_dir().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=cache_dir()) as file:
        if hasattr(os, "posix_fallocate"):  # a full disk is an error here, and not the end of the process later
            os.posix_fallocate(file.fileno(), 0, size)
        out = np.memmap(file, np.float64, "w+", shape=shape)
    out[:] = np.nan
    return np.asarray(out)


def drop_outgrown(name: str) -> None:
    """Deletes the copies of a table's growing parts that nobody reads any more: each change leaves one behind."""
    for home in (cache_dir() / BLOCKS / name).glob(f"{GROWING}*"):
        blocks = list(home.glob("*.arrow"))
        if blocks and all(time.time() - block.stat().st_mtime > UNUSED for block in blocks):
            for block in blocks:
                block.unlink(missing_ok=True)
            with contextlib.suppress(OSError):  # not empty: somebody writes
                home.rmdir()


def evict() -> None:
    """Delete the blocks used longest ago until the cache is within its limit. An open block stays readable."""
    blocks = [(p.stat(), p) for p in cache_dir().glob("lake*/*/*/*.arrow")]
    size = sum(s.st_size for s, _ in blocks)
    for stat, path in sorted(blocks, key=lambda b: b[0].st_mtime):
        if size <= cache_limit():
            return
        path.unlink(missing_ok=True)
        size -= stat.st_size
