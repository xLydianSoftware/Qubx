"""
Where big arrays live. Freed memory stays with the process, so that a rerun takes less time and varies less, until
`give_back`. Arrays that do not fit are files, see `roomy`.
"""

import contextlib
from collections.abc import Generator
from functools import cache

from qx._kernel import files_in, give_back, numpy_memory, use_memory

__all__ = ["files_in", "give_back", "roomy"]


@contextlib.contextmanager
def roomy() -> Generator[None]:
    """
    For numpy arrays made in here by whatever code, in this thread: big ones together take at most the `limit` of
    `files_in`, or else half of the memory there is for this process. The others are files without a name in its
    `folder`, gone with the array: slower, but they can leave memory. The engine's own arrays always do so.

    A forked child shares such a file: what it writes into the array, its parent reads. Start processes by "spawn".
    """
    before = use_memory(_handler())
    try:
        yield
    finally:
        use_memory(before)


_handler = cache(numpy_memory)
