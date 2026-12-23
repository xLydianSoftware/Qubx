"""What the expressions of a chain read: which streams, and how much of the past."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

from qx.chains import lengths
from qx.chains.expression import Expr
from qx.chains.fields import Field, Home, called
from qx.market import Stream


def every_part(some: Iterable[Expr]) -> Iterator[tuple[Expr, int]]:
    """Each expression below these, and the most of the past that is read of it, in ns."""
    known: dict[int, tuple[Expr, int]] = {}
    left = [(x, 0) for x in some]
    while left:
        x, back = left.pop()
        if id(x) in known and known[id(x)][1] >= back:
            continue
        known[id(x)] = x, back
        left += [(part, back + x.back()) for part in x.parts()]
    yield from known.values()


def streams(some: Iterable[Expr]) -> dict[str, Stream]:
    """One for each kind and length of bars, with the longest history that is asked of it."""
    longest: dict[Stream, int] = {}
    for x, back in every_part(some):
        if not isinstance(x, Field | Home) or (stream := x.stream) is None:
            continue
        of = x if isinstance(x, Home) else x.home
        bar = lengths.ns(stream.every) if isinstance(stream.every, str) else of.grid.length
        # the row at the start of a length has to be whole, and one before it for a return
        back = max(of.grid.past(back + x.back() + 2 * bar), lengths.ns(of.history))
        longest[stream] = max(longest.get(stream, 0), back)
    return {called(s): replace(s, history=f"{-(-back // 10**9)}s") for s, back in longest.items()}


def homes(some: Iterable[Expr]) -> list[Home]:
    """The sets that anything is read off."""
    found = [x if isinstance(x, Home) else x.home for x, _ in every_part(some) if isinstance(x, Field | Home)]
    return list({id(x): x for x in found}.values())
