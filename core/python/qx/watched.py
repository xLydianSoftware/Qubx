"""
Which variants of a strategy have the same signals. Making them is most of a sweep's work, and nobody has to say which
parameters they depend on: a copy of the strategy notes what `signals` reads from it. Variants that agree on all of that
would run the same code on the same numbers, so they share the outcome.
"""

import pickle
from typing import Any

from qx.strategy import AnyStrategy


def watched(strategy: AnyStrategy) -> tuple[AnyStrategy, set[str]]:
    """A copy of the strategy, and the names of all that is read from it, as they are read."""
    read: set[str] = set()

    class Watched(type(strategy)):  # ty: ignore[unsupported-base]  known only when it runs
        def __getattribute__(self, name: str) -> Any:
            read.add(name)
            return super().__getattribute__(name)

    copy = object.__new__(Watched)
    object.__getattribute__(copy, "__dict__").update(vars(strategy))
    return copy, read


def alike(strategies: list[AnyStrategy], ks: list[int], read: set[str]) -> list[list[int]]:
    """Groups of the variants in which code that read these names would have found the same."""
    groups: list[list[int]] = []
    for k in ks:
        for group in groups:
            if _agree(vars(strategies[group[0]]), vars(strategies[k]), read):
                group.append(k)
                break
        else:
            groups.append([k])
    return groups


def _agree(a: dict[str, Any], b: dict[str, Any], read: set[str]) -> bool:
    names = a.keys() | b.keys()
    return all(_same(a.get(n), b.get(n)) for n in (names if "__dict__" in read else names & read))


def _same(a: object, b: object) -> bool:
    if a is b:
        return True
    try:
        return pickle.dumps(a) == pickle.dumps(b)
    except (pickle.PicklingError, AttributeError, TypeError):  # such as two lambdas: nobody can tell
        return False
