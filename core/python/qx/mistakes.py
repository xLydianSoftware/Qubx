"""What the compiler found wrong in a callback, in a strategy's words instead of numba's."""

import linecache
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from numba.core.errors import TypingError

from qx.strategy import AnyStrategy

OPERATORS = {
    "or_": "|", "and_": "&", "add": "+", "sub": "-", "mul": "*", "truediv": "/", "floordiv": "//", "mod": "%",
    "pow": "**", "gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "ne": "!=", "getitem": "[...]",
    "setitem": "[...] =", "invert": "~", "neg": "-", "not_": "not",
}  # fmt: skip
KINDS = (
    (r"(?:readonly )?array\(bool, (\d)d, \w\)", r"array of booleans"),
    (r"(?:readonly )?array\(\w+, (\d)d, \w\)", r"array of numbers"),
    (r"Params\d*\([^()]*\)", "self"),
    (r"(\w+)\((?:array of \w+(?: x \d+)?(?:, )?)+\)", r"\1"),
    (r"(?:Literal|literal)\[\w+\]\((.*?)\)", r"\1"),
    (r"UniTuple\((.+?) x (\d+)\)", r"\2 times \1"),
    (r"\b(?:float|int|uint)\d+\b", "number"),
    (r"\bbool\b", "boolean"),
    (r"\bunicode_type\b", "text"),
    (r"\b(?:omitted|OmittedArg)\([^)]*\)", "nothing"),
)


def in_words(strategy: AnyStrategy, why: TypingError, given: dict[str, Any]) -> TypeError | None:
    """The mistake and the line it is on; None for one that is not known here. `given`: x, book, orders and state."""
    text = str(why)
    if (what := _what(strategy, text, given)) is None:
        return None
    places = re.findall(r"During: typing of .*? at (\S.*) \((\d+)\)", text) + [("", "0")]
    path, line = next(place for place in places if Path(place[0]).parent != Path(__file__).parent)
    source = linecache.getline(path, int(line)).strip()
    return TypeError(f"{what}\n  {path}:{line}\n    {source}" if source else what)


def _what(strategy: AnyStrategy, text: str, given: dict[str, Any]) -> str | None:
    kind = type(strategy).__name__
    if missing := re.search(r"Unknown attribute '(\w+)' of type (\w+)\(", text):
        name, owner = missing.groups()
        if owner.startswith("Params"):
            return _parameter(strategy, name)
        if (called := {type(value).__name__: called for called, value in given.items()}.get(owner)) is None:
            return None
        have = [n for n in dir(given[called]) if not n.startswith("_") and n not in dir(tuple)]
        similar = get_close_matches(name, have, 1) or have
        return f"{kind}: {called} has no {name!r}; " + (
            f"did you mean {similar[0]!r}?" if len(similar) == 1 else f"it has: {', '.join(similar)}"
        )
    if plain := re.search(r"Untyped global name '(\w+)'.*<class 'function'>", text):
        return f"{kind} calls {plain[1]}(), which is not compiled: put @njit on it"
    if unknown := re.search(r"NameError: name '(\w+)' is not defined", text):
        return f"{kind}: name {unknown[1]!r} is not defined"
    if method := re.search(r">>> getitem\(BoundFunction\(\(<class '[\w.]+'>, '(\w+)'\)", text):
        return f"{kind}: {method[1]} is a method: write {method[1]}()"
    if refused := re.search(r">>> (\w+)\((.*)\)\n", text):
        name, takes = refused.groups()
        for numba, words in KINDS:
            takes = re.sub(numba, words, takes)
        return f"{kind}: {OPERATORS.get(name, name)} does not work with ({takes})"
    return None


def _parameter(strategy: AnyStrategy, name: str) -> str:
    kind = type(strategy).__name__
    if callable(value := getattr(strategy, name, None)):
        return f"{kind}.{name} is called by the engine: compiled code calls only methods of your own"
    if hasattr(strategy, name):
        return f"{kind}.{name} is {value!r}: compiled code can read numbers; use it in signals()"
    return f"{kind} has no parameter {name!r}"
