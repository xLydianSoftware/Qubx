"""What a start writes into the journal about its run, and what it says when the last start there was of another one."""

from collections.abc import Iterable, Sequence
from typing import Any

from qx.live.store import Store
from qx.market import Instrument, stream
from qx.saved import code_of, parameters_of
from qx.strategy import AnyStrategy, Base

TAKEN = ("paper", "paper on events", "paused")  # what else a journal keeps under a name


def about(strategy: AnyStrategy, instruments: Sequence[Instrument]) -> dict[str, Any]:
    kind = type(strategy)
    return {
        "strategy": f"{kind.__module__}:{kind.__qualname__}",
        "saved_as": strategy.saved_as(),
        "parameters": parameters_of(strategy, []),
        "streams": {name: str(stream(asked)) for name, asked in strategy.data().items()},
        "code": code_of(strategy),
        "instruments": described(instruments),
    }


def described(instruments: Sequence[Instrument]) -> dict[str, dict[str, str]]:
    return {i.name: {"base": i.base, "quote": i.quote} for i in instruments}


def begin(store: Store, now: int, strategy: AnyStrategy, instruments: Sequence[Instrument]) -> dict[str, Any]:
    """`about` this run. Raises when the journal is that of another strategy, and tells what else has changed."""
    mine, starts = about(strategy, instruments), store.journal("start")
    if (name := mine["saved_as"]) in TAKEN:
        raise ValueError(f"{mine['strategy']}.saved_as() gives {name!r}, which a journal uses itself")
    if not starts:
        return mine
    last = starts[-1]
    if last["saved_as"] != name:
        raise ValueError(
            f"the journal keeps the state of {last['saved_as']!r} and {mine['strategy']} has it as {name!r}: "
            "if it is the same strategy, let saved_as() give the first of these"
        )
    if last["strategy"] != mine["strategy"] and type(strategy).saved_as is Base.saved_as:
        raise ValueError(
            f"the journal is that of {last['strategy']} and this is {mine['strategy']}: "
            f"if it is the same strategy, write def saved_as(self): return {name!r}"
        )
    parts = ("parameters", "streams", "code")
    said = [change for part in parts for change in _changes(last[part], mine[part])]
    if last["strategy"] != mine["strategy"]:
        said.insert(0, f"strategy: {last['strategy']} -> {mine['strategy']}")
    if said:
        store.record(now, "message", text=f"it goes on with changes: {'; '.join(said)}")
    return mine


def tell_lost(store: Store, now: int, lost: Iterable[str]) -> None:
    """State that was saved and that the strategy has no more, perhaps since it was renamed."""
    if names := ", ".join(sorted(lost)):
        store.record(now, "message", text=f"the strategy has no such state any more: {names}", trouble="lost state")


def _changes(before: dict[str, Any], now: dict[str, Any]) -> list[str]:
    names = [*before, *(name for name in now if name not in before)]
    return [f"{n}: {before.get(n)} -> {now.get(n)}" for n in names if before.get(n) != now.get(n)]
