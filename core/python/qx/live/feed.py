"""Where live runs get their data. A package offers it as an entry point of the group `qx.live_data`."""

from collections.abc import Callable, Collection, Mapping, Sequence
from importlib.metadata import entry_points
from typing import Any, Protocol, runtime_checkable

from qx.data import Source, Tail, settings
from qx.events import Events
from qx.market import Stream

GROUP = "qx.live_data"
USUAL = "binance"


class Feed(Protocol):
    """Fills the tail's gaps, then keeps it up to date: rows, that there are none, and what perpetuals paid."""

    async def run(self, news: Callable[[], None]) -> None:
        """Until it is cancelled. Calls `news` whenever the tail knows more. An error ends the run."""


class EventFeed(Protocol):
    """Quotes, trades or whole books as rows for the engine."""

    async def run(self) -> None:
        """Until it is cancelled. An error ends the run."""

    def follow(self, names: Collection[str]) -> None:
        """
        From now on it tells of these and no others; before the first call of nobody. The prices of one that goes are
        cleared, and those of one that comes are unknown until it is heard of.
        """

    def take(self) -> tuple[Events, int]:
        """What came since the last time, and the time now: all that comes later is not before it."""
        ...


# by connection, how often it was `connected`, `failed` to be, had a message that was `torn`, or one that `raised`
type Counts = dict[str, dict[str, int]]


@runtime_checkable
class Counted(Protocol):
    """A `Feed` or `EventFeed` that says how its connections fare."""

    def connections(self) -> Counts: ...


def connections(*feeds: Any) -> Counts:
    return {name: seen for feed in feeds if isinstance(feed, Counted) for name, seen in feed.connections().items()}


class LiveData(Protocol):
    """Where live runs get their data. One per run, made from the settings."""

    def exchanges(self) -> frozenset[str]:
        """Those it has, such as BINANCE.UM. A run on another one is refused at the start."""
        ...

    def history(self) -> Source | None:
        """Read in the lake's place, under the lake's table names, up to now. None: the lake itself."""

    def offers(self, table: str) -> frozenset[str] | None:
        """
        The columns it can push of a table, named without its venue, such as `ohlc` or `funding`: nor does the name have
        a length or a column. None: not this one.
        """

    def feed(self, tail: Tail, streams: Mapping[str, Stream]) -> Feed:
        """`streams`: what the tail has to be told, by the names it knows them under."""
        ...

    def events(self, names: Sequence[str], deep: bool) -> EventFeed:
        """`names`: of whom it can be asked to tell. `deep`: all levels of the books and not only the best ones."""
        ...


def live_data() -> LiveData:
    """That of the provider in the settings, or without any the public endpoints of Binance."""
    its = settings.live_data() or {"provider": USUAL}
    if (name := its.pop("provider", None)) is None:
        raise LookupError(f"live_data has {', '.join(its)} and no provider: set QUBX_LIVE_DATA__PROVIDER")
    found = entry_points(group=GROUP)
    if name not in found.names:
        there = ", ".join(sorted(found.names))
        raise LookupError(f"no installed package has the live data {name!r}; there is: {there}")
    return found[name].load()(its)
