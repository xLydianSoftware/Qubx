"""Binance's public endpoints, for whoever has set up nothing else."""

from collections.abc import Mapping, Sequence

from qx.data import Tail
from qx.live.binance import EXCHANGE, FIELDS, Feed
from qx.live.binance_events import EventFeed
from qx.market import Stream


class Binance:
    """The `LiveData` called `binance`."""

    def __init__(self, settings: Mapping[str, str]):
        if settings:
            raise ValueError(f"the live data binance has no settings, and got: {', '.join(settings)}")

    def exchanges(self) -> frozenset[str]:
        return frozenset({EXCHANGE})

    def history(self) -> None:
        return None

    def offers(self, table: str) -> frozenset[str] | None:
        return frozenset(FIELDS) if table == "ohlc" else None

    def feed(self, tail: Tail, streams: Mapping[str, Stream]) -> Feed:
        return Feed(tail, streams)

    def events(self, names: Sequence[str], deep: bool) -> EventFeed:
        return EventFeed(names, deep)
