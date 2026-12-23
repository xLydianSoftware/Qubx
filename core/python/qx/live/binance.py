"""Bars and funding of Binance's perpetuals for a `Tail`, from public endpoints: requests, then a socket."""

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict

import msgspec
import numpy as np
import pandas as pd

from qx.data import Tail
from qx.data.naming import interval_of
from qx.live.feed import Counts
from qx.live.rest import Rest
from qx.live.socket import Socket
from qx.market import Stream

EXCHANGE = "BINANCE.UM"
REST = "https://fapi.binance.com/fapi/v1/"
SOCKET = "wss://fstream.binance.com/market/stream?streams="
MOST = 1500  # bars in one answer
AT_ONCE = 8  # requests for bars
SETTLED = 10 * 10**9  # in the first seconds after its end the venue goes on changing the bar that a request gives
MOST_PAYMENTS = 1000
SILENCE = 15.0  # seconds without a message, though bars change every second
BUSY = 1200  # of the 2400 request weights an address has a minute
MINUTE = 60 * 10**9
HOUR = 60 * MINUTE
# by their length, what the venue calls them
INTERVALS = {"1min": "1m", "5min": "5m", "15min": "15m", "1h": "1h", "4h": "4h", "1D": "1d"}
# the lake's names for the fields of a bar, by their place in a REST answer and their name in a message
FIELDS = {
    "open": (1, "o"), "high": (2, "h"), "low": (3, "l"), "close": (4, "c"), "volume": (5, "v"),
    "quote_volume": (7, "q"), "count": (8, "n"), "taker_buy_volume": (9, "V"), "taker_buy_quote_volume": (10, "Q"),
}  # fmt: skip


def requests() -> Rest:
    return Rest(REST, _until_free)


def symbol(instrument: str) -> str:
    return instrument.partition(":")[2]


class Feed:
    """
    Fills the tail's gaps and keeps it up to date. All streams must be prices, of the intervals the venue has. What did
    not come through the socket is asked for: after a new connection, and `SETTLED` after every minute.
    """

    def __init__(self, tail: Tail, streams: Mapping[str, Stream]):
        self.tail = tail
        self.steps = {name: _interval(name, s) for name, s in streams.items()}  # the venue's name, and the length
        self.asked = tail.first  # when funding was last asked for
        self._socket: Socket | None = None

    def connections(self) -> Counts:
        return {self._socket.name: asdict(self._socket.seen)} if self._socket else {}

    async def run(self, news: Callable[[], None]) -> None:
        """Until it is cancelled. Calls `news` whenever the tail knows more."""

        def hear(message: bytes, received: int) -> None:
            if self.hear(msgspec.json.decode(message)["data"]["k"]):
                news()

        topics = [
            f"{symbol(i).lower()}@kline_{step}"
            for i in self.tail.names
            for step in {step for step, _ in self.steps.values()}
        ]
        # listening first, so that no bar closes unseen between the past and the first message
        opened = asyncio.Event()
        socket = self._socket = Socket(SOCKET + "/".join(topics), hear, opened=opened.set, silence=SILENCE, name="bars")
        async with requests() as rest, asyncio.TaskGroup() as tasks:
            if topics:
                tasks.create_task(socket.run())
            await self.ask_funding(rest)
            while True:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(opened.wait(), (MINUTE - (_now() - SETTLED) % MINUTE) / 1e9)
                opened.clear()
                await self.catch_up(rest)
                if _now() >= self.asked // HOUR * HOUR + HOUR + MINUTE:
                    await self.ask_funding(rest)
                news()

    async def catch_up(self, rest: Rest) -> None:
        """Asks for the bars that should be here by now and are not. Where the venue has none, there are none."""
        settled, some = _now() - SETTLED, asyncio.Semaphore(AT_ONCE)

        async def ask(stream: str, instrument: str, step: str, length: int, since: int, until: int) -> None:
            for start in range(since, until, MOST * length):
                stop = min(start + MOST * length, until)
                async with some:
                    answer = await _bars(rest, symbol(instrument), step, start, stop, (stop - start) // length)
                end, values = _after_close(answer[:, 6]), {c: answer[:, k] for c, (k, _) in FIELDS.items()}
                self._tell(stream, instrument, start, stop, end, values)

        async with asyncio.TaskGroup() as asking:
            for stream, (step, length) in self.steps.items():
                for instrument in self.tail.names:
                    since, until = self.tail.since(stream, instrument).value, settled // length * length
                    if since < until:
                        asking.create_task(ask(stream, instrument, step, length, since, until))

    async def ask_funding(self, rest: Rest) -> None:
        """All payments since the last time; again those of the hour before, which the venue may have told late."""
        since, self.asked = self.asked - HOUR, _now()
        for paid in await _payments(rest, since):
            if (name := f"{EXCHANGE}:{paid['symbol']}") in self.tail.names:
                # stamped some milliseconds after the hour
                self.tail.pay(name, paid["fundingTime"] * 1_000_000 // MINUTE * MINUTE, float(paid["fundingRate"]))

    def hear(self, bar: dict) -> bool:
        """Takes one message; whether it was a bar that is over."""
        if bar["x"]:
            end = _after_close(np.array([bar["T"]]))
            values = {c: np.array([float(bar[key])]) for c, (_, key) in FIELDS.items()}
            for stream in (s for s, (step, _) in self.steps.items() if step == bar["i"]):
                self._tell(stream, f"{EXCHANGE}:{bar['s']}", bar["t"] * 1_000_000, int(end[0]), end, values)
        return bar["x"]

    def _tell(
        self, stream: str, instrument: str, start: int, stop: int, end: np.ndarray, values: dict[str, np.ndarray]
    ) -> None:
        """All bars in `(start, stop]`. The venue repeats the last price in one without trades; the lake has nothing."""
        traded = values["count"] > 0
        if traded.any():
            self.tail.add(stream, instrument, end[traded], {c: v[traded] for c, v in values.items()})
        self.tail.quiet(stream, instrument, start, stop)


def _interval(name: str, stream: Stream) -> tuple[str, int]:
    every = stream.every or interval_of(stream.name)
    if not isinstance(every, str) or every not in INTERVALS or stream.how:
        raise ValueError(f"{name}: {EXCHANGE} sends bars of {', '.join(INTERVALS)} and no others, nor with a `how`")
    return INTERVALS[every], pd.Timedelta(every).value


def _until_free(headers: Mapping[str, str]) -> float:
    """The weights of an address are counted anew every minute."""
    return 60 - time.time() % 60 if int(headers.get("X-MBX-USED-WEIGHT-1M", 0)) > BUSY else 0.0


def _after_close(last: np.ndarray) -> np.ndarray:
    """When bars end, in ns: the venue gives their last millisecond."""
    return (last.astype(np.int64) + 1) * 1_000_000


def _now() -> int:
    return pd.Timestamp.now("UTC").value


async def _bars(rest: Rest, name: str, step: str, since: int, until: int, count: int) -> np.ndarray:
    """The `count` bars from `since` to `until` (ns); fewer are cheaper for the venue."""
    within = {"startTime": since // 1_000_000, "endTime": until // 1_000_000 - 1}
    answer = await rest.insist("klines", list, symbol=name, interval=step, limit=count, **within)
    return np.array(answer, dtype=float).reshape(-1, 12)


async def _payments(rest: Rest, since: int) -> list[dict]:
    """The funding of all perpetuals from `since` (ns) on."""
    found, start = [], since // 1_000_000
    while True:
        page = await rest.insist("fundingRate", list, startTime=start, limit=MOST_PAYMENTS)
        found += page
        if len(page) < MOST_PAYMENTS:
            return found
        start = page[-1]["fundingTime"]
