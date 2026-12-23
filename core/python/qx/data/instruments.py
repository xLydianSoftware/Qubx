"""Every listing the instrument service knows, with its trading rules over time."""

import json
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property

import numpy as np
import pandas as pd

from qx.data import settings
from qx.data.fees import Fees
from qx.data.store import write_atomic
from qx.market import Instrument

MAX_AGE = "12h"
FOREVER = np.iinfo(np.int64).max


@dataclass(frozen=True, slots=True)
class Rules:
    """What a venue asked of an order from `since` (ns) on."""

    since: int
    tick: float
    lot: float
    min_notional: float
    multiplier: float | None


@dataclass(frozen=True, slots=True)
class Listing:
    """One life of a symbol on an exchange; a symbol listed again is another listing."""

    exchange: str
    symbol: str
    kind: str
    base: str
    # CRYPTO, EQUITY, COMMODITY, ...
    underlying: str
    # what it is worth: "PEPE" for 1000PEPEUSDT
    asset: str
    quote: str
    inverse: bool
    # CoinGecko's id
    coin: str | None
    listed: int
    delisted: int
    rules: tuple[Rules, ...]

    @property
    def name(self) -> str:
        return f"{self.exchange}:{self.symbol}"

    def rules_at(self, at: int) -> Rules:
        """Those of that time; the first known ones before that."""
        return next((r for r in reversed(self.rules) if r.since <= at), self.rules[0])

    def contract(self, at: int) -> float:
        """How many coins one contract is, or how much money, if it is inverse."""
        if not (size := self.rules_at(at).multiplier):
            raise LookupError(f"the instrument service does not say how large a contract of {self.name} is")
        return size

    def coins(self, at: int) -> float:
        """What makes the venue's quantities ours, which are coins; those of an inverse contract stay contracts."""
        return 1.0 if self.inverse else self.contract(at)

    def instrument(self, at: int, fees: Fees) -> Instrument:
        r, contract, coins = self.rules_at(at), self.contract(at), self.coins(at)
        return Instrument(
            name=self.name,
            tick=r.tick,
            lot=float(f"{r.lot * coins:.12g}"),  # the float that its decimals give
            min_notional=r.min_notional,
            multiplier=contract / coins,
            inverse=self.inverse,
            taker=fees.taker,
            maker=fees.maker,
            base=self.base,
            quote=self.quote,
            listed=self.listed or None,
            delisted=None if self.delisted == FOREVER else self.delisted,
        )


@dataclass(frozen=True, slots=True)
class Own(Listing):
    """An instrument that no venue lists. It pays no funding and is never delisted."""

    given: Instrument

    @classmethod
    def of(cls, x: Instrument) -> "Own":
        exchange, _, symbol = x.name.partition(":")
        if not symbol:
            raise ValueError(f"an instrument is called EXCHANGE:SYMBOL, such as 'MINE:{x.name}', not {x.name!r}")
        return cls(exchange, symbol, "OWN", x.base, "", x.base, x.quote, x.inverse, None, 0, FOREVER, (), x)

    def coins(self, at: int) -> float:
        return 1.0

    def instrument(self, at: int, fees: Fees) -> Instrument:
        return self.given


class Instruments:
    """Listings by exchange, read when first asked for."""

    def __init__(self, max_age: str = MAX_AGE):
        self._max_age = pd.Timedelta(max_age).total_seconds()
        self._known: dict[str, list[Listing]] = {}

    def of(self, exchange: str) -> list[Listing]:
        if exchange not in self._known:
            path = self._home / f"{exchange}.json"
            if not path.exists():
                raise LookupError(
                    f"no instruments on {exchange!r}; exchanges: {', '.join(self.exchanges)}. In place of the name of "
                    f"one that no venue lists give qx.Instrument('{exchange}:...', tick=, lot=, maker=, taker=)"
                )
            rows = json.loads(path.read_text())
            self._known[exchange] = [Listing(*row, tuple(Rules(*r) for r in rules)) for *row, rules in rows]
        return self._known[exchange]

    @property
    def exchanges(self) -> list[str]:
        return sorted(p.stem for p in self._home.glob("*.json"))

    @cached_property
    def _home(self):
        """The snapshot on disk, one file per exchange."""
        home = settings.cache_dir() / "instruments-2"
        stamp = home / "read"
        if not stamp.exists() or time.time() - stamp.stat().st_mtime > self._max_age:
            for exchange, rows in _download().items():
                write_atomic(home / f"{exchange}.json", json.dumps(rows).encode())
            write_atomic(stamp, b"")
        return home

    @cached_property
    def _by_symbol(self) -> dict[str, dict[str, list[Listing]]]:
        return defaultdict(dict)

    def find(self, name: str, at: int) -> Listing:
        """The listing of `EXCHANGE:SYMBOL` that traded at `at`, else the last one before."""
        exchange, _, symbol = name.partition(":")
        if exchange not in self._by_symbol:
            self._by_symbol[exchange] = _grouped(self.of(exchange), "symbol")
        found = _at(self._by_symbol[exchange].get(symbol, ()), at)
        if found is None:
            raise LookupError(f"{name!r} was not listed by {pd.Timestamp(at)}")
        return found

    def listed(self, exchange: str, start: int, stop: int) -> list[Listing]:
        """What traded at any time between `start` and `stop`, one listing per symbol."""
        alive = [x for x in self.of(exchange) if x.listed < stop and x.delisted > start]
        return [max(same, key=_last) for _, same in sorted(_grouped(alive, "symbol").items())]

    def twin(self, listing: Listing, exchange: str, at: int) -> Listing | None:
        """The same asset on another exchange, in the same quote currency if there is one."""
        same = [x for x in self.of(exchange) if x.asset == listing.asset]
        return _at([x for x in same if x.quote == listing.quote], at) or _at(same, at)


def _grouped(listings: Iterable[Listing], field: str) -> dict[str, list[Listing]]:
    out = defaultdict(list)
    for x in listings:
        out[getattr(x, field)].append(x)
    return out


def _at(listings: Iterable[Listing], at: int) -> Listing | None:
    """The one that ends last among those listed by then."""
    return max((x for x in listings if x.listed <= at), key=_last, default=None)


def _last(listing: Listing) -> tuple[int, int]:
    return listing.delisted, listing.listed


def _snapshot() -> list[dict]:
    import requests

    service = settings.instrument_service()
    url, token = service["url"].rstrip("/"), service["token"]
    answer = requests.get(f"{url}/snapshot", headers={"Authorization": f"Bearer {token}"}, timeout=60)
    answer.raise_for_status()
    return answer.json()["listings"]


def _download() -> dict[str, list]:
    out = defaultdict(list)
    for x in _snapshot():
        out[x["exchange"]].append(_row(x))
    if not out:
        raise LookupError("the instrument service has no listings")
    return out


def _row(x: dict) -> list:
    versions = x["versions"]
    now = versions[-1]
    rules = [
        [_ns(v["valid_from"], 0), v["tick_size"], v["lot_size"], v["min_notional"] or 0.0, v["contract_size"]]
        for v in versions
    ]
    coin = next((r["value"] for r in reversed(x["refs"] or []) if r["scheme"] == "coingecko"), None)
    return [
        x["exchange"], now["symbol"], x["market_type"], now["base"], x["underlying"]["kind"],
        x["underlying"]["code"], x["quote"], x["inverse"],
        coin, _ns(x["listed_at"], 0), _ns(x["delisted_at"], FOREVER), rules,
    ]  # fmt: skip


def _ns(time: str | None, missing: int) -> int:
    return missing if time is None else int(datetime.fromisoformat(time).timestamp()) * 10**9
