"""Requests to one venue, paced by what it says of its limits."""

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from typing import Self

import aiohttp
import msgspec

logger = logging.getLogger(__name__)


def passes(status: int) -> bool:
    """Whether what was refused with it may work later. Venues say 403 also to an address that asked too much."""
    return status in (403, 408, 418, 429) or status >= 500


class Refused(Exception):
    """The venue answered, and not with what was asked for. `body` says why."""

    def __init__(self, status: int, address: str, body: bytes):
        self.status, self.body = status, body
        super().__init__(f"{status} from {address}: {body[:200].decode('utf-8', 'replace')}")

    @property
    def passing(self) -> bool:
        """Whether the same request may work later."""
        return passes(self.status)


class Rest:
    """
    `async with Rest(...)`. `rest` reads from the headers of an answer for how many seconds nobody should ask again.
    When the venue refuses and says how long, nobody does.
    """

    def __init__(
        self, base: str, rest: Callable[[Mapping[str, str]], float] = lambda headers: 0.0, timeout: float = 10.0
    ):
        self.base, self.rest, self.timeout = base, rest, timeout
        self._session: aiohttp.ClientSession | None = None
        self._resume = 0.0

    async def __aenter__(self) -> Self:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self

    async def __aexit__(self, *why: object) -> None:
        if self._session is not None:
            await self._session.close()

    async def insist[T](self, path: str, kind: type[T], **params: str | int) -> T:
        """Asks until it is answered. Raises only when the venue would refuse it for ever."""
        wait = 1.0
        while True:
            try:
                return await self.get(path, kind, **params)
            except (aiohttp.ClientError, TimeoutError, Refused) as why:
                if isinstance(why, Refused) and not why.passing:
                    raise
                logger.warning("no answer yet: %r", why)
            await asyncio.sleep(wait)
            wait = min(2 * wait, 30.0)

    async def get[T](self, path: str, kind: type[T], **params: str | int) -> T:
        """The answer, read as `kind`; where that says number, a text of one is taken too."""
        if self._session is None:
            raise RuntimeError("use it as `async with Rest(...) as rest`")
        while (wait := self._resume - time.monotonic()) > 0:
            await asyncio.sleep(wait)
        async with self._session.get(self.base + path, params=params) as answer:
            body = await answer.read()
            told = float(answer.headers.get("Retry-After", 0)) if answer.status >= 400 else self.rest(answer.headers)
            self._resume = max(self._resume, time.monotonic() + told)
            if answer.status >= 400:
                raise Refused(answer.status, str(answer.url), body)
        return msgspec.json.decode(body, type=kind, strict=False)
