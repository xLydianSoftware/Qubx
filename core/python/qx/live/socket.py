"""One web socket that heals itself: whole messages come out, whatever happens to the connection."""

import asyncio
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from picows import (
    WSAutoPingStrategy,
    WSCloseCode,
    WSError,
    WSFrame,
    WSInvalidStatusError,
    WSInvalidURL,
    WSListener,
    WSMsgType,
    WSTransport,
    ws_connect,
)

from qx.live.rest import passes

logger = logging.getLogger(__name__)
# it tells of every connection, with our own address
logging.getLogger("picows").setLevel(logging.WARNING)

SHORTEST, LONGEST = 0.5, 30.0  # seconds between two attempts to connect
REFUSED = 5.0  # at least so long after a venue has answered and refused
HEALTHY = 30.0  # a connection that lasted so long was a good one


@dataclass
class Seen:
    """What the socket went through. One dropped or split message is only ever noticed as a number here."""

    connected: int = 0
    failed: int = 0
    messages: int = 0
    split: int = 0  # came in several frames
    torn: int = 0  # began and never ended
    raised: int = 0  # our own `hear` failed


class Socket:
    """
    `hear(message, received)` is called with each message and when it came, in ns. `hello`: what to say on every new
    connection, such as subscriptions, `apart` seconds from one another. `opened()` is called on every new connection,
    before anything is heard, and `closed()` when it is lost: from then on what was known through it is old.

    After `silence` seconds without traffic it asks for a sign of life, with the text `ping` or, without one, the
    protocol's own; after as many again it connects anew. Any traffic counts as one: not every venue answers.
    `headers` go with every request to connect, such as an authorization.
    """

    def __init__(
        self,
        address: str,
        hear: Callable[[bytes, int], None],
        hello: Sequence[bytes] = (),
        opened: Callable[[], None] = lambda: None,
        closed: Callable[[], None] = lambda: None,
        silence: float = 15.0,
        ping: str | None = None,
        apart: float = 0.0,
        name: str = "socket",
        headers: Mapping[str, str] | None = None,
    ):
        self.address, self.hear, self.hello = address, hear, hello
        self.opened, self.closed = opened, closed
        self.silence, self.ping, self.apart, self.name = silence, ping, apart, name
        self.headers = headers or {}
        self.seen = Seen()
        self._transport: WSTransport | None = None

    async def run(self) -> None:
        """Until it is cancelled. Raises when the venue refuses the connection and always would."""
        wait = SHORTEST
        while True:
            began = time.monotonic()
            try:
                await self._once()
            except WSInvalidURL:
                raise
            except (OSError, TimeoutError, ValueError, WSError) as why:
                self.seen.failed += 1
                logger.warning("%s: no connection: %r", self.name, why)
                if isinstance(why, WSInvalidStatusError) and why.response:
                    if not passes(why.response.status):
                        raise
                    wait = max(wait, REFUSED)
            if time.monotonic() - began > HEALTHY:
                wait = SHORTEST
            # by chance, or all who lost the venue come back in the same moment
            await asyncio.sleep(wait * random.uniform(0.5, 1.5))
            wait = min(2 * wait, LONGEST)

    def send(self, message: bytes | str) -> None:
        """Raises when there is no connection: what is not sent must not look sent."""
        if self._transport is None:
            raise ConnectionError(f"{self.name} is not connected")
        self._transport.send(WSMsgType.TEXT, message)

    def is_open(self) -> bool:
        return self._transport is not None

    def drop(self) -> None:
        """Connects anew: for who hears that what comes is wrong or stale."""
        if self._transport is not None:
            self._transport.disconnect()

    async def _once(self) -> None:
        transport, _ = await ws_connect(
            # one for each connection
            lambda: _Listener(self),
            self.address,
            extra_headers=self.headers,
            enable_auto_ping=True,
            auto_ping_idle_timeout=self.silence,
            auto_ping_reply_timeout=self.silence,
            auto_ping_strategy=WSAutoPingStrategy.PING_WHEN_IDLE,
        )
        greeting = asyncio.create_task(self._greet())
        try:
            await transport.wait_disconnected()
        finally:
            greeting.cancel()
            self._transport = None
            self.closed()
            transport.disconnect()

    async def _greet(self) -> None:
        for message in self.hello:
            self.send(message)
            await asyncio.sleep(self.apart)


class _Listener(WSListener):
    def __init__(self, socket: Socket):
        self.socket = socket
        self.begun = bytearray()

    def on_ws_connected(self, transport: WSTransport) -> None:
        # messages can come before ws_connect returns
        self.socket._transport = transport
        self.socket.seen.connected += 1
        self.socket.opened()

    def send_user_specific_ping(self, transport: WSTransport) -> None:
        if self.socket.ping is None:
            transport.send_ping()
        else:
            transport.send(WSMsgType.TEXT, self.socket.ping)

    def on_ws_frame(self, transport: WSTransport, frame: WSFrame) -> None:
        received = time.time_ns()
        transport.notify_user_specific_pong_received()
        kind = frame.msg_type
        if kind == WSMsgType.CLOSE:
            why = (frame.get_close_message() or b"").decode("utf-8", "replace")
            logger.warning("%s: closed by the venue: %s %s", self.socket.name, frame.get_close_code(), why)
            transport.send_close(WSCloseCode.OK)
            transport.disconnect()
        elif kind in (WSMsgType.TEXT, WSMsgType.BINARY, WSMsgType.CONTINUATION):
            # the frame's own memory is used again after this call
            self._collect(frame.get_payload_as_bytes(), kind == WSMsgType.CONTINUATION, frame.fin, received)

    def _collect(self, part: bytes, goes_on: bool, last: bool, received: int) -> None:
        seen = self.socket.seen
        if self.begun and not goes_on:
            seen.torn += 1
            self.begun.clear()
        if goes_on or not last:
            self.begun += part
            if not last:
                return
            seen.split += 1
            part = bytes(self.begun)
            self.begun.clear()
        if not part:
            return
        seen.messages += 1
        try:
            self.socket.hear(part, received)
        except Exception:
            # one message we cannot read must not cost the connection
            seen.raised += 1
            logger.exception("%s: cannot take %r", self.socket.name, part[:200])
