"""The socket and the requests against a venue of our own that drops, stalls, splits and refuses."""

import asyncio
import time

import pytest
from aiohttp import web
from picows import WSCloseCode, WSInvalidStatusError, WSListener, WSMsgType, ws_create_server
from qx.live import socket as sockets
from qx.live.rest import Refused, Rest
from qx.live.socket import Socket


class Venue(WSListener):
    """`script(venue, transport)` runs on every connection; what the client says is kept."""

    def __init__(self, script, said):
        self.script, self.said = script, said

    def on_ws_connected(self, transport):
        self.script(transport, len(self.said))
        self.said.append([])

    def on_ws_frame(self, transport, frame):
        if frame.msg_type in (WSMsgType.TEXT, WSMsgType.PING):
            self.said[-1].append(frame.get_payload_as_bytes() if frame.msg_type == WSMsgType.TEXT else "ping")


def heard_from(script, seconds: float, monkeypatch, **options):
    """What the client heard, what it said on each connection, and what the socket went through."""
    monkeypatch.setattr(sockets, "SHORTEST", 0.02)

    async def play():
        heard, said = [], []
        # it does not answer pings
        server = await ws_create_server(lambda request: Venue(script, said), "127.0.0.1", 0, enable_auto_pong=False)
        port = server.sockets[0].getsockname()[1]
        opened = []
        socket = Socket(
            f"ws://127.0.0.1:{port}/", lambda m, t: heard.append(m), opened=lambda: opened.append(len(heard)), **options
        )
        running = asyncio.create_task(socket.run())
        await asyncio.sleep(seconds)
        running.cancel()
        await asyncio.wait([running])
        server.close()
        assert len(opened) == socket.seen.connected
        return heard, said, socket.seen

    return asyncio.run(play())


def test_every_connection_carries_the_headers(monkeypatch):
    monkeypatch.setattr(sockets, "SHORTEST", 0.02)
    asked = []

    class Drops(WSListener):
        def on_ws_connected(self, transport):
            transport.disconnect()

    def take(request):
        asked.append(request.headers.get("Authorization"))
        return Drops()

    async def play():
        server = await ws_create_server(take, "127.0.0.1", 0)
        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        running = asyncio.create_task(Socket(address, lambda m, t: None, headers={"Authorization": "Bearer x"}).run())
        await asyncio.sleep(0.3)
        running.cancel()
        await asyncio.wait([running])
        server.close()

    asyncio.run(play())
    assert len(asked) > 1 and set(asked) == {"Bearer x"}


def text(transport, message: bytes, last=True, kind=WSMsgType.TEXT):
    transport.send(kind, message, fin=last)


def test_a_dropped_connection_is_opened_again_and_greeted(monkeypatch):
    def script(transport, count):
        text(transport, b"%d" % count)
        if count < 2:
            asyncio.get_running_loop().call_later(0.05, transport.disconnect)

    heard, said, seen = heard_from(script, 0.6, monkeypatch, hello=[b"a", b"b"])
    assert heard == [b"0", b"1", b"2"] and said == [[b"a", b"b"]] * 3 and seen.connected == 3


def test_a_close_by_the_venue_is_answered_and_healed(monkeypatch):
    def script(transport, count):
        text(transport, b"%d" % count)
        if count == 0:
            transport.send_close(WSCloseCode.GOING_AWAY, b"maintenance")

    heard, _, seen = heard_from(script, 0.4, monkeypatch)
    assert heard == [b"0", b"1"] and seen.connected == 2


def test_a_message_in_parts_is_put_together(monkeypatch):
    def script(transport, count):
        text(transport, b"")
        text(transport, b"one ", last=False)
        text(transport, b"two ", last=False, kind=WSMsgType.CONTINUATION)
        text(transport, b"three", kind=WSMsgType.CONTINUATION)
        text(transport, b"never ends", last=False)
        text(transport, b"whole")

    heard, _, seen = heard_from(script, 0.2, monkeypatch)
    assert heard == [b"one two three", b"whole"]
    assert (seen.messages, seen.split, seen.torn) == (2, 1, 1)


@pytest.mark.parametrize("ping, asked", [(None, "ping"), ("PING", b"PING")])
def test_silence_is_questioned_and_then_ended(monkeypatch, ping, asked):
    heard, said, seen = heard_from(lambda transport, count: None, 1.0, monkeypatch, silence=0.2, ping=ping)
    assert seen.connected >= 2 and said[0] == [asked]


def test_a_message_that_cannot_be_read_costs_nothing(monkeypatch):
    def script(transport, count):
        text(transport, b"bad")
        text(transport, b"good")

    monkeypatch.setattr(sockets, "SHORTEST", 0.02)

    async def play():
        heard = []

        def hear(message, received):
            if message == b"bad":
                raise ValueError(message)
            heard.append(message)

        server = await ws_create_server(lambda request: Venue(script, []), "127.0.0.1", 0)
        socket = Socket(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/", hear)
        running = asyncio.create_task(socket.run())
        await asyncio.sleep(0.2)
        running.cancel()
        await asyncio.wait([running])
        server.close()
        return heard, socket.seen

    heard, seen = asyncio.run(play())
    assert heard == [b"good"] and (seen.connected, seen.raised) == (1, 1)


def test_nobody_there_is_tried_again_and_nothing_can_be_said(monkeypatch):
    monkeypatch.setattr(sockets, "SHORTEST", 0.02)

    async def play():
        socket = Socket("ws://127.0.0.1:1/", lambda m, t: None)
        with pytest.raises(ConnectionError):
            socket.send(b"hello")
        running = asyncio.create_task(socket.run())
        await asyncio.sleep(0.3)
        running.cancel()
        await asyncio.wait([running])
        return socket.seen

    seen = asyncio.run(play())
    assert seen.failed >= 2 and seen.connected == 0


def answers(*replies):
    """Asks a venue that gives these replies in turn; returns what was got, or the error, and when."""

    async def play():
        left, got = list(replies), []

        async def reply(request):
            status, body, headers = left.pop(0)
            return web.Response(status=status, body=body, headers=headers)

        app = web.Application()
        app.router.add_get("/v1/thing", reply)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        began = time.monotonic()
        async with Rest(
            f"http://127.0.0.1:{port}/v1/", rest=lambda h: 0.3 if int(h.get("Used", 0)) > 10 else 0.0
        ) as rest:
            for _ in replies:
                try:
                    got.append((await rest.get("thing", object, symbol="A"), time.monotonic() - began))
                except Refused as why:
                    got.append((why, time.monotonic() - began))
        await runner.cleanup()
        return got

    return asyncio.run(play())


def test_an_answer_is_read_and_a_busy_venue_is_left_alone():
    (first, _), (second, at) = answers((200, b'{"a": [1]}', {"Used": "11"}), (200, b"2", {}))
    assert first == {"a": [1]} and second == 2 and at >= 0.3


def test_a_refusal_keeps_what_the_venue_said():
    (why, _), (again, at) = answers((429, b'{"msg": "slow down"}', {"Retry-After": "1"}), (200, b"1", {}))
    assert why.status == 429 and why.passing and b"slow down" in why.body and again == 1 and at >= 1.0
    ((why, _),) = answers((400, b"no such symbol", {}))
    assert not why.passing and "no such symbol" in str(why)


def refused_with(status: int, monkeypatch):
    """The socket's `seen` after a while at a venue that answers every request to connect with this status."""
    monkeypatch.setattr(sockets, "SHORTEST", 0.02)
    monkeypatch.setattr(sockets, "REFUSED", 0.05)

    async def refuse(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(f"HTTP/1.1 {status} X\r\nContent-Length: 2\r\nConnection: close\r\n\r\nno".encode())
        await writer.drain()
        writer.close()

    async def play():
        server = await asyncio.start_server(refuse, "127.0.0.1", 0)
        socket = Socket(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/", lambda m, t: None)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(socket.run(), 0.6)
        server.close()
        return socket.seen

    return asyncio.run(play())


@pytest.mark.parametrize("status", [403, 429, 500, 503])
def test_a_venue_that_refuses_a_connection_for_now_is_asked_again(status, monkeypatch):
    seen = refused_with(status, monkeypatch)
    assert 2 <= seen.failed < 12 and seen.connected == 0


@pytest.mark.parametrize("status", [401, 404])
def test_a_refusal_for_ever_ends_the_socket(status, monkeypatch):
    with pytest.raises(WSInvalidStatusError):
        refused_with(status, monkeypatch)
