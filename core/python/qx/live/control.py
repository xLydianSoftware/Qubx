"""Actions of a live run over HTTP, and whether it is alive and ready."""

import json
import logging
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as TooLate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

from qx.actions import Action, actions_of
from qx.live.builtin import EVERY_RUN
from qx.live.live import Live
from qx.live.seen import finite
from qx.live.store import Store

logger = logging.getLogger(__name__)

PATIENCE = 30.0  # seconds that a caller waits; an action that has not begun by then never does
LONGEST = 1 << 20  # bytes of a request
PAUSED = "paused"  # what it is saved as


class Actions:
    """Those of every run and of this strategy. All of it happens on the thread that trades, between two steps."""

    def __init__(self, live: Live, store: Store):
        self.live, self.store = live, store
        own = actions_of(live.strategy)
        if taken := {a.name for a in own} & {a.name for a in EVERY_RUN}:
            raise ValueError(f"every run has the action {', '.join(sorted(taken))}: take another name")
        if odd := [a.name for a in own if "state" in a.gets and not hasattr(live.strategy, "state")]:
            raise TypeError(f"{', '.join(odd)} asks for the state, which only a StatefulStrategy has")
        self.known: dict[str, Action] = {a.name: a for a in [*EVERY_RUN, *own]}
        live.paused = (store.load_state(PAUSED) or {"paused": False})["paused"]

    def run(self, name: str, params: dict[str, Any], now: int) -> Any:
        action = self.known[name]
        values = action.checked(params)
        note = None if action.read_only else {"name": name, "params": params}

        def does(book: Any = None, orders: Any = None, state: Any = None) -> Any:
            have = {"self": self.live.strategy, "run": self.live, "names": self.live.names}
            have |= {"book": book, "orders": orders, "state": state}
            return action.function(**{of: have[of] for of in action.gets}, **values)

        if action.gets & {"book", "orders", "state"}:
            return self.live.act(does, note)
        answer = does()
        if note:
            with self.store.step():
                self.store.record(now, "action", **note, orders=0)
                self.store.save_state(PAUSED, now, {"paused": self.live.paused})
        return answer


class Control:
    """
    GET /health: 503 when the thread that trades has stood still for minutes.
    GET /ready: 503 until the run trades, and while data are late or its copy fails.
    GET /actions, POST /actions/<name> with `{"params": {..}}`. There is no password: every program that
    reaches the port can trade. A page in a browser cannot, since a browser says where a request comes from.
    """

    def __init__(self, at: str, name: str):
        host, _, port = at.rpartition(":")
        self.name = name
        self.listed: list[dict[str, Any]] | None = None
        self.ready: Callable[[], bool] = lambda: False
        self.alive: Callable[[], bool] = lambda: True
        self.ask: Callable[[str, dict[str, Any]], Future[Any]] | None = None  # None: it does not trade yet, or any more
        self._server = ThreadingHTTPServer((host or "127.0.0.1", int(port)), _answering(self))
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = Thread(target=self._server.serve_forever, name="control", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.ask = None
        self._server.shutdown()
        self._server.server_close()

    def get(self, path: str) -> tuple[int, Any]:
        if path == "/health":
            return (200, {"status": "ok"}) if self.alive() else (503, {"detail": "it stands still"})
        if path == "/ready":
            return (200, {"status": "ready"}) if self.ready() else (503, {"detail": "not_ready"})
        if path != "/actions":
            return 404, {"detail": "Not Found"}
        if self.listed is None:
            return 503, {"detail": "it does not trade yet"}
        return 200, {"bot_id": self.name, "actions": self.listed}

    def post(self, path: str, body: bytes) -> tuple[int, Any]:
        name = path.removeprefix("/actions/")
        if self.ask is None or self.listed is None:
            return 503, {"detail": "it does not trade now"}
        if name not in {action["name"] for action in self.listed}:
            return 400, {"detail": f"Unknown action: {name}"}
        try:
            params = json.loads(body or b"{}").get("params", {})
            future = self.ask(name, dict(params))
        except (ValueError, TypeError, AttributeError):
            return 422, {"detail": 'the body is {"params": {..}}'}
        except RuntimeError:
            return 503, {"detail": "it does not trade any more"}
        try:
            answer = future.result(PATIENCE)
        except TooLate:
            if future.cancel():
                return 400, {"detail": f"Action '{name}' timed out after {PATIENCE}s and will not run"}
            return 400, {"detail": f"Action '{name}' is still running after {PATIENCE}s"}
        except Exception as why:
            return 400, {"detail": str(why)}
        said = answer if isinstance(answer, str) else None
        return 200, {"status": "ok", "data": None if said else answer, "message": said}


def _answering(control: Control) -> type[BaseHTTPRequestHandler]:
    class Answering(BaseHTTPRequestHandler):
        timeout = 10

        def do_GET(self) -> None:
            self._say(*control.get(self.path))

        def do_POST(self) -> None:
            if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                return self._say(403, {"detail": "it takes application/json, and nothing from a page in a browser"})
            size = int(self.headers.get("Content-Length", 0))
            if size > LONGEST:
                return self._say(413, {"detail": "too long"})
            self._say(*control.post(self.path, self.rfile.read(size)))

        def _say(self, code: int, what: Any) -> None:
            text = json.dumps(finite(what), default=_plain).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug(format, *args)

    return Answering


def _plain(value: Any) -> Any:
    """An answer may hold arrays and numbers of numpy."""
    if hasattr(value, "tolist"):
        return finite(value.tolist())
    return str(value)
