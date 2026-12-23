"""A run tells people what they should know, once, against a server that only looks like Slack."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest
from qx.live.sinks import Delivery
from qx.live.slack import Slack
from qx.live.store import Store
from servers import until

MINUTE = 60 * 10**9


@pytest.fixture
def slack():
    """Its url, what came, and the answers that are not the usual one."""
    came, answers = [], []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            answer = answers.pop(0) if answers else {"ok": True}
            if answer.get("ok"):
                came.append((self.path, self.headers["Authorization"], body))
            text = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api", came, answers
    server.shutdown()
    server.server_close()


def test_people_are_told_once_and_nothing_is_lost(slack, tmp_path):
    url, came, answers = slack
    answers += [{"ok": True}, {"ok": False, "error": "ratelimited"}]
    sink = Slack("token", "bot", "#runs", errors="#errors", environment="test", url=url)
    one = Delivery(tmp_path / "a.db", sink, (0.05,))
    one.start()
    store = Store(tmp_path / "a.db")
    store.record(0, "start", capital=1.0)
    store.record(1, "fill", instrument="X:A")
    for k in range(25):
        store.record(k * MINUTE, "hold", late=[["px", "X:A"], ["px", "X:B"]], paused=False)
    store.record(3, "hold", late=[], paused=True)
    store.record(4, "message", text="the *market* moves")
    store.record(5, "action", name="pause", params={}, orders=0)
    store.record(6, "error", error="OSError", message="no network")
    store.record(7, "stop", why="SIGTERM")
    until(lambda: store.place("slack") == store.newest())
    one.stop()
    assert not answers and {(path, token) for path, token, _ in came} == {("/api/chat.postMessage", "Bearer token")}
    assert [(body["channel"], body["text"]) for _, _, body in came] == [
        ("#runs", ":rocket: [bot] Strategy has started in test"),
        *[("#errors", ":hourglass: [bot] No decision, data are late")] * 3,
        ("#runs", "[bot] the *market* moves"),
        ("#runs", ":wrench: [bot] pause was asked for"),
        ("#errors", ":rotating_light: [bot] ALERT: Strategy error in test"),
        ("#runs", ":checkered_flag: [bot] Strategy has stopped in test"),
    ]
    assert "*Error Message*: `no network`" in came[-2][2]["blocks"][0]["text"]["text"]


def test_trouble_is_told_and_what_happens_every_day_is_not(slack, tmp_path):
    url, came, _ = slack
    path = tmp_path / "a.db"
    one = Delivery(path, Slack("token", "bot", "#runs", errors="#errors", environment="test", url=url), (0.05,))
    one.start()
    store = Store(path)
    for k in range(5):
        store.record(k * MINUTE, "decision", late=[["px", f"X:{n:02}"] for n in range(12)])
        store.record(k * MINUTE, "refused", instrument="X:A", qty=2.0, why="invalid quantity")
        store.record(k * MINUTE, "refused", instrument="X:A", qty=2.0, why="below lot")
    store.record(5, "message", text="no decisions from 1 until 2", trouble="missed")
    fine = {"waiting": 0, "delay": None, "paused": False, "behind": {}}
    for k, (trouble, raised) in enumerate([({"copy": "no answer"}, 0), ({}, 1), ({"copy": "no answer"}, 2)]):
        store.record(k * MINUTE, "health", **fine, late=[], trouble=trouble, connections={"bars": {"raised": raised}})
    store.record(3 * MINUTE, "health", **fine, late=["events"], trouble={"copy": "gone"}, connections={})
    until(lambda: store.place("slack") == store.newest())
    one.stop()
    assert [body["text"].partition("[bot] ")[2] for _, _, body in came] == [
        "No orders for what is late",
        "An order was refused: invalid quantity",
        "no decisions from 1 until 2",
        "Something is wrong for more than a minute",
        "Something is wrong for more than a minute",
    ]
    assert {body["channel"] for _, _, body in came} == {"#errors"}
    said = [body["blocks"][0]["text"]["text"] for _, _, body in came]
    assert "X:09 and 2 more" in said[0] and "*bars*: `sends messages that cannot be read`" in said[3]
    assert "*copy*: `gone`" in said[4] and "events" not in said[4]
