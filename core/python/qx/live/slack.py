"""A sink that tells people in Slack when a run starts, ends, holds or fails, what was asked of it and what it says."""

import json
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from qx.live.rows import iso
from qx.live.store import Record

WAITS = 10.0  # seconds for an answer
LONGEST = 2900  # characters of a block, of which Slack takes 3000


class Slack:
    """
    `errors` and `messages`: channels of their own for what goes wrong and for what the strategy says; without them it
    all goes to `channel`. The same trouble is told once in `quiet`.
    """

    name = "slack"

    def __init__(
        self,
        token: str,
        run: str,
        channel: str,
        errors: str | None = None,
        messages: str | None = None,
        environment: str = "research",
        quiet: str = "10min",
        url: str = "https://slack.com/api",
    ):
        self.run, self.environment, self.url = run, environment, url
        self.channels = {"error": errors or channel, "message": messages or channel, "": channel}
        self._head = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"}
        self._quiet = pd.Timedelta(quiet).value
        self._told: dict[str, int] = {}  # by trouble, when
        self._sent = 0  # up to this record

    def write(self, records: list[Record]) -> None:
        for record in records:
            if record.id > self._sent:
                self._tell(record)
                self._sent = record.id

    def close(self) -> None:
        pass

    def _tell(self, record: Record) -> None:
        body, details = record.body, {}
        where, trouble = f"[{self.run}] ", None
        match record.kind:
            case "start":
                text, kind = f":rocket: {where}Strategy has started in {self.environment}", ""
            case "stop":
                text, kind = f":checkered_flag: {where}Strategy has stopped in {self.environment}", ""
                details = {"Why": body["why"]}
            case "error":
                text, kind = f":rotating_light: {where}ALERT: Strategy error in {self.environment}", "error"
                details, trouble = {"Error Type": body["error"], "Error Message": body["message"]}, body["error"]
            case "hold" if body["late"]:
                text, kind, trouble = f":hourglass: {where}No decision, data are late", "error", "hold"
                details = {"Late": ", ".join(sorted({stream for stream, _ in body["late"]}))}
            case "action":
                text, kind = f":wrench: {where}{body['name']} was asked for", ""
                details = body["params"] | {"Orders": body["orders"]}
            case "message":
                text, kind = f"{where}{body['text']}", "message"
            case _:
                return
        if trouble and record.time - self._told.get(trouble, -self._quiet) < self._quiet:
            return
        self._post(self.channels[kind], text, {k: str(v) for k, v in details.items()}, record.time)
        if trouble:
            self._told[trouble] = record.time

    def _post(self, channel: str, text: str, details: dict[str, str], time: int) -> None:
        lines = [text, *(f"*{name}*: `{value}`" for name, value in details.items())]
        said: Any = {"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)[:LONGEST]}}
        at = f"*Environment:* {self.environment}  *Time:* {iso(time)[:19]} UTC"
        when = {"type": "context", "elements": [{"type": "mrkdwn", "text": at}]}
        body = {"channel": channel, "text": text[:LONGEST], "blocks": [said, when]}
        request = Request(f"{self.url}/chat.postMessage", json.dumps(body).encode(), self._head)
        with urlopen(request, timeout=WAITS) as answer:
            told = json.loads(answer.read())
        if not told.get("ok"):
            raise RuntimeError(f"Slack refuses a message to {channel}: {told.get('error')}")
