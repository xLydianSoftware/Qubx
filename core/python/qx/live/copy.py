"""The state and journal of a run in Redis too, so that it goes on after its machine and its disk are gone."""

import json
import logging
import sqlite3
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any

import redis

from qx.live.store import Record, Store

logger = logging.getLogger(__name__)

KEEP = 50_000  # records; a start needs those since the last decision, others may read more
POLL = 0.25
WAITS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
PATIENCE = 60.0  # seconds that a start waits for Redis
# a server that died without a word costs seconds; without these it costs the minutes that TCP goes on trying
LIMITS: dict[str, Any] = {"socket_connect_timeout": 2.0, "socket_timeout": 5.0, "socket_keepalive": True}

# all of it or nothing, and only on top of what we know to be there
ADD = """
local last = redis.call('xrevrange', KEYS[1], '+', '-', 'count', 1)
if (last[1] and last[1][1] or '0-0') ~= ARGV[1] then return 0 end
redis.call('set', KEYS[2], ARGV[2])
for i = 4, #ARGV, 2 do
    redis.call('xadd', KEYS[1], 'maxlen', '~', ARGV[3], ARGV[i] .. '-0', 'record', ARGV[i + 1])
end
return 1
"""


class Overtaken(RuntimeError):
    """Another run writes under our name."""


class Copy:
    """
    Follows the file of a run on a thread of its own, which the run never waits for. `<name>:journal` is a stream whose
    ids are those of the records, `<name>:kept` all that is not in the journal, both of the same moment.
    """

    def __init__(self, url: str, name: str, waits: tuple[float, ...] = WAITS, patience: float = PATIENCE):
        self.name, self.waits, self.patience = name, waits, patience
        self.trouble: str | None = None  # why the last write failed
        self.since = monotonic()  # when it last had everything
        self.place = 0  # the last record that it has for certain
        self.overtaken: Overtaken | None = None  # the run must end
        self.seen: dict[str, dict[str, Any]] = {}  # for those who look at the run, as `state:<name>:<key>`
        self._seen: dict[str, dict[str, Any]] = {}  # those that are written
        self._redis = redis.Redis.from_url(url, decode_responses=True, **LIMITS)
        self._journal, self._kept = f"qx:{name}:journal", f"qx:{name}:kept"
        self._add = self._redis.register_script(ADD)
        self._stop = Event()
        self._thread: Thread | None = None

    # before the run

    def recall(self, path: str | Path) -> None:
        """
        Brings the file up to the copy. On a new machine that is all of it. A file that is ahead stays as it is, and
        without Redis there is no start: the copy could know of positions that the file does not.
        """
        self._wait_for_redis()
        store = Store(path)
        try:
            newest, last = store.newest(), self._last()
            if last is None:
                return
            if last.id <= newest:
                self._same(store, last)
                return
            with self._redis.pipeline(transaction=True) as ask:
                ask.xrange(self._journal, f"{newest or 0}-0")
                ask.get(self._kept)
                entries, kept = ask.execute()
            records = [_record(*entry) for entry in entries]
            if newest:
                if records[0].id != newest:
                    raise Overtaken(f"{self.name}: the copy has no record {newest}, where the file ends")
                self._same(store, records.pop(0))
            store.restore(records, json.loads(kept))
            logger.info("%s: %d records from the copy, up to %d", self.name, len(records), records[-1].id)
        finally:
            store.close()

    def _wait_for_redis(self) -> None:
        end, wait = monotonic() + self.patience, 0.25
        while True:
            try:
                self._redis.ping()
                return
            except redis.RedisError as why:
                if monotonic() + wait > end:
                    raise ConnectionError(f"{self.name} does not start: no answer from Redis: {why}") from why
                logger.warning("%s waits for Redis: %s", self.name, why)
            sleep(wait)
            wait = min(2 * wait, 8.0)

    # while it runs

    def start(self, path: str | Path) -> None:
        self._thread = Thread(target=self._run, args=(path,), name="copy", daemon=True)
        self._thread.start()

    def stop(self, within: float = 20.0) -> bool:
        """Whether the copy has everything; it is given `within` seconds for it."""
        assert self._thread is not None
        self._stop.set()
        self._thread.join(within)
        if missing := self._thread.is_alive() or self.trouble is not None:
            logger.error("%s: the copy lacks the end of the run: %s", self.name, self.trouble or "it takes too long")
        return not missing

    def _run(self, path: str | Path) -> None:
        store = Store(path, safe=False)
        place: int | None = None  # None: ask Redis
        seen, failed = None, 0
        while self.overtaken is None:
            last = self._stop.is_set()
            try:
                if place is None:
                    known = self._last()
                    if known:
                        self._same(store, known)
                    place, seen = known.id if known else 0, None
                if (version := store.version()) != seen:
                    place, seen = self._write(store, place), version
                self._show()
                failed, self.trouble, self.since, self.place = 0, None, monotonic(), place or 0
            except Overtaken as why:
                self.overtaken, self.trouble = why, str(why)
                logger.error("%s", why)
            except (redis.RedisError, sqlite3.OperationalError) as why:
                # it may have arrived all the same
                place, failed, self.trouble = None, failed + 1, f"{type(why).__name__}: {why}"
                logger.warning("%s: the copy is behind: %s", self.name, self.trouble)
            if last and not failed:
                break
            wait = self.waits[min(failed, len(self.waits)) - 1] if failed else POLL
            if last:
                sleep(min(wait, 1.0))
            else:
                self._stop.wait(wait)
        store.close()

    def _write(self, store: Store, place: int) -> int | None:
        """Up to where the copy is now; None: it did not end where we thought."""
        records, kept = store.moment(max(place, store.newest() - KEEP))
        rows = [text for r in records for text in (r.id, json.dumps([r.time, r.kind, r.body]))]
        added = self._add([self._journal, self._kept], [f"{place}-0", json.dumps(kept), KEEP, *rows])
        return (records[-1].id if records else place) if added else None

    def _show(self) -> None:
        for key, value in self.seen.items():
            if self._seen.get(key) is not value:
                self._redis.set(f"state:{self.name}:{key}", json.dumps(value, allow_nan=False))
                self._seen[key] = value

    def _last(self) -> Record | None:
        found: Any = self._redis.xrevrange(self._journal, count=1)
        return _record(*found[0]) if found else None

    def _same(self, store: Store, theirs: Record) -> None:
        """Both had the same history up to this record."""
        ours = store.after(theirs.id - 1, most=1)
        if json.dumps(ours) != json.dumps([theirs]):  # as text, since a NaN is not equal to itself
            raise Overtaken(f"{self.name}: file and copy are of different runs: {ours} is {theirs} there")


def _record(id: str, fields: dict[str, str]) -> Record:
    return Record(int(id.split("-")[0]), *json.loads(fields["record"]))
