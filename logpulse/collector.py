"""Collector: every watchdog emits events here; they land in one SQLite table (UTC, batched)."""
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone

from .schema import SQLITE_DDL

DEFAULT_DB = "logpulse.db"


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ts(value):
    return value.isoformat(sep=" ", timespec="microseconds") if isinstance(value, datetime) else str(value)


class Collector:
    """Thread-safe batched writer. Flushes every `batch` events or `flush_s` seconds."""

    def __init__(self, db_path=DEFAULT_DB, batch=500, flush_s=1.0):
        self.db_path = db_path
        self.batch, self.flush_s = batch, flush_s
        self._buf, self._lock = [], threading.Lock()
        self._last_flush = time.monotonic()
        self.total = 0
        with self.connect() as con:
            con.executescript(SQLITE_DDL)

    def connect(self):
        con = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def emit(self, events):
        rows = [(_ts(e["ts"]), e["source"], e["host"], e["component"], e["level"], e["content"],
                 e["label"], e["session"], json.dumps(e["metrics"]) if e.get("metrics") else None, e["raw"])
                for e in events]
        with self._lock:
            self._buf.extend(rows)
            due = len(self._buf) >= self.batch or time.monotonic() - self._last_flush >= self.flush_s
        if due:
            self.flush()

    def flush(self):
        with self._lock:
            rows, self._buf = self._buf, []
            self._last_flush = time.monotonic()
        if not rows:
            return
        with self.connect() as con:
            con.executemany("INSERT INTO events (ts, source, host, component, level, content, label, session,"
                            " metrics, raw) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        self.total += len(rows)

    def heartbeat(self, watchdog, status="ok", events=0, info=None):
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO heartbeats VALUES (?,?,?,?,?)",
                        (watchdog, _ts(utcnow()), status, events, json.dumps(info or {})))
