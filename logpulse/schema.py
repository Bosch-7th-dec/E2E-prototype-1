"""Unified event schema shared by every watchdog, loader and agent.

An event is a plain dict (fast to build in bulk) with these keys:
    ts         datetime (naive, UTC)
    source     dataset / watchdog name, e.g. "BGL", "eventlog", "usage"
    host       node / machine name ("" if unknown)
    component  subsystem that wrote the line
    level      TRACE | DEBUG | INFO | WARN | ERROR | FATAL
    content    message text only (no header) -> what Drain3 sees
    label      1 = labelled anomaly, 0 = labelled normal, None = unlabelled
    session    grouping id (HDFS block id, OpenStack instance) or ""
    metrics    dict of numeric metrics (usage watchdog) or None
    raw        original line (kept for evidence)
"""

LEVELS = ["TRACE", "DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
LEVEL_RANK = {lvl: i for i, lvl in enumerate(LEVELS)}
ERROR_LEVELS = {"ERROR", "FATAL"}

_LEVEL_ALIASES = {
    "V": "TRACE", "VERBOSE": "TRACE", "TRACE": "TRACE",
    "D": "DEBUG", "DEBUG": "DEBUG",
    "I": "INFO", "INFO": "INFO", "NOTICE": "INFO", "INFORMATION": "INFO",
    "W": "WARN", "WARN": "WARN", "WARNING": "WARN",
    "E": "ERROR", "ERR": "ERROR", "ERROR": "ERROR", "SEVERE": "ERROR",
    "F": "FATAL", "FATAL": "FATAL", "FAILURE": "FATAL", "CRIT": "FATAL", "CRITICAL": "FATAL",
    "ALERT": "FATAL", "EMERG": "FATAL", "PANIC": "FATAL",
}

FIELDS = ["ts", "source", "host", "component", "level", "content", "label", "session", "metrics", "raw"]


def norm_level(value):
    """Map any level spelling to one of LEVELS, or None if unknown."""
    if not value:
        return None
    return _LEVEL_ALIASES.get(str(value).strip().upper())


def make_event(ts, source, content, host="", component="", level="INFO",
               label=None, session="", metrics=None, raw=None):
    return {"ts": ts, "source": source, "host": host or "", "component": component or "",
            "level": level or "INFO", "content": content, "label": label,
            "session": session or "", "metrics": metrics, "raw": raw if raw is not None else content}


SQLITE_DDL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, source TEXT, host TEXT, component TEXT, level TEXT,
    content TEXT, label INTEGER, session TEXT, metrics TEXT, raw TEXT,
    template_id TEXT, template TEXT, is_new INTEGER
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS ix_events_unparsed ON events(template_id) WHERE template_id IS NULL;
CREATE TABLE IF NOT EXISTS templates (
    template_id TEXT PRIMARY KEY, source TEXT, template TEXT, tag TEXT,
    count INTEGER, first_seen TEXT, levels TEXT
);
CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, start TEXT, end TEXT,
    severity TEXT, score REAL, signals TEXT, reason TEXT, evidence TEXT
);
CREATE TABLE IF NOT EXISTS heartbeats (
    watchdog TEXT PRIMARY KEY, ts TEXT, status TEXT, events INTEGER, info TEXT
);
"""
