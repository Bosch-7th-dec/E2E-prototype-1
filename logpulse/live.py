"""Live loop: pull new events from SQLite -> Parser agent -> Detector agent on a rolling buffer -> anomalies table."""
import json
import sqlite3
import time
from datetime import datetime

from .agents.detector_agent import DetectorAgent
from .agents.parser_agent import ParserAgent

COLS = "id, ts, source, host, component, level, content, label, session, metrics, raw"


def _row_to_event(r):
    return {"id": r[0], "ts": datetime.fromisoformat(r[1]), "source": r[2], "host": r[3] or "",
            "component": r[4] or "", "level": r[5] or "INFO", "content": r[6] or "", "label": r[7],
            "session": r[8] or "", "metrics": json.loads(r[9]) if r[9] else None, "raw": r[10] or r[6] or ""}


class LiveRunner:
    def __init__(self, db_path, window="1min", buffer_hours=6.0, min_windows=15, state_dir="state"):
        self.db_path = db_path
        self.parser = ParserAgent(state_dir=state_dir)
        self.detector = DetectorAgent(window=window, merge_gap=2)
        self.buffer, self.last_id = [], 0
        self.buffer_hours, self.min_windows = buffer_hours, min_windows
        self.reported = set()  # (source, incident start) already written

    def connect(self):
        return sqlite3.connect(self.db_path, timeout=30)

    def ingest(self, limit=50_000):
        """Parse events that arrived since the last call; write template ids back to SQLite."""
        with self.connect() as con:
            rows = con.execute(f"SELECT {COLS} FROM events WHERE id > ? ORDER BY id LIMIT ?",
                               (self.last_id, limit)).fetchall()
        if not rows:
            return 0
        events = [_row_to_event(r) for r in rows]
        for e in events:
            self.parser.parse_event(e)
        self.last_id = rows[-1][0]
        cat = self.parser.finalize_catalogue()
        with self.connect() as con:
            con.executemany("UPDATE events SET template_id=?, template=?, is_new=? WHERE id=?",
                            [(e["template_id"], cat[e["template_id"]]["template"], int(e["is_new"]), e["id"])
                             for e in events])
            con.executemany("INSERT OR REPLACE INTO templates VALUES (?,?,?,?,?,?,?)",
                            [(c["template_id"], c["source"], c["template"], c["tag"], c["count"],
                              str(c["first_seen"]), json.dumps(dict(c["levels"]))) for c in cat.values()])
        self.buffer.extend(events)
        newest = max(e["ts"] for e in self.buffer)
        cutoff = newest.timestamp() - self.buffer_hours * 3600
        self.buffer = [e for e in self.buffer if e["ts"].timestamp() >= cutoff]
        return len(events)

    def detect(self):
        """Run the Detector per source on the buffer; return incidents not reported before."""
        new = []
        by_source = {}
        for e in self.buffer:
            by_source.setdefault(e["source"], []).append(e)
        for source, events in by_source.items():
            n_windows = len({e["ts"].replace(second=0, microsecond=0) for e in events})
            if n_windows < self.min_windows:
                continue
            state = self.detector.run({"events": events, "templates": self.parser.catalogue})
            for inc in state["incidents"]:
                key = (source, str(inc["start"]))
                if key not in self.reported:
                    self.reported.add(key)
                    new.append(inc)
        if new:
            with self.connect() as con:
                con.executemany(
                    "INSERT INTO anomalies (source, start, end, severity, score, signals, reason, evidence)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    [(i["source"], str(i["start"]), str(i["end"]), i["severity"], i["peak_score"],
                      ",".join(i["signals"]), i["reason"]["text"],
                      json.dumps([e["line"] for e in i["reason"]["evidence"]])) for i in new])
        return new

    def loop(self, every=10.0, stop_event=None, on_incident=print):
        while stop_event is None or not stop_event.is_set():
            self.ingest()
            for inc in self.detect():
                on_incident(f"[{inc['severity']}] {inc['source']} {inc['start']} :: {inc['reason']['text'][:200]}")
            if stop_event is not None:
                stop_event.wait(every)
            else:
                time.sleep(every)
