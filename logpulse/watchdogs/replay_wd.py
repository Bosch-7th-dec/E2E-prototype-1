"""Replay watchdog: stream any given log file/archive into the pipeline as if it were live.

Timestamps stay as in the file, so detection results do not depend on replay speed.
speed = 60 -> one hour of log per minute; speed = 0 -> as fast as possible.
"""
import time

from ..loaders import iter_events
from .base import Watchdog


class ReplayWatchdog(Watchdog):
    name_ = "replay"
    interval = 0.5

    def __init__(self, collector, path, fmt="auto", speed=60.0, max_lines=None, source=None, year=None,
                 batch_max=5000):
        super().__init__(collector)
        self.name_ = f"replay:{source or path.replace(chr(92), '/').split('/')[-1]}"
        self.path, self.speed, self.batch_max = path, speed, batch_max
        self.stats = {}
        self._it = iter_events(path, fmt, source, max_lines, year, stats=self.stats)
        self._pending = None
        self._log_t0 = None    # first log timestamp
        self._wall_t0 = None   # wall clock when replay started

    def poll(self):
        now = time.monotonic()
        out = []
        while len(out) < self.batch_max:
            e = self._pending or next(self._it, None)
            self._pending = None
            if e is None:
                self.done = True
                break
            if self._log_t0 is None:
                self._log_t0, self._wall_t0 = e["ts"], now
            if self.speed > 0:
                due = self._wall_t0 + (e["ts"] - self._log_t0).total_seconds() / self.speed
                if due > now:
                    self._pending = e
                    break
            out.append(e)
        return out

    def info(self):
        return {"path": self.path, "format": self.stats.get("format"), "speed": self.speed}
