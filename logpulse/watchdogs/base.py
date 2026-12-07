"""Watchdog = a thread that polls one source every `interval` seconds and emits unified events."""
import threading
import time
import traceback


class Watchdog(threading.Thread):
    name_ = "watchdog"
    interval = 5.0

    def __init__(self, collector, interval=None):
        super().__init__(daemon=True, name=self.name_)
        self.collector = collector
        self.interval = interval or self.interval
        self.stop_event = threading.Event()
        self.last_beat = time.monotonic()
        self.emitted = 0
        self.errors = 0
        self.done = False  # finite sources (replay) set this when exhausted

    def poll(self):
        """Return a list of events. Override."""
        raise NotImplementedError

    def info(self):
        return {}

    def run(self):
        while not self.stop_event.is_set() and not self.done:
            t0 = time.monotonic()
            try:
                events = self.poll()
                if events:
                    self.collector.emit(events)
                    self.emitted += len(events)
                status = "done" if self.done else "ok"
            except Exception:  # keep the watchdog alive; the supervisor sees the error count
                self.errors += 1
                status = "error: " + traceback.format_exc(limit=1).strip().splitlines()[-1][:200]
            self.last_beat = time.monotonic()
            try:
                self.collector.heartbeat(self.name_, status, self.emitted, self.info())
            except Exception:
                pass
            self.stop_event.wait(max(0.0, self.interval - (time.monotonic() - t0)))
        self.collector.flush()

    def stop(self):
        self.stop_event.set()
