"""Supervisor: starts the watchdogs, restarts any that die or stop beating, and logs its own overhead.

    python -m logpulse.watchdogs.supervisor --replay Dataset/SSH.tar.gz --speed 600 --detect --duration 120
    python -m logpulse.watchdogs.supervisor --no-replay --detect        # live laptop only
"""
import argparse
import threading
import time

import psutil

from ..collector import Collector, DEFAULT_DB
from .eventlog_wd import EventLogWatchdog
from .replay_wd import ReplayWatchdog
from .usage_wd import UsageWatchdog


class Supervisor:
    def __init__(self, collector, factories, stale_factor=4.0):
        self.collector = collector
        self.factories = factories  # name -> callable() -> Watchdog
        self.dogs = {}
        self.restarts = {n: 0 for n in factories}
        self.stale_factor = stale_factor
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)

    def start(self):
        for name, make in self.factories.items():
            self.dogs[name] = make()
            self.dogs[name].start()

    def check(self):
        now = time.monotonic()
        for name, dog in list(self.dogs.items()):
            if dog.done:
                continue
            stale = now - dog.last_beat > self.stale_factor * dog.interval + 5
            if not dog.is_alive() or stale:
                dog.stop()
                self.restarts[name] += 1
                self.dogs[name] = self.factories[name]()
                self.dogs[name].start()
        cpu = self.proc.cpu_percent(None) / psutil.cpu_count()
        rss = self.proc.memory_info().rss / 2**20
        info = {"cpu_pct": round(cpu, 2), "rss_mb": round(rss, 1), "restarts": self.restarts,
                "watchdogs": {n: {"alive": d.is_alive(), "done": d.done, "emitted": d.emitted, "errors": d.errors}
                              for n, d in self.dogs.items()}}
        self.collector.heartbeat("supervisor", "ok", self.collector.total, info)
        return info

    def stop(self):
        for dog in self.dogs.values():
            dog.stop()
        for dog in self.dogs.values():
            dog.join(timeout=5)
        self.collector.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--replay", action="append", default=[], help="log file/archive to stream (repeatable)")
    ap.add_argument("--replay-format", default="auto")
    ap.add_argument("--speed", type=float, default=60.0, help="replay speed factor (0 = max)")
    ap.add_argument("--max-lines", type=int)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--no-eventlog", action="store_true")
    ap.add_argument("--no-usage", action="store_true")
    ap.add_argument("--detect", action="store_true", help="run Parser + Detector live on the collected events")
    ap.add_argument("--window", default="1min", help="detector window for live data")
    ap.add_argument("--duration", type=float, help="stop after N seconds")
    a = ap.parse_args()

    if a.detect:  # import pandas/sklearn/drain3 before watchdog threads start competing for the GIL
        from ..live import LiveRunner
    col = Collector(a.db)
    factories = {}
    if not a.no_eventlog:
        factories["eventlog"] = lambda: EventLogWatchdog(col)
    if not a.no_usage:
        factories["usage"] = lambda: UsageWatchdog(col)
    if not a.no_replay:
        for path in a.replay:
            factories[f"replay:{path}"] = (lambda p=path: ReplayWatchdog(col, p, a.replay_format, a.speed, a.max_lines))
    sup = Supervisor(col, factories)
    sup.start()
    stop = threading.Event()
    live = None
    if a.detect:
        live = LiveRunner(a.db, window=a.window)
        threading.Thread(target=live.loop, kwargs={"every": 10.0, "stop_event": stop}, daemon=True).start()
    t0 = time.monotonic()
    print(f"LogPulse supervisor: {list(factories)} -> {a.db}  (Ctrl+C to stop)")
    try:
        while a.duration is None or time.monotonic() - t0 < a.duration:
            time.sleep(5)
            info = sup.check()
            dogs = "  ".join(f"{n.split(':')[0]}={d['emitted']}{'(done)' if d['done'] else ''}"
                             for n, d in info["watchdogs"].items())
            print(f"[{time.monotonic() - t0:5.0f}s] events={col.total}  {dogs}  overhead cpu={info['cpu_pct']}% "
                  f"rss={info['rss_mb']}MB restarts={sum(info['restarts'].values())}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        sup.stop()
        if live:
            live.ingest()
            for inc in live.detect():
                print(f"[{inc['severity']}] {inc['source']} {inc['start']} :: {inc['reason']['text'][:200]}")


if __name__ == "__main__":
    main()
