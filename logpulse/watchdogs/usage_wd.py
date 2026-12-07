"""Usage watchdog: CPU, memory, disk and network every 2 s with psutil, plus the top-5 processes.

Each sample becomes one event. The content is a short state sentence ("cpu high, memory normal ...")
so the Parser agent turns resource states into patterns like any other log; raw numbers go in `metrics`.
"""
import platform
import shutil
import socket
import time

import psutil

from ..collector import utcnow
from ..schema import make_event
from .base import Watchdog


def _band(value, warn, high):
    return "high" if value >= high else "elevated" if value >= warn else "normal"


class UsageWatchdog(Watchdog):
    name_ = "usage"
    interval = 2.0

    def __init__(self, collector, interval=None, top_n=5, cpu=(75, 90), mem=(80, 92), disk_free_gb=5.0,
                 top_every=5):
        super().__init__(collector, interval)
        self.top_every, self._n, self._top_cache = top_every, 0, []  # per-process scan is the costly part
        self.top_n, self.cpu_t, self.mem_t, self.disk_free_gb = top_n, cpu, mem, disk_free_gb
        self.host = socket.gethostname()
        self._last_io = (time.monotonic(), psutil.disk_io_counters(), psutil.net_io_counters())
        psutil.cpu_percent(None)
        for p in psutil.process_iter():
            try:
                p.cpu_percent(None)  # prime per-process counters
            except psutil.Error:
                pass
        self.sys_drive = "C:\\" if platform.system() == "Windows" else "/"

    def _top(self):
        procs = []
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                if p.info["name"] in ("System Idle Process", "Idle"):
                    continue
                procs.append((p.cpu_percent(None) / psutil.cpu_count(), p.info["name"] or "?",
                              (p.info["memory_info"].rss if p.info["memory_info"] else 0) / 2**20))
            except psutil.Error:
                continue
        return sorted(procs, reverse=True)[: self.top_n]

    def poll(self):
        now = time.monotonic()
        cpu = psutil.cpu_percent(None)
        vm = psutil.virtual_memory()
        du = shutil.disk_usage(self.sys_drive)  # psutil 5.9 disk_usage breaks on Python 3.13
        t0, d0, n0 = self._last_io
        d1, n1 = psutil.disk_io_counters(), psutil.net_io_counters()
        dt = max(now - t0, 1e-6)
        self._last_io = (now, d1, n1)
        disk_mb_s = ((d1.read_bytes + d1.write_bytes) - (d0.read_bytes + d0.write_bytes)) / dt / 2**20
        net_mb_s = ((n1.bytes_sent + n1.bytes_recv) - (n0.bytes_sent + n0.bytes_recv)) / dt / 2**20
        if self._n % self.top_every == 0:
            self._top_cache = self._top()
        self._n += 1
        top = self._top_cache
        free_gb = du.free / 2**30
        cpu_b, mem_b = _band(cpu, *self.cpu_t), _band(vm.percent, *self.mem_t)
        disk_b = "low" if free_gb < self.disk_free_gb else "ok"
        level = "WARN" if "high" in (cpu_b, mem_b) or disk_b == "low" else "INFO"
        lead = top[0][1] if top else "?"
        content = f"usage cpu {cpu_b} memory {mem_b} disk space {disk_b} top process {lead}"
        metrics = {"cpu": cpu, "mem": vm.percent, "disk_free_gb": round(free_gb, 2),
                   "disk_mb_s": round(disk_mb_s, 2), "net_mb_s": round(net_mb_s, 3),
                   "top": [{"name": n, "cpu": round(c, 1), "rss_mb": round(r)} for c, n, r in top]}
        return [make_event(utcnow(), "usage", content, host=self.host, component="psutil", level=level,
                           metrics=metrics, raw=f"{content} | cpu={cpu:.0f}% mem={vm.percent:.0f}% "
                                                f"free={free_gb:.1f}GB")]
