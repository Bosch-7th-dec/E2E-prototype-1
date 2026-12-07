"""Windows Event Log watchdog (System + Application) via pywin32. No admin rights needed for these channels."""
import re
from datetime import timezone

from ..schema import make_event
from .base import Watchdog

# Event IDs that mean a hard failure regardless of the reported type
FATAL_IDS = {("Microsoft-Windows-Kernel-Power", 41), ("BugCheck", 1001), ("Microsoft-Windows-WHEA-Logger", 18),
             ("Microsoft-Windows-WHEA-Logger", 1), ("EventLog", 6008)}
_TYPE_LEVEL = {1: "ERROR", 2: "WARN", 4: "INFO", 8: "INFO", 16: "WARN"}
_WS = re.compile(r"\s+")


def to_utc(local_naive):
    return local_naive.replace(tzinfo=None).astimezone(timezone.utc).replace(tzinfo=None)


class EventLogWatchdog(Watchdog):
    name_ = "eventlog"
    interval = 10.0

    def __init__(self, collector, channels=("System", "Application"), backfill=500, interval=None):
        super().__init__(collector, interval)
        import win32evtlog  # noqa: F401  (fail early if pywin32 is missing)
        self.channels = channels
        self.last = {}          # channel -> last record number emitted
        self.backfill = backfill  # on first poll, also emit up to this many past records (baseline for training)

    def _read_new(self, channel):
        import win32evtlog
        import win32evtlogutil
        h = win32evtlog.OpenEventLog(None, channel)
        try:
            flags = win32evtlog.EVENTLOG_BACKWARDS_READ | win32evtlog.EVENTLOG_SEQUENTIAL_READ
            out, last, first_run = [], self.last.get(channel), channel not in self.last
            newest = None
            while True:
                batch = win32evtlog.ReadEventLog(h, flags, 0)
                if not batch:
                    break
                stop = False
                for ev in batch:
                    newest = ev.RecordNumber if newest is None else newest
                    if (last is not None and ev.RecordNumber <= last) or (first_run and len(out) >= self.backfill):
                        stop = True
                        break
                    out.append(self._event(ev, channel, win32evtlogutil))
                if stop:
                    break
            if newest is not None:
                self.last[channel] = max(newest, last or 0)
            return out[::-1]  # oldest first
        finally:
            win32evtlog.CloseEventLog(h)

    @staticmethod
    def _event(ev, channel, util):
        provider, eid = ev.SourceName, ev.EventID & 0xFFFF
        try:
            msg = util.SafeFormatMessage(ev, channel) or ""
        except Exception:
            msg = ""
        if not msg.strip():
            msg = " ".join(str(s) for s in (ev.StringInserts or []))
        msg = _WS.sub(" ", msg).strip()[:600] or "(no message)"
        level = "FATAL" if (provider, eid) in FATAL_IDS else _TYPE_LEVEL.get(ev.EventType, "INFO")
        return make_event(to_utc(ev.TimeGenerated), "eventlog", msg, host=ev.ComputerName,
                          component=f"{channel}/{provider}/{eid}", level=level,
                          raw=f"{channel} {provider} {eid} {level}: {msg}")

    def poll(self):
        out = []
        for ch in self.channels:
            out.extend(self._read_new(ch))
        return out

    def info(self):
        return {"last_record": self.last}
