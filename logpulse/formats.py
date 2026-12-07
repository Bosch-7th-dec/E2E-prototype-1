"""Header formats: split a raw line into header fields + content.

Known formats use Loghub's `log_format` strings. Anything else goes through
GenericFormat, which sniffs a timestamp and a level token from the line.
"""
import re
from datetime import datetime, timezone
from functools import lru_cache

from dateutil import parser as dtparser

from .schema import norm_level

DEFAULT_YEAR = None  # None = current year, rolled back one year if the date would be in the future
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

# keyword level for formats that carry no level field
_KW_FATAL = re.compile(r"\b(fatal|panic|critical|kernel panic|segfault|bugcheck)\b", re.I)
_KW_ERROR = re.compile(r"(error|fail|denied|invalid|refused|exception|timed? ?out|unable|cannot)", re.I)
_KW_WARN = re.compile(r"\b(warn|warning|retry|retrying|deprecated)\b", re.I)


def keyword_level(text):
    if _KW_FATAL.search(text):
        return "FATAL"
    if _KW_ERROR.search(text):
        return "ERROR"
    if _KW_WARN.search(text):
        return "WARN"
    return "INFO"


def format_regex(log_format, spacey=()):
    """Loghub-style '<Field> <Field>: <Content>' -> compiled regex with named groups.

    Header fields are single tokens unless listed in `spacey`. This keeps matching linear:
    Loghub's all-lazy `.*?` backtracks catastrophically on lines that do not fit.
    """
    parts = re.split(r"(<[^<>]+>)", log_format)
    out = ""
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out += re.sub(" +", r"\\s+", part)
        else:
            name = part.strip("<>")
            if name == "Content":
                out += f"(?P<{name}>.*)"
            elif name in spacey:
                out += f"(?P<{name}>.*?)"
            else:
                out += rf"(?P<{name}>\S+?)"
    return re.compile("^" + out + "$")


@lru_cache(maxsize=200_000)
def _strptime(text, fmt):
    return datetime.strptime(text, fmt)


def resolve_year(year):
    return year or datetime.now().year


class YearTracker:
    """Year for formats that carry none (syslog, SSH, Mac, Android). One tracker per stream.

    The start year is the given year, else the current year (or last year if the first line would be in the
    future). After that the year only moves forward, when the month wraps (Dec -> Jan), so lines stay ordered.
    """

    def __init__(self, year=None):
        self.fixed, self.year, self.last_month = year, None, None

    def build(self, month, make):
        if self.year is None:
            self.year = resolve_year(self.fixed)
            if self.fixed is None and make(self.year) > datetime.now():
                self.year -= 1
        elif self.last_month is not None and self.last_month - month >= 6:
            self.year += 1
        self.last_month = month
        return make(self.year)


def _tracker(year):
    return year if isinstance(year, YearTracker) else YearTracker(year)


def _syslog_ts(month, day, time, year):
    h, m, s = time.split(":")
    mon = MONTHS.get(month[:3], 1)
    return _tracker(year).build(mon, lambda y: datetime(y, mon, int(day), int(h), int(m), int(float(s))))


_BLK = re.compile(r"blk_-?\d+")
_INSTANCE = re.compile(r"\[instance: ([0-9a-f-]{36})\]")


class LogFormat:
    """name, Loghub log_format, and a function g(groups, year) -> (ts, host, component, level, session)."""

    def __init__(self, name, log_format, extract, has_level=True, spacey=()):
        self.name = name
        self.regex = format_regex(log_format, spacey)
        self.extract = extract
        self.has_level = has_level

    def parse(self, line, year=DEFAULT_YEAR):
        """Return dict(ts, host, component, level, content, label, session) or None."""
        m = self.regex.match(line)
        if not m:
            return None
        g = m.groupdict()
        try:
            ts, host, component, level, session = self.extract(g, year)
        except (ValueError, KeyError, TypeError):
            return None
        content = g["Content"].strip()
        level = norm_level(level) if level else None
        if level is None:
            level = keyword_level(content)
        label = None
        if "Label" in g:
            label = 0 if g["Label"] == "-" else 1
        return {"ts": ts, "host": host, "component": component, "level": level,
                "content": content, "label": label, "session": session}


def _bgl(g, y):
    return (_strptime(g["Time"], "%Y-%m-%d-%H.%M.%S.%f"), g["Node"], f'{g["Type"]} {g["Component"]}',
            g["Level"], "")


def _hdfs(g, y):
    blk = _BLK.search(g["Content"])
    return (_strptime(g["Date"] + g["Time"], "%y%m%d%H%M%S"), "", g["Component"], g["Level"],
            blk.group(0) if blk else "")


def _openstack(g, y):
    inst = _INSTANCE.search(g["Content"])
    ts = _strptime(f'{g["Date"]} {g["Time"]}', "%Y-%m-%d %H:%M:%S.%f")
    return ts, g["Logrecord"].split(".log")[0], g["Component"], g["Level"], inst.group(1) if inst else ""


def _ssh(g, y):
    return _syslog_ts(g["Date"], g["Day"], g["Time"], y), g["Host"], "sshd", None, ""


def _linux(g, y):
    return _syslog_ts(g["Month"], g["Date"], g["Time"], y), g["Host"], g["Component"], None, ""


def _mac(g, y):
    return _syslog_ts(g["Month"], g["Date"], g["Time"], y), g["User"], g["Component"], None, ""


def _android(g, y):
    ts = _tracker(y).build(int(g["Date"][:2]),
                           lambda yr: _strptime(f'{yr}-{g["Date"]} {g["Time"]}', "%Y-%m-%d %H:%M:%S.%f"))
    return ts, "", g["Component"].strip(), g["Level"], ""


def _apache(g, y):
    return _strptime(g["Time"], "%a %b %d %H:%M:%S %Y"), "", "apache", g["Level"], ""


def _windows_cbs(g, y):
    return _strptime(f'{g["Date"]} {g["Time"]}', "%Y-%m-%d %H:%M:%S"), "", g["Component"], g["Level"], ""


FORMATS = {
    "BGL": LogFormat("BGL", "<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>", _bgl),
    "HDFS": LogFormat("HDFS", "<Date> <Time> <Pid> <Level> <Component>: <Content>", _hdfs),
    "OpenStack": LogFormat("OpenStack", r"<Logrecord> <Date> <Time> <Pid> <Level> <Component> \[<ADDR>\] <Content>", _openstack,
                           spacey={"ADDR"}),
    "SSH": LogFormat("SSH", r"<Date> <Day> <Time> <Host> sshd\[<Pid>\]: <Content>", _ssh, has_level=False),
    # Mac before Linux: Linux's optional [PID] also matches Mac lines
    "Mac": LogFormat("Mac", r"<Month>  <Date> <Time> <User> <Component>\[<PID>\]( \(<Address>\))?: <Content>", _mac,
                     has_level=False, spacey={"Component"}),
    "Linux": LogFormat("Linux", r"<Month> <Date> <Time> <Host> <Component>(\[<PID>\])?: <Content>", _linux,
                       has_level=False, spacey={"Component"}),
    "Android": LogFormat("Android", "<Date> <Time>  <Pid>  <Tid> <Level> <Component>: <Content>", _android,
                         spacey={"Component"}),
    "Apache": LogFormat("Apache", r"\[<Time>\] \[<Level>\] <Content>", _apache, spacey={"Time"}),
    "Windows": LogFormat("Windows", "<Date> <Time>, <Level>                  <Component>    <Content>", _windows_cbs),
}


class GenericFormat:
    """Fallback for an unknown log: find a timestamp at the start, then an optional level token."""

    name = "generic"
    has_level = True
    _TS = [
        re.compile(r"^\[?(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]?"),
        re.compile(r"^\[?(\d{4}/\d{2}/\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]?"),
        re.compile(r"^\[?(\d{2}/\d{2}/\d{4}[ T,]+\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]?"),
        re.compile(r"^\[?([A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2}(?:\.\d+)? \d{4})\]?"),
        re.compile(r"^\[?([A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2})\]?"),
        re.compile(r"^\[?(\d{10}(?:\.\d+)?)\]?(?=\s)"),
    ]
    _LEVEL = re.compile(
        r"[\[\s<|]*\b(TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|ERROR|ERR|SEVERE|CRIT(?:ICAL)?|FATAL|ALERT|EMERG|FAILURE"
        r"|Trace|Debug|Info|Warn(?:ing)?|Error|Fatal|Critical)\b[\]\s>|:]*")

    def __init__(self, ts_regex=None):
        self.ts_regex = ts_regex
        self._last_ts = None

    @classmethod
    def sniff(cls, lines):
        """Pick the timestamp regex that matches most of the sample lines."""
        best, best_hits = None, 0
        for rx in cls._TS:
            hits = sum(1 for ln in lines if rx.match(ln))
            if hits > best_hits:
                best, best_hits = rx, hits
        return cls(best if best_hits >= max(1, len(lines) // 5) else None)

    @staticmethod
    @lru_cache(maxsize=200_000)
    def _parse_ts(text):
        if re.fullmatch(r"\d{10}(?:\.\d+)?", text):
            return datetime.fromtimestamp(float(text), tz=timezone.utc).replace(tzinfo=None)
        ts = dtparser.parse(text.replace(",", "."), default=datetime(resolve_year(DEFAULT_YEAR), 1, 1))
        if ts.tzinfo is not None:
            ts = ts.astimezone(timezone.utc)
        return ts.replace(tzinfo=None)

    def parse(self, line, year=DEFAULT_YEAR):
        rest, ts = line, None
        if self.ts_regex:
            m = self.ts_regex.match(line)
            if m:
                try:
                    ts = self._parse_ts(m.group(1))
                    rest = line[m.end():]
                except (ValueError, OverflowError):
                    ts = None
        if ts is None:  # continuation line (stack trace etc.) inherits previous timestamp
            ts = self._last_ts or datetime(resolve_year(getattr(year, "fixed", year)), 1, 1)
        self._last_ts = ts
        level = None
        lm = self._LEVEL.match(rest) or self._LEVEL.search(rest[:60])
        if lm:
            level = norm_level(lm.group(1))
            rest = rest[:lm.start()] + " " + rest[lm.end():]
        content = rest.strip(" -:|\t")
        if not content:
            return None
        return {"ts": ts, "host": "", "component": "", "level": level or keyword_level(content),
                "content": content, "label": None, "session": ""}


def detect_format(sample_lines, min_share=0.8):
    """Return the known LogFormat that parses >= min_share of the sample, else a sniffed GenericFormat."""
    sample = [ln for ln in sample_lines if ln.strip()][:200]
    if not sample:
        return GenericFormat()
    for fmt in FORMATS.values():
        ok = sum(1 for ln in sample if fmt.parse(ln) is not None)
        if ok >= min_share * len(sample):
            return fmt
    return GenericFormat.sniff(sample)
