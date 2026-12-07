"""Read any log file or archive (plain, .gz, .zip, .tar.gz) as unified events.

Large archives are streamed, never extracted to disk.
"""
import csv
import gzip
import io
import itertools
import os
import tarfile
import zipfile

from .formats import FORMATS, DEFAULT_YEAR, YearTracker, detect_format
from .schema import make_event


def _is_log_member(name):
    base = os.path.basename(name).lower()
    return base.endswith((".log", ".txt")) and "readme" not in base and "label" not in base


def open_lines(path, members=None):
    """Yield text lines (no newline) from a file or archive. `members` filters archive entries by name."""
    def decode(stream):
        for raw in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
            yield raw.rstrip("\r\n").lstrip("﻿")

    low = path.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if _is_log_member(n) and (not members or os.path.basename(n) in members)]
            for n in sorted(names):
                with zf.open(n) as f:
                    yield from decode(f)
    elif low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path, "r:*") as tf:
            for m in tf:
                if m.isfile() and _is_log_member(m.name) and (not members or os.path.basename(m.name) in members):
                    yield from decode(tf.extractfile(m))
    elif low.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            yield from decode(f)
    else:
        with open(path, "rb") as f:
            yield from decode(f)


def read_member(path, name):
    """Return the text of one small member (e.g. a label file) from an archive, or None."""
    low = path.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for n in zf.namelist():
                if n.endswith(name):
                    return zf.read(n).decode("utf-8", "replace")
    elif low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path, "r:*") as tf:
            for m in tf:
                if m.name.endswith(name):
                    return tf.extractfile(m).read().decode("utf-8", "replace")
    return None


def session_labels(path, fmt_name):
    """Session-level labels shipped with a dataset: {session_id: 0/1}."""
    if fmt_name == "HDFS":
        text = read_member(path, "anomaly_label.csv")
        if text:
            rows = csv.reader(io.StringIO(text))
            next(rows, None)
            return {r[0]: int(r[1] == "Anomaly") for r in rows if len(r) == 2}
    if fmt_name == "OpenStack":
        text = read_member(path, "anomaly_labels.txt")
        if text:
            return {ln.strip(): 1 for ln in text.splitlines() if len(ln.strip()) == 36}
    return {}


def iter_events(path, fmt="auto", source=None, max_lines=None, year=DEFAULT_YEAR, members=None, stats=None):
    """Yield unified events. fmt = a FORMATS key, 'generic', or 'auto' (sniff the first 200 lines)."""
    lines = open_lines(path, members)
    if fmt == "auto":
        head = list(itertools.islice(lines, 200))
        parser = detect_format(head)
        lines = itertools.chain(head, lines)
    elif fmt == "generic":
        head = list(itertools.islice(lines, 200))
        from .formats import GenericFormat
        parser = GenericFormat.sniff(head)
        lines = itertools.chain(head, lines)
    else:
        parser = FORMATS[fmt]
    source = source or (parser.name if parser.name != "generic" else os.path.basename(path).split(".")[0])
    if stats is not None:
        stats["format"] = parser.name
    sess_labels = session_labels(path, parser.name)
    bad = 0
    year = YearTracker(year)  # one per stream: keeps yearless timestamps (syslog, SSH, Mac) in order
    for n, line in enumerate(lines):
        if max_lines and n >= max_lines:
            break
        if not line.strip():
            continue
        rec = parser.parse(line, year)
        if rec is None:
            bad += 1
            continue
        label = rec["label"]
        if label is None and sess_labels:
            label = sess_labels.get(rec["session"], 0) if rec["session"] else 0
        yield make_event(rec["ts"], source, rec["content"], rec["host"], rec["component"], rec["level"],
                         label, rec["session"], raw=line)
    if stats is not None:
        stats["unparsed_lines"] = bad
