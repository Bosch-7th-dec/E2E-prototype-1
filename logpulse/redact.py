"""Redact log text before it reaches an LLM; restore it in the text shown locally.

Replaced with stable placeholders (same value -> same placeholder within one Redactor):
IPs (port kept), emails, MAC addresses, user names in home/user paths and key=value pairs, long secrets/hashes.
Kept: rack / node / block ids (equipment and data ids, needed for the explanation), short hex registers.
"""
import re

PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("MAC", re.compile(r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b", re.I)),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),  # the port stays: not sensitive, and useful
    ("SECRET", re.compile(r"\b[0-9a-f]{32,}\b", re.I)),
]
USER_RX = [
    re.compile(r"(?<=/home/)[^/\s]+"), re.compile(r"(?<=/user/)[^/\s]+"), re.compile(r"(?<=/Users/)[^/\s]+"),
    re.compile(r"(?<=[A-Za-z]:\\Users\\)[^\\\s]+"),
    re.compile(r"(?<=\buser=)[^\s,;]+", re.I), re.compile(r"(?<=\buid=)[^\s,;]+", re.I),
    re.compile(r"(?<=\bfor user )[^\s,;]+", re.I), re.compile(r"(?<=\binvalid user )[^\s,;]+", re.I),
]


class Redactor:
    def __init__(self):
        self.fwd, self.back, self.n = {}, {}, {}

    def _ph(self, kind, value):
        if value not in self.fwd:
            self.n[kind] = self.n.get(kind, 0) + 1
            ph = f"<{kind}{self.n[kind]}>"
            self.fwd[value], self.back[ph] = ph, value
        return self.fwd[value]

    def redact(self, text):
        if not text:
            return text
        for kind, rx in PATTERNS:
            text = rx.sub(lambda m: self._ph(kind, m.group(0)), text)
        for rx in USER_RX:
            text = rx.sub(lambda m: self._ph("USER", m.group(0)), text)
        return text

    def restore(self, text):
        if not text or not self.back:
            return text
        return re.sub(r"<(?:EMAIL|MAC|IP|SECRET|USER)\d+>", lambda m: self.back.get(m.group(0), m.group(0)), text)
