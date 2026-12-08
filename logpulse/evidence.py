"""One evidence pack per incident, shared by the Recommender, the Advisor, its citation check and the dashboard.

    inc["evidence_pack"] = [{"id": "E1", "row", "ts", "host", "role", "line"}, ...]

Roles: root / path (Correlator path), symptom (Detector reason evidence), precursor (the line behind the
Predictor's top driver), invariant (HDFS lifecycle rows). De-duplicated by row, ordered by time, capped.
`facts()` is the compact, citation-friendly description of an incident that both the template text and the
LLM prompt are built from, so the two can never disagree.
"""
import re

import pandas as pd

from .agents.correlator_agent import rack_of
from .rca import pretty  # noqa: F401  (re-exported)

ROLE_ORDER = {"root": 0, "path": 1, "precursor": 2, "invariant": 3, "symptom": 4, "alt": 5}


def _ts(events, row):
    t = events[row].get("ts")
    return pd.Timestamp(t) if t is not None else None


def build_pack(inc, events, max_lines=14):
    cand = []  # (role, row)
    causal = inc.get("causal") or {}
    for step in causal.get("path") or []:
        if step.get("row") is None:
            continue
        if not causal.get("fallback") and step["node"] == causal.get("root"):
            role = "root"
        elif step["node"] == causal.get("symptom") and causal.get("symptom") != causal.get("root"):
            role = "invariant" if inc.get("reason", {}).get("invariants") else "path"
        else:
            role = "path"
        cand.append((role, int(step["row"])))
    rca = inc.get("rca") or {}
    for n in rca.get("nodes", []):  # root-cause tree: best branch as root/path, other branches as alternatives
        if n.get("row") is not None:
            role = ("root" if "share" in n else "path") if n.get("best") else "alt"
            cand.append((role, int(n["row"])))
    for e in (inc.get("reason") or {}).get("evidence", []):
        cand.append(("symptom", int(e["row"])))
    pre = (inc.get("prediction") or {}).get("precursor_rows") or []
    cand += [("precursor", int(r)) for r in pre]
    # keep the most important role per row, then cap by role priority, then order by time
    best = {}
    for role, row in cand:
        if 0 <= row < len(events) and (row not in best or ROLE_ORDER[role] < ROLE_ORDER[best[row]]):
            best[row] = role
    rows = sorted(best, key=lambda r: (ROLE_ORDER[best[r]], r))[:max_lines]
    rows.sort(key=lambda r: (_ts(events, r) or pd.Timestamp.min, r))
    pack = []
    for k, r in enumerate(rows, 1):
        e = events[r]
        pack.append({"id": f"E{k}", "row": r, "ts": str(e.get("ts")), "host": e.get("host", ""),
                     "role": best[r], "line": e.get("raw") or e.get("content", "")})
    inc["evidence_pack"] = pack
    by_row = {p["row"]: p["id"] for p in pack}
    for n in rca.get("nodes", []):
        if n.get("row") is not None and n["row"] in by_row:
            n["evidence_id"] = by_row[n["row"]]
    return pack


class TemplateIndex:
    """Sorted (ts, row) per template id, for the few template ids we need (one pass over the events)."""

    def __init__(self, events, tids):
        import numpy as np
        want, acc = set(tids), {}
        for k, e in enumerate(events):
            t = e.get("template_id")
            if t in want:
                acc.setdefault(t, []).append((e["ts"], k))
        self.idx = {}
        for t, v in acc.items():
            v.sort()
            self.idx[t] = (np.array([pd.Timestamp(a).to_datetime64() for a, _ in v]), np.array([b for _, b in v]))

    def last_before(self, tid, at, window="15min"):
        """Row of the last line of `tid` in [at - window, at + 1 min], or None."""
        import numpy as np
        if tid not in self.idx:
            return None
        ts, rows = self.idx[tid]
        hi = np.datetime64(pd.Timestamp(at) + pd.Timedelta("1min"))
        k = np.searchsorted(ts, hi, side="right") - 1
        if k >= 0 and ts[k] >= np.datetime64(pd.Timestamp(at) - pd.Timedelta(window)):
            return int(rows[k])
        return None


def ids_for(pack, roles=None, pattern=None):
    """E ids of pack lines with one of `roles` and/or whose line matches `pattern` (regex)."""
    rx = re.compile(pattern, re.I) if isinstance(pattern, str) else pattern
    return [p["id"] for p in pack
            if (roles is None or p["role"] in roles) and (rx is None or rx.search(p["line"]))]


def hosts_and_racks(inc, pack):
    hosts = [p.get("host", "") for p in (inc.get("reason") or {}).get("patterns", [])]
    hosts += [p["host"] for p in pack]
    hosts = [h for h in dict.fromkeys(hosts) if h]
    racks = [r for r in dict.fromkeys(rack_of(h) for h in hosts) if r]
    return hosts, racks


def facts(inc, state=None):
    """Compact incident description; every field is either a value from the agents or an E id list."""
    pack = inc.get("evidence_pack") or []
    hosts, racks = hosts_and_racks(inc, pack)
    causal = inc.get("causal") or {}
    pred = inc.get("prediction") or {}
    reason = inc.get("reason") or {}
    start, end = pd.Timestamp(inc["start"]), pd.Timestamp(inc["end"])
    pats = reason.get("patterns", [])
    out = {
        "incident": inc.get("id"), "source": inc.get("source"), "severity": inc.get("severity"),
        "start": str(start), "end": str(end), "duration_min": round((end - start).total_seconds() / 60, 1),
        "signals": inc.get("signals", []), "hosts": hosts[:6], "racks": racks[:6],
        "symptom": pretty(pats[0]["template"])[:120] if pats else pretty(reason.get("text", ""))[:120],
        "symptom_evidence": ids_for(pack, roles={"symptom"})[:3],
        "detector_reason": pretty(reason.get("text", ""))[:300],
        "root_cause": None if causal.get("fallback") else pretty(causal.get("root_label")),
        "root_tag": causal.get("root_tag"),
        "cause_path": [pretty(s["label"])[:80] for s in causal.get("path", [])],
        "cause_confidence": ("none (detector reason only)" if causal.get("fallback") or not causal
                             else "hypothesis" if causal.get("text", "").startswith("hypothesis") else "likely"),
        "cause_evidence": ids_for(pack, roles={"root", "path", "invariant"}),
        "cause_share": causal.get("root_share"),
        "alternative_causes": [{"cause": n["label"][:80], "share": n["share"],
                                "evidence": [n["evidence_id"]] if n.get("evidence_id") else []}
                               for n in (inc.get("rca") or {}).get("nodes", []) if "share" in n and not n.get("best")],
        "predicted_ahead": bool(pred.get("warned")),
        "lead_min": pred.get("lead_min") if pred.get("warned") else 0.0,
        "warning_prob": pred.get("prob"),
        "prediction_drivers": pred.get("drivers", []),
        "precursor_evidence": ids_for(pack, roles={"precursor"}),
    }
    if state and state.get("risk"):
        r = state["risk"]
        out["risk_now"] = {"level": r.get("level"), "prob": r.get("prob"), "eta_min": r.get("eta_min"),
                           "horizon_min": r.get("horizon_min")}
    return out
