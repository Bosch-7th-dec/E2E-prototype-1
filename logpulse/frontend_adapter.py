"""Run the Parser + Detector agents on an uploaded .log and shape the result for the Longpulse_frontend dashboard."""
import io
import json
import os
import shutil
import tempfile

import pandas as pd

from .run_pipeline import run


MAX_LINES = 1_000_000  # uploads beyond this are analyzed on their first MAX_LINES lines


def analyze_log_bytes(data: bytes, filename: str, window: str = "1min", max_windows: int = 300,
                      max_lines: int = MAX_LINES):
    return analyze_log_stream(io.BytesIO(data), filename, window, max_windows, max_lines)


def analyze_log_stream(stream, filename: str, window: str = "1min", max_windows: int = 300,
                       max_lines: int = MAX_LINES):
    """Copy the upload to disk in chunks (never whole in RAM), then run the agents on up to max_lines lines."""
    suffix = os.path.splitext(filename)[1] or ".log"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + suffix)
        with open(path, "wb") as f:
            shutil.copyfileobj(stream, f, 8 << 20)
        state = run(path, fmt="auto", max_lines=max_lines, window=window, verbose=False,
                    state_dir=os.path.join(tmp, "state"))
    out = to_frontend(state, filename, window, max_windows)
    out["truncated"] = bool(max_lines) and out["totalLines"] >= max_lines
    return out


def _iso(t):
    return t.isoformat() if hasattr(t, "isoformat") else str(t)


def card_out(c):
    return {"cardId": c["card_id"], "playbookId": c["playbook_id"], "kind": c["kind"], "title": c["title"],
            "problem": c["problem"], "confidence": c.get("confidence"), "matchedOn": c.get("matched_on"),
            "rpn": c.get("rpn"), "s": c.get("s"), "o": c.get("o"), "d": c.get("d"),
            "steps": [{"text": st["text"], "tier": st["tier"], "needsApproval": st["needs_approval"]} for st in c["steps"]],
            "benefit": c["benefit"], "risk": c["risk"], "reversibility": c["reversibility"],
            "saferAlternative": c["safer_alternative"], "verify": c["verify"], "evidence": c.get("evidence", []),
            "escalate": c.get("escalate"), "actBy": c.get("act_by"), "leadMin": c.get("lead_min")}


def rca_out(rca):
    if not rca:
        return None
    nodes = [{"id": n["id"], "label": n["label"], "kind": n["kind"], "tag": n.get("tag"), "level": n.get("level"),
              "host": n.get("host", ""), "at": n.get("at"), "line": n.get("line"), "evidenceId": n.get("evidence_id"),
              "depth": n["depth"], "parent": n.get("parent"), "best": bool(n.get("best")), "share": n.get("share"),
              "card": ({"playbookId": n["card"]["playbook_id"], "title": n["card"]["title"],
                        "cardId": n["card"].get("card_id"), "firstStep": n["card"].get("first_step"),
                        "confidence": n["card"].get("confidence")} if n.get("card") else None),
              "col": n.get("col", 0), "lane": n.get("lane", 0)} for n in rca.get("nodes", [])]
    edges = [{"src": e["src"], "dst": e["dst"], "lagS": e.get("lag_s"), "gapS": e.get("gap_s"), "lift": e.get("lift"),
              "support": e.get("support"), "label": e.get("label"), "prior": e.get("prior"), "best": e.get("best")}
             for e in rca.get("edges", [])]
    return {"nodes": nodes, "edges": edges, "roots": rca.get("roots", []), "cols": rca.get("cols", 1),
            "lanes": rca.get("lanes", 1), "fallback": rca.get("fallback", False), "note": rca.get("note", "")}


def agent_fields(inc):
    """Correlator / Predictor / Recommender / Advisor output for one incident (all optional for the UI)."""
    pred = inc.get("prediction") or {}
    adv = inc.get("advice")
    return {
        "id": inc.get("id"),
        "rpn": inc.get("rpn"),
        "rca": rca_out(inc.get("rca")),
        "evidencePack": [{"id": p["id"], "ts": p["ts"], "host": p["host"], "role": p["role"], "line": p["line"]}
                         for p in inc.get("evidence_pack", [])],
        "actions": [card_out(c) for c in inc.get("actions", [])[:3]],
        "prediction": {"warned": bool(pred.get("warned")), "leadMin": pred.get("lead_min"), "prob": pred.get("prob"),
                       "firstWarningAt": pred.get("first_warning_at"), "drivers": pred.get("drivers", []),
                       "note": pred.get("note")} if pred else None,
        "advice": ({k: adv.get(k) for k in ("headline", "what_happened", "why", "what_next", "recommended",
                                            "confidence", "source", "model", "why_template")} if adv else None),
    }


def risk_out(r):
    if not r:
        return None
    return {"level": r.get("level"), "prob": r.get("prob"), "etaMin": r.get("eta_min"), "horizonMin": r.get("horizon_min"),
            "at": r.get("at"), "drivers": r.get("drivers", []), "path": r.get("path", []), "kind": r.get("kind"),
            "warnings": r.get("warnings"), "windows": r.get("windows")}


def to_frontend(state, filename, window, max_windows=300):
    w, cat, incidents = state["windows"], state["templates"], state["incidents"]
    windows = []
    if len(w):
        w = w.sort_values("start").reset_index(drop=True)
        top = float(w["rank_score"].max()) or 1.0
        spans = [(pd.Timestamp(i["start"]), pd.Timestamp(i["end"]), i) for i in incidents]
        w["flag"] = w["alert"].astype(bool) if "alert" in w else w["n_signals"] > 0
        if len(w) > max_windows:  # keep every flagged window, thin the rest for the chart
            keep = w["flag"]
            step = max(1, int((~keep).sum() / max_windows))
            w = w[keep | (w.index % step == 0)].reset_index(drop=True)
        for i, r in w.iterrows():
            sigs = [s for s, c in (("trend", "trend_flag"), ("model", "model_flag"), ("rare_pattern", "rare_flag"),
                                   ("invariant", "inv_flag"), ("iforest", "if_flag"), ("new_pattern", "new_flag")) if c in r and bool(r[c])]
            t = pd.Timestamp(r["start"])
            inc = next((i for a, b, i in spans if a <= t <= b), None) if r["flag"] else None
            windows.append({
                "windowId": pd.Timestamp(r["start"]).strftime("%m-%d %H:%M"),
                "sequenceIndex": int(i),
                "anomalyScore": round(float(r["rank_score"]) / top, 3),
                "forestRank": round(float(r.get("if_score", 0) or 0), 3),
                "spikeRank": round(float(r.get("trend_z", 0) or 0), 2),
                "flagged": bool(r["flag"]),
                "category": str(r["severity"]) if r["flag"] else "NORMAL",
                "evidence": (inc["reason"]["text"] if inc and inc.get("reason") else ", ".join(sigs) or "-"),
            })
    flagged = [x for x in windows if x["flagged"]]
    threshold = round(min(x["anomalyScore"] for x in flagged), 3) if flagged else 1.0

    templates = sorted(cat.values(), key=lambda c: -c["count"])
    total = sum(c["count"] for c in templates) or 1
    event_dist = [{"name": f'{c["template_id"]}: {c["template"][:60]}', "count": int(c["count"]),
                   "percentage": round(100 * c["count"] / total, 1)} for c in templates[:10]]

    inc_out = []
    rank = {iid: k for k, iid in enumerate(state.get("incident_ranking") or [])}
    ordered = sorted(incidents, key=lambda i: (rank.get(i.get("id"), len(rank)), str(i["start"])))
    for inc in ordered[:50]:
        reason = inc.get("reason") or {}
        inc_out.append({**agent_fields(inc),
                        "start": _iso(inc["start"]), "end": _iso(inc["end"]), "windows": int(inc["windows"]),
                        "peakScore": round(float(inc["peak_score"]), 3), "signals": inc["signals"],
                        "severity": inc["severity"], "firstSignal": (lambda f: (f.get("signal") or next(iter(f.values()), None)) if isinstance(f, dict) else f)(inc.get("first_signal")),
                        "reason": reason.get("text", ""),
                        "evidence": [e["line"] for e in reason.get("evidence", [])][:5]})

    return json.loads(json.dumps({
        "fileName": filename,
        "format": state.get("format"),
        "timing": state.get("timing"),
        "totalLines": len(state["events"]),
        "distinctTemplates": len(cat),
        "eventDistribution": event_dist,
        "incidents": inc_out,
        "risk": risk_out(state.get("risk")),
        "preventiveActions": [card_out(c) for c in state.get("preventive_actions", [])],
        "actionSummary": [{"playbookId": a["playbook_id"], "title": a.get("title"), "incidents": a["incidents"],
                           "racks": a["racks"], "maxRpn": a["max_rpn"]} for a in state.get("action_summary", [])][:8],
        "anomalySummary": {
            "connected": True,
            "algorithm": f"LogPulse agents: Drain3 parser + rare-pattern / invariant detector, Isolation Forest + error-trend corroboration ({window} windows)",
            "threshold": threshold,
            "flaggedWindows": len(flagged),
            "latestAnomalyScore": max((x["anomalyScore"] for x in flagged), default=None),
            "windows": windows,
            "emptyStateReason": "" if windows else f'No time windows could be built from "{filename}" (no timestamps found?).',
        },
    }, default=str))
