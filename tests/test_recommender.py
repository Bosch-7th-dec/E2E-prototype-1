"""Recommender: playbook matching, fallbacks, RPN, escalation and playbook validation."""
import json
from collections import Counter
from datetime import datetime, timedelta

import pytest

from logpulse.agents.recommender_agent import PLAYBOOK, RecommenderAgent, load_playbook

T0 = datetime(2005, 6, 1)


def ev(k, text, host="R03-M0-N1-C:J02-U11", level="FATAL", minutes=0):
    t = T0 + timedelta(minutes=minutes, seconds=k)
    return {"ts": t, "source": "BGL", "host": host, "level": level, "content": text, "raw": f"- {t} {host} {level} {text}",
            "template_id": f"BGL:{k}", "label": None, "session": ""}


def incident(root_label, root_row, sym_row, minutes=0, severity="HIGH", warned=False, source="BGL", tag="app"):
    t = T0 + timedelta(minutes=minutes)
    return {"source": source, "start": t, "end": t + timedelta(minutes=1), "severity": severity, "peak_score": 1.0,
            "signals": ["rare_pattern"],
            "reason": {"patterns": [{"template_id": "BGL:x", "template": "symptom text", "tag": tag,
                                     "host": "R03-M0-N1-C:J02-U11"}],
                       "text": "symptom", "evidence": [{"row": sym_row, "line": ""}]},
            "causal": {"root": "BGL:r", "root_label": root_label, "root_tag": tag, "symptom": "BGL:x",
                       "fallback": root_label is None, "text": "likely root cause: ...",
                       "path": [{"node": "BGL:r", "label": root_label or "", "tag": tag, "kind": "template",
                                 "at": str(t), "row": root_row, "line": ""}]},
            "prediction": {"warned": warned, "lead_min": 12.0 if warned else 0.0,
                           "first_warning_at": str(t - timedelta(minutes=12))}}


def run(incidents, events):
    return RecommenderAgent().run({"events": events, "templates": {}, "incidents": incidents, "risk": {"level": "LOW"}})


def test_root_cause_picks_specific_card_with_evidence():
    events = [ev(0, "data read plb error"), ev(1, "d-cache search parity error")]
    st = run([incident("data <*> plb <*>", 0, 1)], events)
    c = st["incidents"][0]["actions"][0]
    assert c["playbook_id"] == "bgl_plb_bus" and c["confidence"] == "specific"
    assert c["evidence"] and all(e.startswith("E") for e in c["evidence"])
    assert "R03-M0-N1-C:J02-U11" in c["steps"][0]["text"]  # placeholders filled


def test_unknown_falls_back_to_generic():
    events = [ev(0, "something odd happened"), ev(1, "another odd line")]
    st = run([incident(None, 0, 1, tag="app")], events)
    c = st["incidents"][0]["actions"][0]
    assert c["playbook_id"] == "gen_app" and c["confidence"] == "generic"


def test_hdfs_write_pipeline():
    events = [ev(0, "writeBlock blk_1 received exception java.io.IOException: Could not read from stream", level="INFO")]
    for e in events:
        e["source"] = "HDFS"
    inc = incident("writeBlock <BLK> received exception java.io.IOException: Could not read from stream", 0, 0,
                   source="HDFS")
    st = run([inc], events)
    assert st["incidents"][0]["actions"][0]["playbook_id"] == "hdfs_write_pipeline"


def test_rpn_lower_detection_score_when_predicted():
    events = [ev(0, "data read plb error"), ev(1, "x")]
    a = run([incident("data <*> plb <*>", 0, 1, warned=False)], events)["incidents"][0]["rpn"]
    b = run([incident("data <*> plb <*>", 0, 1, warned=True)], events)["incidents"][0]["rpn"]
    assert b["d"] < a["d"] and b["rpn"] < a["rpn"]


def test_repeat_offender_escalates_to_L2_first():
    events = [ev(k, "data read plb error", minutes=60 * k) for k in range(3)]
    incs = [incident("data <*> plb <*>", k, k, minutes=60 * k) for k in range(3)]
    st = run(incs, events)
    last = max(st["incidents"], key=lambda i: i["start"])
    c = last["actions"][0]
    assert c["escalate"]["earlier_incidents_24h"] == 2
    assert c["steps"][0]["tier"] == "L2"
    first = min(st["incidents"], key=lambda i: i["start"])
    assert "escalate" not in first["actions"][0]


def test_playbook_validation(tmp_path):
    good = json.load(open(PLAYBOOK, encoding="utf-8"))
    assert load_playbook(PLAYBOOK)
    bad = {"entries": [dict(good["entries"][0], steps=[{"text": "x", "tier": "L9"}])] + good["entries"][1:]}
    p = tmp_path / "pb.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_playbook(str(p))
