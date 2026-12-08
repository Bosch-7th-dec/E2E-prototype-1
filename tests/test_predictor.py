"""Predictor on a synthetic stream: a precursor P shows up 10 min before every failure F (labelled).

Online mode must learn P and warn about the later failures ~10 min ahead; windows inside failures are 'ongoing'."""
from collections import Counter
from datetime import datetime, timedelta

import numpy as np

from logpulse.agents.predictor_agent import PredictorAgent


def make_state(seed=1, n_fail=60, days=6):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1)
    ev = []

    def add(t, name, lvl, label):
        ev.append({"ts": t, "source": "S", "host": "h1", "component": "", "level": lvl, "content": name,
                   "label": label, "session": "", "metrics": None, "raw": f"{t} {lvl} {name}",
                   "template_id": f"S:{name}", "is_new": False})

    minutes = days * 24 * 60
    for m in range(minutes):
        add(t0 + timedelta(minutes=m, seconds=5), "heartbeat", "INFO", 0)
        if rng.random() < 0.02:
            add(t0 + timedelta(minutes=m, seconds=20), "noise_warn", "WARN", 0)
    fails = np.sort(rng.choice(np.arange(60, minutes - 30), n_fail, replace=False))
    incidents = []
    for f in fails:
        ft = t0 + timedelta(minutes=int(f), seconds=30)
        add(ft - timedelta(minutes=10), "precursor_fan_slow", "WARN", 0)
        for k in range(3):
            add(ft + timedelta(seconds=k), "node_failure", "FATAL", 1)
        incidents.append({"source": "S", "start": ft, "end": ft + timedelta(seconds=3), "peak_score": 1.0,
                          "severity": "HIGH", "reason": {"patterns": [], "text": "", "evidence": []}})
    ev.sort(key=lambda e: e["ts"])
    for i, e in enumerate(ev):
        e["row"] = i
    names = {"heartbeat": "INFO", "noise_warn": "WARN", "precursor_fan_slow": "WARN", "node_failure": "FATAL"}
    cat = {f"S:{n}": {"template": n, "tag": "app", "levels": Counter({l: 1}), "worst_level": l} for n, l in names.items()}
    return {"events": ev, "templates": cat, "incidents": incidents, "mode": "time"}, fails


def test_learns_precursor_lead():
    state, _ = make_state()
    state = PredictorAgent(window="1min", horizon="30min").run(state)
    assert state["predictor"]["kind"].startswith("online")
    later = state["incidents"][int(len(state["incidents"]) * 0.8):]  # the part the online model did not fit on
    warned = [i["prediction"] for i in later if i["prediction"]["warned"]]
    assert len(warned) >= 0.7 * len(later)
    leads = [p["lead_min"] for p in warned]
    assert 8 <= np.median(leads) <= 12
    assert any("precursor_fan_slow" in d for p in warned for d in p["drivers"])


def test_inside_failure_is_ongoing_not_warning():
    state, _ = make_state()
    state = PredictorAgent(window="1min", horizon="30min").run(state)
    rw = state["risk_windows"]
    assert not (rw["warn"] & rw["ongoing"]).any()
