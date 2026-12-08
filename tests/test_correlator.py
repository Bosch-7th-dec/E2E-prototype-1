"""Correlator on a synthetic log with a known cause: A (disk error) -> B (kernel panic) 60 s later.

Also present: D travels with A 60% of the time (confounder, must be dropped), and error bursts where C1..C4 and B
fire together in random order (storm, must not create C -> B edges)."""
from collections import Counter
from datetime import datetime, timedelta

import numpy as np

from logpulse.agents.correlator_agent import CorrelatorAgent

TPL = {"N": ("heartbeat ok", "INFO", "app"), "A": ("disk sector read error", "ERROR", "disk"),
       "B": ("kernel panic machine check", "FATAL", "kernel"), "D": ("retrying io request", "WARN", "app"),
       **{f"C{k}": (f"storm error {k}", "ERROR", "app") for k in range(1, 5)}}


def make_state(seed=0):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1)
    ev = []

    def add(t, name, host="R01-M0-N1"):
        text, lvl, _ = TPL[name]
        ev.append({"ts": t, "source": "T", "host": host, "component": "", "level": lvl, "content": text,
                   "label": None, "session": "", "metrics": None, "raw": f"{t} {host} {lvl} {text}",
                   "template_id": f"T:{name}", "is_new": False})

    n_win = 4000
    for w in range(n_win):
        add(t0 + timedelta(seconds=30 * w + 1), "N", host="R05-M1-N0")
    a_wins = rng.choice(np.arange(10, n_win - 10), 80, replace=False)
    for w in a_wins:
        t = t0 + timedelta(seconds=30 * int(w) + 5)
        add(t, "A")
        if rng.random() < 0.6:
            add(t + timedelta(seconds=2), "D")
        if rng.random() < 0.9:
            add(t + timedelta(seconds=60), "B")
    for w in rng.choice(np.arange(10, n_win - 10), 25, replace=False):  # storms
        base = t0 + timedelta(seconds=30 * int(w) + 10)
        for name in rng.permutation(["C1", "C2", "C3", "C4", "B"]):
            add(base + timedelta(milliseconds=int(rng.integers(0, 5000))), str(name), host="R07-M0-N3")
    ev.sort(key=lambda e: e["ts"])
    cat = {f"T:{k}": {"template_id": f"T:{k}", "template": v[0], "tag": v[2], "levels": Counter({v[1]: 1}),
                      "worst_level": v[1], "count": sum(e["template_id"] == f"T:{k}" for e in ev)} for k, v in TPL.items()}
    b_time = next(e["ts"] for e in ev if e["template_id"] == "T:B" and e["host"] == "R01-M0-N1")
    inc = {"source": "T", "start": b_time, "end": b_time + timedelta(seconds=30), "peak_score": 1.0,
           "reason": {"patterns": [{"template_id": "T:B", "host": "R01-M0-N1", "new": False}], "text": "B spiked"}}
    return {"events": ev, "templates": cat, "incidents": [inc], "mode": "time"}


def test_recovers_cause_and_lag():
    state = CorrelatorAgent(window="30s").run(make_state())
    G = state["causal_graph"]
    assert G.has_edge("T:A", "T:B")
    assert G.edges["T:A", "T:B"]["lag_s"] == 60
    assert G.edges["T:A", "T:B"]["label"] == "likely cause"


def test_drops_confounder_and_storm():
    G = CorrelatorAgent(window="30s").run(make_state())["causal_graph"]
    assert not G.has_edge("T:D", "T:B"), "D only predicts B because it travels with A"
    for k in range(1, 5):
        assert not G.has_edge(f"T:C{k}", "T:B"), "storm co-occurrence is not a cause"


def test_incident_root_cause_is_A():
    state = CorrelatorAgent(window="30s").run(make_state())
    c = state["incidents"][0]["causal"]
    assert not c["fallback"]
    assert c["root"] == "T:A" and c["symptom"] == "T:B"
    assert c["path"][0]["line"] and "disk sector read error" in c["path"][0]["line"]


# ---------------- root-cause tree ----------------
def two_cause_state(seed=3):
    """B (kernel panic) is caused by A (disk error, 60 s before) 50 times and by C (power fault, 30 s before) 25 times."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1)
    ev = []
    names = {"N": ("heartbeat ok", "INFO", "app"), "A": ("disk sector read error", "ERROR", "disk"),
             "B": ("kernel panic machine check", "FATAL", "kernel"), "C": ("power supply voltage fault", "ERROR", "power")}

    def add(t, name, host="R01-M0-N1"):
        text, lvl, _ = names[name]
        ev.append({"ts": t, "source": "T", "host": host, "component": "", "level": lvl, "content": text,
                   "label": None, "session": "", "metrics": None, "raw": f"{t} {host} {lvl} {text}",
                   "template_id": f"T:{name}", "is_new": False})
    n_win = 5000
    for w in range(n_win):
        add(t0 + timedelta(seconds=30 * w + 1), "N", host="R05-M1-N0")
    wins = rng.choice(np.arange(20, n_win - 20), 75, replace=False)
    for k, w in enumerate(wins):
        t = t0 + timedelta(seconds=30 * int(w) + 5)
        cause, lag = ("A", 60) if k < 50 else ("C", 30)
        add(t, cause)
        add(t + timedelta(seconds=lag), "B")
    ev.sort(key=lambda e: e["ts"])
    cat = {f"T:{k}": {"template_id": f"T:{k}", "template": v[0], "tag": v[2], "levels": Counter({v[1]: 1}),
                      "worst_level": v[1], "count": 1} for k, v in names.items()}
    # an incident whose window holds a B preceded by both an A (90 s before) and a C (30 s before)
    tb = t0 + timedelta(seconds=30 * 2 + 5)
    add(tb - timedelta(seconds=60), "A")
    add(tb - timedelta(seconds=30), "C")
    add(tb, "B")
    ev.sort(key=lambda e: e["ts"])
    inc = {"source": "T", "start": tb, "end": tb + timedelta(seconds=20), "peak_score": 1.0,
           "reason": {"patterns": [{"template_id": "T:B", "host": "R01-M0-N1", "new": False}], "text": "B"}}
    return {"events": ev, "templates": cat, "incidents": [inc], "mode": "time"}


def test_tree_shows_both_real_causes_with_shares():
    st = CorrelatorAgent(window="30s").run(two_cause_state())
    rca = st["incidents"][0]["rca"]
    roots = {n["node"]: n for n in rca["nodes"] if "share" in n}
    assert {"T:A", "T:C"} <= set(roots), roots.keys()
    assert abs(sum(n["share"] for n in roots.values()) - 1.0) < 0.01
    best = max(roots.values(), key=lambda n: n["share"])
    assert best["best"] and st["incidents"][0]["causal"]["root"] == best["node"]


def test_tree_has_no_confounder_or_storm_roots_and_valid_layout():
    st = CorrelatorAgent(window="30s").run(make_state())
    rca = st["incidents"][0]["rca"]
    leaves = {n["node"] for n in rca["nodes"] if "share" in n}
    assert "T:D" not in leaves and not any(l.startswith("T:C") for l in leaves)
    assert len({(n["col"], n["lane"]) for n in rca["nodes"]}) == len(rca["nodes"])
    kids = {}
    for n in rca["nodes"]:
        if n["parent"] is not None:
            kids.setdefault(n["parent"], []).append(n["lane"])
    for n in rca["nodes"]:
        if n["id"] in kids:
            assert abs(n["lane"] - sum(kids[n["id"]]) / len(kids[n["id"]])) < 1e-9


def test_session_tree_marks_missing_step():
    import pandas as pd
    t0 = pd.Timestamp("2008-11-09 20:00:00")
    events = [{"host": "", "raw": f"line {k}"} for k in range(4)]
    seq = pd.DataFrame({"template_id": ["H:alloc", "H:recv", "H:exc"], "ts": [t0, t0, t0 + pd.Timedelta("2s")],
                        "row": [0, 1, 2]})
    warn = seq[seq["template_id"] == "H:exc"]
    cat = {"H:alloc": {"template": "allocateBlock <BLK>"}, "H:recv": {"template": "Receiving block <BLK>"},
           "H:exc": {"template": "writeBlock <BLK> received exception"}, "H:stored": {"template": "addStoredBlock <BLK>"}}
    rca = CorrelatorAgent().session_tree(seq, warn, "H:stored", 0, 3, cat, events)
    sym = next(n for n in rca["nodes"] if n["depth"] == 0)
    assert sym["kind"] == "missing" and "seen 0x, expected 3x" in sym["label"]
    root = next(n for n in rca["nodes"] if "share" in n)
    assert root["node"] == "H:exc" and root["share"] == 1.0
