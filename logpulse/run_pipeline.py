"""Given a log -> Parser agent (Drain3) -> Detector agent -> report.

    python -m logpulse.run_pipeline --input Dataset/BGL.zip --max-lines 1000000
    python -m logpulse.run_pipeline --input Dataset/HDFS_v1.zip --mode session --max-lines 2000000
    python -m logpulse.run_pipeline --input some_unknown.log            # format auto-detected
    # supervised: trained model (python -m logpulse.train), scored on the last 20% of BGL it never saw
    python -m logpulse.run_pipeline --input Dataset/BGL.zip --model models/BGL_detector.joblib --skip-lines 3770000
"""
import argparse
import itertools
import json
import os
import shutil
import time

import pandas as pd

from .agents.detector_agent import DetectorAgent
from .agents.parser_agent import ParserAgent
from .eval.metrics import lead_and_false_alarms, score_table
from .loaders import iter_events


def run(input_path, fmt="auto", source=None, max_lines=None, mode="time", window="5min", train_frac=0.4,
        clean_train=False, year=None, verbose=True, model=None, skip_lines=0, state_dir="state/run"):
    t0 = time.time()
    stats = {}
    it = iter_events(input_path, fmt, source, None, year, stats=stats)
    events = list(itertools.islice(it, skip_lines, skip_lines + max_lines if max_lines else None))
    t1 = time.time()
    state = {"events": events}
    parser = ParserAgent()
    if model:  # start from the Drain3 state the model was trained with, so template ids match
        import joblib
        model = joblib.load(model) if isinstance(model, str) else model
        src = events[0]["source"] if events else model["dataset"]
        os.makedirs(state_dir, exist_ok=True)
        shutil.copy(os.path.join(model["drain3_state_dir"], f"drain3_{model['dataset']}.bin"),
                    os.path.join(state_dir, f"drain3_{src}.bin"))  # working copy: training state stays untouched
        parser = ParserAgent(state_dir=state_dir)
    state = parser.run(state)
    t2 = time.time()
    state = DetectorAgent(mode=mode, window=window, train_frac=train_frac, clean_train=clean_train,
                          model=model).run(state)
    t3 = time.time()
    state["timing"] = {"load_s": round(t1 - t0, 1), "parse_s": round(t2 - t1, 1), "detect_s": round(t3 - t2, 1),
                       "lines_per_s": round(len(events) / max(t3 - t0, 1e-9))}
    state["format"], state["mode"] = stats.get("format"), (model or {}).get("mode", mode)
    if verbose:
        report(state)
    return state


def report(state, n_incidents=8):
    ev, cat, w, inc = state["events"], state["templates"], state["windows"], state["incidents"]
    print(f"\n=== LogPulse  format={state['format']}  lines={len(ev):,}  templates={len(cat)}  "
          f"windows={len(w):,}  timing={state['timing']}")
    print("\nTop patterns (Parser agent):")
    for c in sorted(cat.values(), key=lambda c: -c["count"])[:8]:
        print(f"  {c['count']:9,d}  [{c['tag']:7}] {c['worst_level']:5}  {c['template'][:90]}")
    test = w[~w["is_train"]]
    flag = test["alert"].astype(bool) if "alert" in test else test["n_signals"] > 0
    print(f"\nDetector: {int(flag.sum()):,} alerted test windows of {len(test):,}; "
          f"{len(inc)} incidents  (HIGH {sum(i['severity'] == 'HIGH' for i in inc)}, "
          f"MEDIUM {sum(i['severity'] == 'MEDIUM' for i in inc)}, LOW {sum(i['severity'] == 'LOW' for i in inc)})")
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    for i in sorted(inc, key=lambda i: (order[i["severity"]], -i["peak_score"]))[:n_incidents]:
        print(f"\n  [{i['severity']}] {i['start']} -> {i['end']}  signals={','.join(i['signals'])}  "
              f"first={i['first_signal']['signal'] if i['first_signal'] else '-'}")
        print(f"    why: {i['reason']['text']}")
        for e in i["reason"]["evidence"][:3]:
            print(f"    > {e['line'][:140]}")
    if "label" in w and w["label"].sum() > 0:
        print("\nEvaluation (test windows only):")
        print(score_table(w).to_string())
        if state.get("mode", "time") == "time" and "trend_flag" in w:
            print("\nLead time / false alarms:", lead_and_false_alarms(w, inc))


def to_json(state, path):
    def conv(o):
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        return str(o)
    out = {"format": state["format"], "timing": state["timing"],
           "templates": [{k: v for k, v in c.items() if k != "levels"} | {"levels": dict(c["levels"])}
                         for c in state["templates"].values()],
           "incidents": state["incidents"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, default=conv, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--format", default="auto", help="auto | generic | BGL | HDFS | OpenStack | SSH | Linux | Mac | ...")
    ap.add_argument("--source")
    ap.add_argument("--max-lines", type=int)
    ap.add_argument("--mode", default="time", choices=["time", "session"])
    ap.add_argument("--window", default="5min")
    ap.add_argument("--train-frac", type=float, default=0.4)
    ap.add_argument("--clean-train", action="store_true", help="drop labelled windows from training (semi-supervised)")
    ap.add_argument("--year", type=int, default=None,
                    help="year for formats without one (syslog, SSH, Mac); default: current year")
    ap.add_argument("--json", help="write templates + incidents to this file")
    ap.add_argument("--model", help="trained detector bundle (models/<DATASET>_detector.joblib) -> supervised mode")
    ap.add_argument("--skip-lines", type=int, default=0, help="start after this many lines (e.g. score unseen data)")
    a = ap.parse_args()
    state = run(a.input, a.format, a.source, a.max_lines, a.mode, a.window, a.train_frac, a.clean_train, a.year,
                model=a.model, skip_lines=a.skip_lines)
    if a.json:
        to_json(state, a.json)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
