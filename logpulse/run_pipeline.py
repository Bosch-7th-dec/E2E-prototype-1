"""Given a log -> Parser (Drain3) -> Detector -> Correlator -> Predictor -> Recommender -> Advisor agents -> report.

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
from collections import Counter

import pandas as pd

from .agents.advisor_agent import AdvisorAgent
from .agents.correlator_agent import CorrelatorAgent, graph_summary
from .agents.detector_agent import DetectorAgent
from .agents.parser_agent import ParserAgent
from .agents.predictor_agent import PredictorAgent
from .agents.recommender_agent import RecommenderAgent
from .eval.metrics import lead_and_false_alarms, score_table
from .loaders import iter_events
from .rca import ascii_tree


def run(input_path, fmt="auto", source=None, max_lines=None, mode="time", window="5min", train_frac=0.4,
        clean_train=False, year=None, verbose=True, model=None, skip_lines=0, state_dir="state/run",
        correlate=True, predictor=None, predict=True, advise=False, llm_model=None, advise_top=5):
    t0 = time.time()
    stats = {}
    it = iter_events(input_path, fmt, source, None, year, stats=stats)
    events = list(itertools.islice(it, skip_lines, skip_lines + max_lines if max_lines else None))
    t1 = time.time()
    state = {"events": events}
    parser = ParserAgent()
    import joblib
    model = joblib.load(model) if isinstance(model, str) else model
    predictor = joblib.load(predictor) if isinstance(predictor, str) else predictor
    bundle = model or predictor
    if bundle:  # start from the Drain3 state the model was trained with, so template ids match
        src = events[0]["source"] if events else bundle["dataset"]
        os.makedirs(state_dir, exist_ok=True)
        shutil.copy(os.path.join(bundle["drain3_state_dir"], f"drain3_{bundle['dataset']}.bin"),
                    os.path.join(state_dir, f"drain3_{src}.bin"))  # working copy: training state stays untouched
        parser = ParserAgent(state_dir=state_dir)
    state = parser.run(state)
    t2 = time.time()
    state = DetectorAgent(mode=mode, window=window, train_frac=train_frac, clean_train=clean_train,
                          model=model).run(state)
    t3 = time.time()
    state["format"], state["mode"] = stats.get("format"), (model or {}).get("mode", mode)
    if correlate:
        state = CorrelatorAgent().run(state)
    t4 = time.time()
    if predict:
        state = PredictorAgent(model=predictor).run(state)
    t5a = time.time()
    state = RecommenderAgent().run(state)
    t5b = time.time()
    if advise:
        state = AdvisorAgent(top_k=advise_top, model=llm_model).run(state)
    t5 = time.time()
    state["timing"] = {"load_s": round(t1 - t0, 1), "parse_s": round(t2 - t1, 1), "detect_s": round(t3 - t2, 1),
                       "correlate_s": round(t4 - t3, 1), "predict_s": round(t5a - t4, 1),
                       "recommend_s": round(t5b - t5a, 1), "advise_s": round(t5 - t5b, 1),
                       "lines_per_s": round(len(events) / max(t5 - t0, 1e-9))}
    if verbose:
        report(state)
    return state


def report(state, n_incidents=8):
    ev, cat, w, inc = state["events"], state["templates"], state["windows"], state["incidents"]
    print(f"\n=== LogPulse  format={state['format']}  lines={len(ev):,}  templates={len(cat)}  "
          f"windows={len(w):,}  timing={state['timing']}")
    r = state.get("risk")
    if r:
        eta = f", failure expected in ~{r['eta_min']:.0f} min" if r.get("eta_min") else ""
        p = f"{r['prob']:.0%}" if r.get("prob") is not None else "-"
        print(f"\nRISK NOW [{r['level']}] p={p} of a failure within {r.get('horizon_min', 0):.0f} min{eta}  "
              f"(at {r.get('at', '-')}, {r['kind']}; {r.get('warnings', 0)} warning minutes in this log)")
        if r.get("drivers"):
            print(f"  driven by: {'; '.join(r['drivers'])}")
        for e in r.get("path", []):
            print(f"  may follow: {e['from'][:50]} -> {e['to'][:50]} ({e['label']}, {e['lift']}x)")
        for c in state.get("preventive_actions", []):
            print(f"  PREVENT: {c['title']}  -> {c['steps'][0]['text'][:110]}  [{c['steps'][0]['tier']}]")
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
        if i.get("rca") and i["rca"].get("nodes"):
            print("    root-cause tree (* = most likely chain):")
            for line in ascii_tree(i["rca"], width=120):
                print("      " + line)
        elif i.get("causal"):
            print(f"    cause: {i['causal']['text'][:240]}")
        for c in i.get("actions", [])[:2]:
            rp = c.get("rpn")
            print(f"    action [{c['confidence']}]: {c['title']}  (RPN {rp} = S{c.get('s')} x O{c.get('o')} x D{c.get('d')}; "
                  f"{c['matched_on'][:60]})")
            if c.get("escalate"):
                print(f"      ESCALATE: {c['escalate']['why']}")
            for st_ in c["steps"][:2]:
                print(f"      [{st_['tier']}] {st_['text'][:120]}")
        pr = i.get("prediction")
        if pr and pr.get("warned"):
            print(f"    predicted: {pr['lead_min']:.0f} min ahead (p={pr['prob']:.0%}"
                  + (", confident" if pr.get("confident") else "") + f"), driven by {'; '.join(pr.get('drivers', []))}")
        elif pr:
            print("    predicted: no (sudden onset)" if "note" not in pr else f"    predicted: {pr['note']}")
        for e in i["reason"]["evidence"][:3]:
            print(f"    > {e['line'][:140]}")
    adv = [i for i in inc if i.get("advice")]
    if adv:
        a = state.get("advisor", {})
        print(f"\nAdvisor ({a.get('model')}; {a.get('llm', 0)}/{a.get('explained', 0)} from the LLM, status: {a.get('status')}):")
        for i in adv:
            print_advice(i)
    if state.get("action_summary"):
        print("\nRecommender (fleet view):")
        for a in state["action_summary"][:6]:
            print(f"  {a['incidents']:4d} incidents  max RPN {a['max_rpn']:4d}  {a['title'][:55]:55s}  racks {','.join(a['racks'][:4])}")
    G = state.get("causal_graph")
    if G is not None and G.number_of_edges():
        lab = Counter(d["label"] for _, _, d in G.edges(data=True))
        print(f"\nCorrelator: {G.number_of_nodes()} signals, {G.number_of_edges()} edges ({dict(lab)}); strongest:")
        for e in graph_summary(G, 10)["edges"]:
            lag = f"+{e['lag_s']:.0f}s" if e.get("lag_s") is not None else "next"
            print(f"  {e['lift']:6.1f}x n={e['support']:<5} {lag:>6}  {G.nodes[e['src']]['label'][:50]}  ->  "
                  f"{G.nodes[e['dst']]['label'][:50]}")
    if "label" in w and w["label"].sum() > 0:
        print("\nEvaluation (test windows only):")
        print(score_table(w).to_string())
        if state.get("mode", "time") == "time" and "trend_flag" in w:
            print("\nLead time / false alarms:", lead_and_false_alarms(w, inc))


def print_advice(i):
    a = i["advice"]
    pack = {p["id"]: p for p in i.get("evidence_pack", [])}
    src = a["source"] + (f", {a.get('latency_s')}s" if a.get("latency_s") else "") + \
        (f"; fallback because: {a['why_template'][:80]}" if a.get("why_template") else "")
    print(f"\n  {i['id']} [{a.get('confidence')}] {a['headline']}   ({src})")
    for sec in ("what_happened", "why", "what_next"):
        for st in a.get(sec, []):
            print(f"    {sec.replace('_', ' ')}: {st['text']}  {st['cites']}")
    for p in a.get("recommended", []):
        print(f"    do: {p['card']}: {p['reason']}")
    v = a.get("verdict")
    if v:
        print(f"    evidence check: kept {v['kept']}, dropped {len(v['dropped'])}"
              + "".join(f"\n      - dropped ({d['reason']}): {d['text'][:90]}" for d in v["dropped"][:3]))
    for c in sorted({c for sec in ("what_happened", "why", "what_next") for st in a.get(sec, []) for c in st["cites"]},
                    key=lambda x: int(x[1:]))[:4]:
        if c in pack:
            print(f"      {c}: {pack[c]['line'][:130]}")


def print_answer(ans):
    print(f"\nQ: {ans['question']}   ({ans['source']}{', ' + str(ans.get('latency_s')) + 's' if ans.get('latency_s') else ''})")
    for st in ans["answer"]:
        print(f"  - {st['text']}  {st['cites']}")
    for c in ans.get("cards", []):
        print(f"  card {c}: {ans['cards_map'].get(c, c) if 'cards_map' in ans else ''}")
    ev = {p["id"]: p for p in ans["evidence"]}
    for c in sorted({c for st in ans["answer"] for c in st["cites"]}, key=lambda x: int(x[1:]))[:5]:
        if c in ev:
            print(f"    {c} ({ev[c]['incident']}): {ev[c]['line'][:120]}")
    if ans.get("followups"):
        print("  follow-ups:", " | ".join(ans["followups"]))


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
    ap.add_argument("--predictor", help="trained Predictor bundle (models/<DATASET>_predictor.joblib)")
    ap.add_argument("--advise", action="store_true", help="Advisor: LLM explanation of the top incidents (Ollama)")
    ap.add_argument("--ask", action="append", help="question for the Advisor (repeatable)")
    ap.add_argument("--llm-model", help="override OLLAMA_MODEL, e.g. qwen2.5:3b")
    a = ap.parse_args()
    state = run(a.input, a.format, a.source, a.max_lines, a.mode, a.window, a.train_frac, a.clean_train, a.year,
                model=a.model, skip_lines=a.skip_lines, predictor=a.predictor, advise=a.advise,
                llm_model=a.llm_model)
    for q in a.ask or []:
        ans = AdvisorAgent(model=a.llm_model).ask(state, q)
        print_answer(ans)
    if a.json:
        to_json(state, a.json)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
