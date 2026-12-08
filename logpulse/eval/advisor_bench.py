"""Advisor model bake-off: same incidents, same prompts, several local models.

    python -m logpulse.eval.advisor_bench --models qwen2.5:3b llama3.2:3b
    python -m logpulse.eval.advisor_bench --models qwen2.5:3b qwen2.5:7b --bgl-lines 1000000 --hdfs-lines 300000

Per model: share of incidents explained by the LLM (rest fell back to the template), share of statements that
passed the evidence check, why the rest were dropped, latency. No cache: every call is real.
"""
import argparse
import statistics
import time
from collections import Counter

from .. import llm
from ..agents.advisor_agent import SECTIONS, AdvisorAgent
from ..run_pipeline import run


def bench(states, model, per_dataset):
    ok, why = llm.available(model)
    if not ok:
        return {"model": model, "skipped": why}
    llm.warm(model)
    ag = AdvisorAgent(model=model, cache=None)
    rows, reasons = [], Counter()
    for name, st in states:
        by_id = {i["id"]: i for i in st["incidents"]}
        for iid in st["incident_ranking"][:per_dataset]:
            t0 = time.time()
            a = ag.explain(by_id[iid], st)
            v = a.get("verdict") or {"kept": 0, "dropped": []}
            total = v["kept"] + sum(d["section"] in SECTIONS for d in v["dropped"])
            reasons.update(d["reason"].split("'")[0].split(" is not")[0][:40] for d in v["dropped"])
            rows.append({"dataset": name, "llm": a["source"].startswith("llm"), "kept": v["kept"], "total": total,
                         "latency": time.time() - t0, "why_template": a.get("why_template", "")})
    n = len(rows)
    return {"model": model, "incidents": n,
            "explained_by_llm": f'{sum(r["llm"] for r in rows)}/{n}',
            "statements_kept": f'{sum(r["kept"] for r in rows)}/{sum(r["total"] for r in rows)}',
            "kept_share": round(sum(r["kept"] for r in rows) / max(sum(r["total"] for r in rows), 1), 2),
            "median_latency_s": round(statistics.median(r["latency"] for r in rows), 1) if rows else None,
            "max_latency_s": round(max(r["latency"] for r in rows), 1) if rows else None,
            "drop_reasons": dict(reasons.most_common(4)),
            "fallbacks": Counter(r["why_template"][:50] for r in rows if not r["llm"]).most_common(3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b"])
    ap.add_argument("--bgl-lines", type=int, default=1_000_000)
    ap.add_argument("--hdfs-lines", type=int, default=300_000)
    ap.add_argument("--per-dataset", type=int, default=5)
    a = ap.parse_args()
    states = [("BGL", run("Dataset/BGL.zip", max_lines=a.bgl_lines, verbose=False))]
    if a.hdfs_lines:
        states.append(("HDFS", run("Dataset/HDFS_v1.zip", mode="session", max_lines=a.hdfs_lines, verbose=False)))
    for m in a.models:
        r = bench(states, m, a.per_dataset)
        print("\n" + "\n".join(f"  {k:18s} {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
