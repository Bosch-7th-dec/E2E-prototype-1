"""Unsupervised Detector on a WHOLE dataset, straight from the preprocessed Drain3 output (no re-parsing).

    python -m logpulse.eval.full_eval --dataset BGL       # 4.7M lines, ~14.5k windows of 5 min
    python -m logpulse.eval.full_eval --dataset HDFS      # 11.2M lines, 575k complete block sessions

Why: bgl_eval / hdfs_eval re-parse the first 1-2M lines. On HDFS only ~6% of the blocks in that slice are complete,
so failures whose bad events come later are unscoreable; on BGL the slice has ~27 anomalous test windows (noisy F1).
Here the Detector sees every line; the first --train-frac of windows is its (unlabelled) training period.
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..agents.detector_agent import ERROR_LEVELS, DetectorAgent
from .metrics import lead_and_false_alarms, score_table

PRE = os.path.join("Dataset", "preprocessed")


class _Raw:
    """events[r]["raw"] for evidence lines, without building millions of dicts."""
    def __init__(self, content):
        self.content = content

    def __getitem__(self, r):
        return {"raw": self.content[int(r)].as_py()}


def load(name):
    t = pq.read_table(os.path.join(PRE, name, "structured.parquet"),
                      columns=["ts", "host", "level", "template_id", "is_new", "label", "session", "content"])
    content = t.column("content").combine_chunks()
    df = t.drop(["content"]).to_pandas()
    tid = df["template_id"].to_numpy()
    names = np.array([f"{name}:{k}" for k in range(int(tid.max()) + 1)], dtype=object)
    df["template_id"] = names[tid]  # shared string objects: cheap
    df["source"] = name
    df["host"] = df["host"].fillna("")
    df["label"] = df["label"].astype(float)
    df["session"] = df["session"].fillna("")
    df["is_err"] = df["level"].isin(ERROR_LEVELS)
    df["row"] = np.arange(len(df))

    tpl = pd.read_csv(os.path.join(PRE, name, "templates.csv"))
    lvl_cols = [c for c in tpl.columns if c.startswith("n_")]
    cat = {}
    for _, r in tpl.iterrows():
        levels = Counter({c[2:]: int(r[c]) for c in lvl_cols if pd.notna(r[c]) and r[c] > 0})
        cat[f"{name}:{r['template_id']}"] = {"template_id": f"{name}:{r['template_id']}", "template": r["template"],
                                              "tag": r["tag"], "worst_level": r["worst_level"],
                                              "count": int(r["count"]), "levels": levels}
    return df, cat, _Raw(content)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="HDFS", choices=["HDFS", "BGL"])
    ap.add_argument("--train-frac", type=float, default=0.4)
    a = ap.parse_args()
    t0 = time.time()
    df, cat, raw = load(a.dataset)
    mode = "session" if a.dataset == "HDFS" else "time"
    t1 = time.time()
    det = DetectorAgent(mode=mode, window="5min", train_frac=a.train_frac)
    w, incidents = det.detect(df, cat, raw)
    t2 = time.time()
    print(f"{a.dataset}: {len(df):,} lines, {len(cat)} templates, {len(w):,} {'sessions' if mode == 'session' else 'windows'}, "
          f"train = first {a.train_frac:.0%} (labels unused); load {t1 - t0:.0f}s, detect {t2 - t1:.0f}s")
    if mode == "session":
        print(f"{len(getattr(det, 'invariants_', []))} count invariants mined")
    table = score_table(w)
    if mode == "session":
        table = table.drop(index=[r for r in ("  error trend only", "baseline: error-count > p99") if r in table.index])
    print(table.to_string())
    if mode == "time":
        print("\n", lead_and_false_alarms(w, incidents))
    print(f"\n{len(incidents):,} incidents; strongest:")
    for i in incidents[:3]:
        print(f"  [{i['severity']}] {i['signals']}  {i['reason']['text'][:150]}")


if __name__ == "__main__":
    main()
