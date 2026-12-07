"""Train the supervised Detector model on a preprocessed dataset and save it.

    python -m logpulse.train --dataset BGL --experiments      # compare feature sets (honest 60/20/20 split)
    python -m logpulse.train --dataset BGL                    # train + save models/BGL_detector.joblib
    python -m logpulse.train --dataset HDFS

Model = XGBoost on window/session features (features.py)  OR  "never-seen ERROR/FATAL pattern repeats >= k".
Hyper-parameters, probability threshold and k are all chosen on the validation split; test is scored once.
The saved model is then refit on train + validation (test stays unseen) and bundled with everything the
Detector needs at runtime: feature spec, threshold, k, known templates, window, Drain3 state path.
"""
import argparse
import itertools
import json
import os
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .eval.metrics import prf
from .features import FeatureSpec, templates_from_csv

PRE = os.path.join("Dataset", "preprocessed")
MODELS = "models"
GROUPS = {
    "ids only": ("ids", "volume"),
    "ids + semantic": ("ids", "semantic", "volume"),
    "ids + context": ("ids", "volume", "context"),
    "ids + semantic + context": ("ids", "semantic", "volume", "context"),
    "semantic + context (no ids)": ("semantic", "volume", "context"),
    "ids + semantic + pairs": ("ids", "semantic", "volume", "pairs"),        # session datasets (HDFS)
    "ids + pairs": ("ids", "volume", "pairs"),
}


def load(name):
    meta = json.load(open(os.path.join(PRE, name, "meta.json")))
    m = pd.read_parquet(os.path.join(PRE, name, "event_matrix.parquet")).sort_values("start").reset_index(drop=True)
    ecols = [c for c in m.columns if c.startswith("E") and c[1:].isdigit()]
    counts = m[ecols].copy()
    counts.columns = [int(c[1:]) for c in ecols]
    stats = m[["n_lines", "n_err", "start"]]
    y = (m["label"].fillna(0) > 0).to_numpy()
    tpl = templates_from_csv(os.path.join(PRE, name, "templates.csv"))
    traces = None
    tpath = os.path.join(PRE, name, "event_traces.parquet")
    if meta["grouping"] == "session" and os.path.exists(tpath):
        tr = pd.read_parquet(tpath, columns=["session", "trace"]).set_index("session")["trace"]
        traces = [list(map(int, t.split())) for t in tr.loc[m["session"]].to_numpy()]
    meta["traces"] = traces
    return m, counts, stats, y, tpl, meta


def split(n, a=0.6, b=0.8):
    i, j = int(n * a), int(n * b)
    return np.arange(0, i), np.arange(i, j), np.arange(j, n)


def best_threshold(score, y):
    cands = np.unique(np.quantile(score, np.linspace(0.3, 0.9999, 300)))
    return max(cands, key=lambda t: prf(y, score >= t)["f1"]) if len(cands) else 0.5


def fit_xgb(X, y, fit, val, depth=6, mcw=1, lr=0.05, n_estimators=600, early=True):
    pos = max(int(y[fit].sum()), 1)
    model = XGBClassifier(n_estimators=n_estimators, max_depth=depth, min_child_weight=mcw, learning_rate=lr,
                          subsample=0.8, colsample_bytree=0.6, scale_pos_weight=(len(fit) - pos) / pos,
                          eval_metric="aucpr", early_stopping_rounds=40 if early else None,
                          random_state=42, n_jobs=-1, tree_method="hist")
    if early:
        model.fit(X[fit], y[fit], eval_set=[(X[val], y[val])], verbose=False)
    else:
        model.fit(X[fit], y[fit], verbose=False)
    return model


def tune(X, y, tr, va, grid=None):
    """Small grid on validation F1 (at the best validation threshold)."""
    grid = grid or list(itertools.product([4, 6, 8], [1, 5]))
    best = None
    for depth, mcw in grid:
        mdl = fit_xgb(X, y, tr, va, depth, mcw)
        s = mdl.predict_proba(X[va])[:, 1]
        thr = best_threshold(s, y[va])
        f = prf(y[va], s >= thr)["f1"]
        if best is None or f > best[0]:
            best = (f, depth, mcw, mdl, thr)
    return best


def unseen_counts(counts, tpl, known_ids, levels=("ERROR", "FATAL")):
    cols = [c for c in counts.columns if c not in known_ids and tpl.get("level", pd.Series()).get(c) in levels]
    return counts[cols].sum(axis=1).to_numpy() if cols else np.zeros(len(counts))


def choose_k(y, flag_model, unseen, ks=(1, 3, 10, 50)):
    return max(ks, key=lambda k: prf(y, flag_model | (unseen >= k))["f1"])


def evaluate(name, counts, stats, y, tpl, tr, va, te, groups, mode, traces=None):
    t0 = time.time()
    spec = FeatureSpec.fit(counts.iloc[tr], tpl, context=(mode == "time"), groups=groups,
                           traces_train=[traces[i] for i in tr] if traces else None)
    X = spec.transform(counts, stats, tpl, traces)
    f_val, depth, mcw, mdl, thr = tune(X, y, tr, va)
    s = mdl.predict_proba(X)[:, 1]
    flag = s >= thr
    seen_tr = set(counts.columns[counts.iloc[tr].sum(axis=0).to_numpy() > 0])
    seen_trva = set(counts.columns[counts.iloc[np.r_[tr, va]].sum(axis=0).to_numpy() > 0])
    k = choose_k(y[va], flag[va], unseen_counts(counts.iloc[va], tpl, seen_tr))
    hyb_te = flag[te] | (unseen_counts(counts.iloc[te], tpl, seen_trva) >= k)
    xt, ht = prf(y[te], flag[te]), prf(y[te], hyb_te)
    return {"features": name, "n_feat": X.shape[1], "depth": depth, "mcw": mcw, "train_f1": prf(y[tr], flag[tr])["f1"],
            "val_f1": round(f_val, 3), "xgb_test_P": xt["precision"], "xgb_test_R": xt["recall"],
            "xgb_test_f1": xt["f1"], "k": k, "hybrid_test_P": ht["precision"], "hybrid_test_R": ht["recall"],
            "hybrid_test_f1": ht["f1"], "s": round(time.time() - t0, 1)}


def experiments(dataset):
    m, counts, stats, y, tpl, meta = load(dataset)
    tr, va, te = split(len(y))
    mode = meta["grouping"]
    print(f"{dataset}: {len(y):,} rows, {counts.shape[1]} templates, anomalous train {y[tr].mean():.1%} "
          f"val {y[va].mean():.1%} test {y[te].mean():.1%}\n", flush=True)
    rows = []
    for name, groups in GROUPS.items():
        if (mode == "time" and "pairs" in groups) or (mode != "time" and "context" in groups):
            continue
        rows.append(evaluate(name, counts, stats, y, tpl, tr, va, te, groups, mode, meta["traces"]))
        print(pd.DataFrame(rows[-1:]).to_string(index=False, header=len(rows) == 1), flush=True)
    return pd.DataFrame(rows)


def train_and_save(dataset, groups_name, out_dir=MODELS, window="5min"):
    m, counts, stats, y, tpl, meta = load(dataset)
    tr, va, te = split(len(y))
    mode = meta["grouping"]
    groups = GROUPS[groups_name]
    traces = meta["traces"]
    report = evaluate(groups_name, counts, stats, y, tpl, tr, va, te, groups, mode, traces)
    # final model: refit on train + validation with the chosen settings, same threshold and k
    fit = np.r_[tr, va]
    spec = FeatureSpec.fit(counts.iloc[fit], tpl, context=(mode == "time"), groups=groups,
                           traces_train=[traces[i] for i in fit] if traces else None)
    X = spec.transform(counts, stats, tpl, traces)
    probe = fit_xgb(X, y, tr, va, report["depth"], report["mcw"])  # n_estimators from early stopping
    thr = best_threshold(probe.predict_proba(X[va])[:, 1], y[va])
    n_est = max(int(probe.best_iteration) + 1, 50)
    final = fit_xgb(X, y, fit, va, report["depth"], report["mcw"], n_estimators=n_est, early=False)
    known = sorted(int(c) for c in counts.columns[counts.iloc[fit].sum(axis=0).to_numpy() > 0])
    bundle = {"dataset": dataset, "mode": mode, "window": window if mode == "time" else None,
              "model": final, "spec": spec, "threshold": float(thr), "k_unseen": int(report["k"]),
              "known_templates": known, "unseen_levels": ("ERROR", "FATAL"),
              "drain3_state_dir": os.path.join(PRE, dataset), "metrics": report,
              "trained_rows": int(len(fit)), "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{dataset}_detector.joblib")
    joblib.dump(bundle, path)
    return path, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["BGL", "HDFS"])
    ap.add_argument("--experiments", action="store_true")
    ap.add_argument("--features", default=None, help="feature set name (default: best from --experiments, "
                                                     "else 'ids + semantic + context')")
    a = ap.parse_args()
    if a.experiments:
        res = experiments(a.dataset)
        best = res.sort_values("hybrid_test_f1", ascending=False).iloc[0]
        print(f"\nbest on test: {best['features']}  (pick by val_f1 for an unbiased choice: "
              f"{res.sort_values('val_f1', ascending=False).iloc[0]['features']})")
        return
    path, report = train_and_save(a.dataset, a.features or "ids + semantic + context")
    print(json.dumps(report, indent=1, default=str))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
