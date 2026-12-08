"""Model benchmark on the preprocessed datasets, with an honest split.

    python -m logpulse.eval.model_bench --dataset HDFS
    python -m logpulse.eval.model_bench --dataset BGL

Rows (windows / sessions) are sorted by time and split 60 / 20 / 20 into train / validation / test.
Every threshold is chosen on validation; test is scored once. Train F1 is shown next to test F1:
a big gap = overfitting.

Models
  iforest      unsupervised   Isolation Forest on log pattern counts (labels unused for fitting)
  rare/inv     unsupervised   rare pattern (template in < q of train rows) [+ count-invariant violation]
  pca          semi-sup.      PCA fitted on normal train rows; score = residual (SPE)   [classic log baseline]
  xgboost      supervised     gradient boosting on pattern counts, learns from labelled past failures
  sequence     semi-sup.      HDFS only: next-pattern model (DeepLog-style n-gram, top-g) on normal sessions
"""
import argparse
import os
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .metrics import prf

PRE = os.path.join("Dataset", "preprocessed")


def load(name):
    m = pd.read_parquet(os.path.join(PRE, name, "event_matrix.parquet")).sort_values("start").reset_index(drop=True)
    y = (m["label"].fillna(0) > 0).to_numpy()
    ecols = [c for c in m.columns if c.startswith("E")]
    X = np.log1p(m[ecols + ["n_lines", "n_err", "n_new"]].to_numpy(dtype=float))
    return m, X, y


def split(n, a=0.6, b=0.8):
    i, j = int(n * a), int(n * b)
    return np.arange(0, i), np.arange(i, j), np.arange(j, n)


def best_threshold(score, y):
    """Threshold that maximises F1 (used on validation only)."""
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 400)))
    best = (-1, cands[-1])
    for t in cands:
        f = prf(y, score >= t)["f1"]
        if f > best[0]:
            best = (f, t)
    return best[1]


def evaluate(name, score, y, tr, va, te, t_fit=None):
    thr = best_threshold(score[va], y[va])
    test = prf(y[te], score[te] >= thr)
    return {"model": name, "train_f1": prf(y[tr], score[tr] >= thr)["f1"],
            "val_f1": prf(y[va], score[va] >= thr)["f1"],
            "test_precision": test["precision"], "test_recall": test["recall"], "test_f1": test["f1"],
            "fit_s": t_fit}


# ---------------- models ----------------
def m_iforest(X, y, tr):
    sc = StandardScaler().fit(X[tr])
    model = IsolationForest(n_estimators=300, random_state=42).fit(sc.transform(X[tr]))
    return -model.score_samples(sc.transform(X))


def m_pca(X, y, tr, var=0.95):
    normal = tr[~y[tr]]
    sc = StandardScaler().fit(X[normal])
    Z = sc.transform(X)
    p = PCA(n_components=var, svd_solver="full", random_state=42).fit(Z[normal])
    recon = p.inverse_transform(p.transform(Z))
    return ((Z - recon) ** 2).sum(axis=1)


def m_xgboost(X, y, tr, va):
    from xgboost import XGBClassifier
    pos = max(int(y[tr].sum()), 1)
    model = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=(len(tr) - pos) / pos,
                          eval_metric="aucpr", early_stopping_rounds=30, random_state=42, n_jobs=-1)
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return model.predict_proba(X)[:, 1], model


def m_sequence(name, sessions_order, tr_mask, h=3, g=9):
    """DeepLog-style: from normal training sessions learn which patterns follow each length-h history.
    Score of a session = share of steps whose next pattern is not in the top-g successors (unseen = miss)."""
    tr_ = pd.read_parquet(os.path.join(PRE, name, "event_traces.parquet"))
    tr_ = tr_.set_index("session").loc[sessions_order]
    seqs = [list(map(int, t.split())) for t in tr_["trace"]]
    labels = (tr_["label"].fillna(0) > 0).to_numpy()
    nxt = defaultdict(Counter)
    for s, use in zip(seqs, tr_mask & ~labels):
        if use:
            pad = [-1] * h + s
            for i in range(h, len(pad)):
                nxt[tuple(pad[i - h:i])][pad[i]] += 1
    top = {k: {t for t, _ in c.most_common(g)} for k, c in nxt.items()}
    score = np.empty(len(seqs))
    for n, s in enumerate(seqs):
        pad = [-1] * h + s
        miss = sum(1 for i in range(h, len(pad)) if pad[i] not in top.get(tuple(pad[i - h:i]), ()))
        score[n] = miss + miss / max(len(s), 1)  # count first, share breaks ties
    return score


def hybrid(m, y, s_xgb, tr, va, te, name, levels=("ERROR", "FATAL"), ks=(1, 3, 10, 50)):
    """xgboost OR 'a never-seen ERROR/FATAL pattern repeats >= k times'.

    xgboost only knows failure types it was trained on; the rule catches new ones (concept drift).
    k is chosen on validation (unseen = vs train); for test, unseen = vs train + validation.
    """
    tpl = pd.read_csv(os.path.join(PRE, name, "templates.csv")).set_index("template_id")
    ecols = [c for c in m.columns if c.startswith("E")]
    E = m[ecols].to_numpy()
    lvl = np.array([tpl["worst_level"].get(int(c[1:]), "INFO") for c in ecols])
    risky = np.isin(lvl, levels)
    thr = best_threshold(s_xgb[va], y[va])
    unseen_val = E[:, ~(E[tr].sum(0) > 0) & risky].sum(1)
    unseen_test = E[:, ~(E[np.r_[tr, va]].sum(0) > 0) & risky].sum(1)
    k = max(ks, key=lambda k: prf(y[va], (s_xgb[va] >= thr) | (unseen_val[va] >= k))["f1"])
    flag_tr = s_xgb[tr] >= thr
    flag_va = (s_xgb[va] >= thr) | (unseen_val[va] >= k)
    flag_te = (s_xgb[te] >= thr) | (unseen_test[te] >= k)
    test = prf(y[te], flag_te)
    return {"model": f"xgboost + new ERROR/FATAL pattern >= {k} (k from val)", "train_f1": prf(y[tr], flag_tr)["f1"],
            "val_f1": prf(y[va], flag_va)["f1"], "test_precision": test["precision"], "test_recall": test["recall"],
            "test_f1": test["f1"], "fit_s": None}


LEVEL_SETS = {"any": None, "WARN+": ("WARN", "ERROR", "FATAL"), "ERR+": ("ERROR", "FATAL"), "FATAL": ("FATAL",)}


def mine_invariants(E, tr, conf=0.97, min_df=0.01, ratios=((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2))):
    """Same rule as DetectorAgent.mine_invariants: ka*c_a == kb*c_b in >= conf of train rows where a or b occurs."""
    C = E[tr]
    dfreq = (C > 0).mean(0)
    active = np.where(dfreq >= min_df)[0]
    active = active[np.argsort(-dfreq[active])][:60]
    inv = []
    for x, a in enumerate(active):
        for b in active[x + 1:]:
            A, B = C[:, a], C[:, b]
            sup = (A > 0) | (B > 0)
            if sup.mean() < 0.05:
                continue
            for ka, kb in ratios:
                if (ka * A[sup] == kb * B[sup]).mean() >= conf:
                    inv.append((a, b, ka, kb))
                    break
    return inv


def unsupervised_rules(m, y, tr, va, te, name):
    """Rare pattern (template in < q of train rows, at chosen levels) [+ invariant violation]. Labels are never used
    to fit; q, level set and the invariant switch are chosen on validation, test is scored once."""
    from ..features import templates_from_csv
    tpl = templates_from_csv(os.path.join(PRE, name, "templates.csv"))
    ecols = [c for c in m.columns if c.startswith("E")]
    E = m[ecols].to_numpy()
    lvl = np.array([tpl["level"].get(int(c[1:]), "INFO") for c in ecols])
    dfreq = (E[tr] > 0).mean(0)
    inv = mine_invariants(E, tr)
    V = np.zeros(len(y), bool)
    for a, b, ka, kb in inv:
        V |= ka * E[:, a] != kb * E[:, b]
    rows = []
    for use_inv in ((False, True) if inv else (False,)):
        best = None
        for q in (0.005, 0.01, 0.02):
            for lname, lv in LEVEL_SETS.items():
                keep = np.ones(len(ecols), bool) if lv is None else np.isin(lvl, lv)
                flag = ((E > 0) & (dfreq < q) & keep).any(1) | (V if use_inv else False)
                f = prf(y[va], flag[va])["f1"]
                if best is None or f > best[0]:
                    best = (f, q, lname, flag)
        _, q, lname, flag = best
        test = prf(y[te], flag[te])
        rows.append({"model": f"{'invariants + ' if use_inv else ''}rare pattern (unsup.; q={q}, {lname}; val-chosen)",
                     "train_f1": prf(y[tr], flag[tr])["f1"], "val_f1": prf(y[va], flag[va])["f1"],
                     "test_precision": test["precision"], "test_recall": test["recall"], "test_f1": test["f1"],
                     "fit_s": None})
    print(f"{len(inv)} count invariants mined from train rows")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="HDFS", choices=["HDFS", "BGL", "OpenStack"])
    a = ap.parse_args()
    m, X, y = load(a.dataset)
    tr, va, te = split(len(y))
    print(f"{a.dataset}: {len(y):,} rows x {X.shape[1]} features; anomalous: train {y[tr].mean():.1%}, "
          f"val {y[va].mean():.1%}, test {y[te].mean():.1%}  (time-ordered 60/20/20 split)\n")
    rows = []
    t = time.time(); s = m_iforest(X, y, tr); rows.append(evaluate("iforest (unsupervised)", s, y, tr, va, te, round(time.time() - t, 1)))
    rows += unsupervised_rules(m, y, tr, va, te, a.dataset)
    t = time.time(); s = m_pca(X, y, tr); rows.append(evaluate("pca (normal-only train)", s, y, tr, va, te, round(time.time() - t, 1)))
    t = time.time(); s, model = m_xgboost(X, y, tr, va); rows.append(evaluate("xgboost (supervised)", s, y, tr, va, te, round(time.time() - t, 1)))
    rows.append(hybrid(m, y, s_xgb := s, tr, va, te, a.dataset))
    if a.dataset in ("HDFS", "OpenStack") and "session" in m:
        mask = np.zeros(len(y), bool); mask[tr] = True
        t = time.time(); s = m_sequence(a.dataset, m["session"].to_numpy(), mask)
        rows.append(evaluate("sequence n-gram (normal-only)", s, y, tr, va, te, round(time.time() - t, 1)))
    print(pd.DataFrame(rows).set_index("model").to_string())
    ecols = [c for c in m.columns if c.startswith("E")] + ["n_lines", "n_err", "n_new"]
    imp = pd.Series(model.feature_importances_, index=ecols).sort_values(ascending=False).head(8)
    tpl = pd.read_csv(os.path.join(PRE, a.dataset, "templates.csv")).set_index("template_id")["template"]
    print("\nxgboost: patterns that matter most")
    for col, v in imp.items():
        text = tpl.get(int(col[1:]), "") if col[0] == "E" and col[1:].isdigit() else col
        print(f"  {v:.3f}  {col:8} {str(text)[:90]}")


if __name__ == "__main__":
    main()
