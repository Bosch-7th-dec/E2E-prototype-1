"""Train the Predictor ("failure starts within the next H minutes?") on a preprocessed time-mode dataset.

    python -m logpulse.train_predictor --dataset BGL                    # 1-min windows, 30-min horizon
    python -m logpulse.train_predictor --dataset BGL --horizon 60min

Time-ordered 60/20/20 split of the 1-minute windows. Feature templates come from the training split, the
probability threshold and the ETA bins from validation; test is scored once. Only windows that are not already
inside a failure are trained on and scored (forecasting "still failing" is trivial).
Baseline on the same test windows: "errors in the last 15 min above the training p99".
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from .agents.predictor_agent import (build_features, choose_templates, eta_bins, evaluate, lines_frame,
                                     low_alarm_threshold, make_target, window_stats)
from .features import templates_from_csv
from .schema import ERROR_LEVELS
from .train import best_threshold, fit_xgb, split

PRE = os.path.join("Dataset", "preprocessed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="BGL")
    ap.add_argument("--window", default="1min")
    ap.add_argument("--horizon", default="30min")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    meta = json.load(open(os.path.join(PRE, a.dataset, "meta.json")))
    assert meta["grouping"] == "time", "the Predictor forecasts time-mode logs (session logs: Detector score)"
    s = pd.read_parquet(os.path.join(PRE, a.dataset, "structured.parquet"),
                        columns=["ts", "template_id", "level", "label"])
    df = lines_frame(s["ts"], s["template_id"].to_numpy(), s["level"].isin(ERROR_LEVELS).to_numpy(),
                     s["label"].to_numpy())
    del s
    tpl = templates_from_csv(os.path.join(PRE, a.dataset, "templates.csv"))
    levels = tpl["level"].to_dict()
    st, win = window_stats(df, a.window)
    y, tte, lab = make_target(st, a.horizon)
    tr, va, te = split(len(st))
    normal = ~lab
    fit_rows, val_rows, test_rows = tr[normal[tr]], va[normal[va]], te[normal[te]]
    print(f"{len(df):,} lines -> {len(st):,} windows of {a.window}; failure windows {lab.sum():,}; "
          f"positives (failure within {a.horizon}, currently normal): train {y[fit_rows].sum()}, "
          f"val {y[val_rows].sum()}, test {y[test_rows].sum()}  [{time.time() - t0:.0f}s]")

    feat = choose_templates(df, win, st, y, fit_rows, levels)
    assert set(feat) <= set(df.loc[win.isin(set(st.index[tr])).to_numpy(), "tid"].unique()), "feature leak"
    known = sorted(df.loc[win.isin(set(st.index[np.concatenate([tr, va])])).to_numpy(), "tid"].unique().tolist())
    X = build_features(df, win, st, feat)
    Xn = X.to_numpy()
    print(f"{X.shape[1]} features ({len(feat)} templates)  [{time.time() - t0:.0f}s]")

    model = fit_xgb(Xn, y, fit_rows, val_rows)
    p_val = model.predict_proba(Xn[val_rows])[:, 1]
    thr = float(best_threshold(p_val, y[val_rows]))
    prob = model.predict_proba(Xn)[:, 1]
    vs = slice(va[0], va[-1] + 1)
    thr_hi = low_alarm_threshold(st.iloc[vs], prob[vs], y[vs], lab[vs], a.horizon, max_per_hour=0.1, default=thr)
    edges, med = eta_bins(p_val, tte[val_rows], p_val >= thr, thr, a.horizon)

    def scored(rows, warn_all):
        sub = st.iloc[rows[0]: rows[-1] + 1]
        sl = slice(rows[0], rows[-1] + 1)
        return evaluate(sub, warn_all[sl], y[sl], lab[sl], a.horizon, ~lab[sl])

    res = {"val": scored(va, prob >= thr), "test": scored(te, prob >= thr),
           "test_low_alarm": scored(te, prob >= thr_hi)}
    e15 = X["err_15min"].to_numpy()
    base_thr = float(best_threshold(e15[val_rows], y[val_rows]))  # tuned on validation, like the model
    res["test_baseline_errors_15min"] = scored(te, e15 >= base_thr)
    res["threshold"], res["threshold_low_alarm"] = thr, thr_hi
    res["eta_edges"], res["eta_median_min"] = edges, med

    import xgboost as xgb
    gain = model.get_booster().get_score(importance_type="gain")
    names = list(X.columns)
    top = sorted(gain.items(), key=lambda kv: -kv[1])[:10]
    res["top_features"] = []
    for k, v in top:
        n = names[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k
        if n.startswith("E"):
            t = int(n[1:-4] if n.endswith("_15m") else n[1:])
            n = f'{n}: {tpl["template"].get(t, "?")[:60]}'
        res["top_features"].append((n, round(float(v), 1)))

    keys = ["precision", "recall", "f1", "episodes", "warned_ahead", "share_warned_ahead",
            "median_lead_min_when_warned", "false_warnings_per_hour"]
    print(pd.DataFrame({k: {c: v.get(c) for c in keys} for k, v in res.items() if isinstance(v, dict)}).T.to_string())
    print("thresholds:", round(thr, 3), "(balanced)", round(thr_hi, 3), "(low alarm)  ETA bins:", edges, med)
    print("top features:", *[f"  {n} ({g})" for n, g in res["top_features"]], sep="\n")
    out = a.out or os.path.join("models", f"{a.dataset}_predictor.joblib")
    joblib.dump({"dataset": a.dataset, "window": a.window, "horizon": a.horizon, "model": model, "threshold": thr,
                 "threshold_high": thr_hi, "feat_tpl": feat, "known": known, "feature_names": names, "eta_edges": edges, "eta_med": med,
                 "drain3_state_dir": os.path.join(PRE, a.dataset), "metrics": res,
                 "test_from": str(st.index[te[0]])}, out)
    print(f"saved {out}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
