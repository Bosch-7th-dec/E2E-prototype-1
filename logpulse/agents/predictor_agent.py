"""Predictor agent: "things look normal now - will a failure start within the next H minutes?"

Per 1-minute window (finer than the Detector's, so a warning can land before the failure) it builds:
  volume     log lines, log errors, error ratio, minutes of silence before the window
  trend      errors over the last 5 / 15 / 60 min, error z-score vs the previous 6 h
  novelty    templates appearing for the first time (vs everything seen before, training included)
  precursors ~100 feature templates (chosen on the training split): count now + "seen in the last 15 min"
and an XGBoost model gives P(failure starts within H). Windows already inside a failure are not predicted
(that is "ongoing", not a forecast) and were never trained on.

Modes
  trained   bundle from `python -m logpulse.train_predictor` (BGL): honest model, scored on a held-out test split
  online    no bundle (e.g. an uploaded log): same features, target = labels if the log has them, else the
            Detector's alerts; fitted on the windows after the Detector's training period
  heuristic too few failures to learn from: risk = error z-score squashed to 0..1 (labelled as such)
Session logs (HDFS) have no shared future to forecast: their risk is the Detector's per-session score.
"""
import numpy as np
import pandas as pd

from .base import Agent
from .detector_agent import WARN_PLUS, events_frame, major_level

LEVEL_ORDER = {"TRACE": 0, "DEBUG": 1, "INFO": 2, "WARN": 3, "ERROR": 4, "FATAL": 5}


# ---------------- features (shared by training and runtime) ----------------
def lines_frame(ts, tid, is_err, label=None):
    df = pd.DataFrame({"ts": pd.to_datetime(ts), "tid": tid, "err": np.asarray(is_err, bool)})
    df["label"] = np.nan if label is None else np.asarray(label, float)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def window_stats(df, window):
    win = df["ts"].dt.floor(window)
    g = df.groupby(win)
    st = pd.DataFrame({"n_lines": g.size(), "n_err": g["err"].sum()})
    st["label"] = g["label"].max()
    st.index.name = "win"
    return st, win


def build_features(df, win, st, feat_tpl, known=()):
    idx = st.index
    nl, ne = st["n_lines"].astype(float), st["n_err"].astype(float)
    cols = {"log_lines": np.log1p(nl), "log_err": np.log1p(ne), "err_ratio": ne / nl}
    gap = idx.to_series().diff().dt.total_seconds().div(60).fillna(0)
    cols["gap_min"] = np.log1p(gap)
    for span in ("5min", "15min", "60min"):
        cols[f"err_{span}"] = np.log1p(ne.rolling(span).sum())
    mu, sd = ne.rolling("6h").mean().shift(1), ne.rolling("6h").std().shift(1)
    cols["err_z"] = ((ne - mu) / (sd.fillna(0) + 1)).fillna(0)
    cols["err_6h"] = np.log1p(ne.rolling("6h").sum())
    last_err = pd.Series(np.where(ne > 0, idx.values, np.datetime64("NaT")), index=idx).ffill().shift(1)
    since = ((idx.to_series() - last_err).dt.total_seconds() / 60).fillna(1440).clip(upper=1440)
    cols["min_since_err"] = np.log1p(since)
    first = pd.Series(win.to_numpy(), index=df.index).groupby(df["tid"].to_numpy()).min()
    if len(known):
        first = first[~first.index.isin(set(known))]
    n_new = first.value_counts().reindex(idx, fill_value=0).astype(float)
    cols["new_tpl"] = np.log1p(n_new)
    cols["new_tpl_60min"] = np.log1p(n_new.rolling("60min").sum())
    cols["new_tpl_6h"] = np.log1p(n_new.rolling("6h").sum())
    m = df["tid"].isin(set(feat_tpl)).to_numpy()
    c = df.loc[m].groupby([win[m], df.loc[m, "tid"]]).size().unstack(fill_value=0)
    c = c.reindex(index=idx, columns=list(feat_tpl), fill_value=0).astype(float)
    recent = (c > 0).astype(float).rolling("15min").max()
    X = pd.DataFrame(cols, index=idx)
    now = np.log1p(c)
    now.columns = [f"E{t}" for t in feat_tpl]
    recent.columns = [f"E{t}_15m" for t in feat_tpl]
    return pd.concat([X, now, recent], axis=1).fillna(0)


def make_target(st, horizon):
    """y = a labelled window starts in (t, t + horizon]; tte = minutes to the next labelled window."""
    lab = st["label"].fillna(0).to_numpy() > 0
    starts = st.index.values
    lab_t = starts[lab]
    k = np.searchsorted(lab_t, starts, side="right")
    tte = np.full(len(starts), np.inf)
    ok = k < len(lab_t)
    tte[ok] = (lab_t[k[ok]] - starts[ok]) / np.timedelta64(1, "m")
    return tte <= pd.Timedelta(horizon).total_seconds() / 60, tte, lab


def choose_templates(df, win, st, y, rows, levels, n_lift=80, n_freq=20, min_df=5):
    """Feature templates from the windows `rows` only: top n_lift by presence lift before failures + the n_freq
    most frequent WARN+ ones."""
    wins = st.index[rows]
    m = win.isin(set(wins)).to_numpy()
    pres = pd.DataFrame({"win": win[m].to_numpy(), "tid": df.loc[m, "tid"].to_numpy()}).drop_duplicates()
    pres["y"] = pd.Series(y, index=st.index).reindex(pres["win"]).to_numpy()
    agg = pres.groupby("tid")["y"].agg(["size", "mean"])
    agg = agg[agg["size"] >= min_df]
    base = max(float(np.mean(y[rows])), 1e-6)
    agg["score"] = (agg["mean"] / base) * np.log1p(agg["size"])
    lifted = [t for t in agg[agg["mean"] > base].sort_values("score", ascending=False).index[:n_lift]]
    warn = agg[[levels.get(t, "INFO") in WARN_PLUS for t in agg.index]].sort_values("size", ascending=False)
    chosen = lifted + [t for t in warn.index if t not in lifted][:n_freq]
    return chosen


def episodes(st, lab, gap="30min"):
    """Failure episodes = runs of labelled windows separated by more than `gap`."""
    t = st.index[lab]
    out, s, e = [], None, None
    for x in t:
        if s is not None and x - e > pd.Timedelta(gap):
            out.append((s, e))
            s = None
        if s is None:
            s = x
        e = x
    if s is not None:
        out.append((s, e))
    return out


def warning_runs(starts, warn, gap="5min"):
    out, s, e = [], None, None
    for t in starts[warn]:
        if s is not None and t - e > pd.Timedelta(gap):
            out.append((s, e))
            s = None
        if s is None:
            s = t
        e = t
    if s is not None:
        out.append((s, e))
    return out


def evaluate(st, warn, y, lab, horizon, normal):
    """Window P/R/F1 on currently-normal windows, episode lead time, false warning runs per hour."""
    from ..eval.metrics import prf
    H = pd.Timedelta(horizon)
    res = prf(y[normal], warn[normal])
    eps = episodes(st, lab)
    starts = st.index
    wn = warn & normal
    leads = []
    for s, _ in eps:
        before = starts[wn & (starts >= s - H) & (starts < s)]
        leads.append((s - before.min()).total_seconds() / 60 if len(before) else 0.0)
    leads = np.array(leads)
    lab_t = starts[lab]
    runs = warning_runs(starts, wn)
    false = sum(1 for a, b in runs if not ((lab_t > a) & (lab_t <= b + H)).any())
    hours = max((starts.max() - starts.min()).total_seconds() / 3600, 1e-9)
    res.update({"episodes": len(eps), "warned_ahead": int((leads >= 1).sum()),
                "share_warned_ahead": round(float((leads >= 1).mean()), 3) if len(leads) else None,
                "median_lead_min_when_warned": round(float(np.median(leads[leads >= 1])), 1) if (leads >= 1).any() else None,
                "warning_runs": len(runs), "false_warning_runs": false,
                "false_warnings_per_hour": round(false / hours, 3), "hours": round(hours, 1)})
    return res


def eta_bins(prob, tte, warn, threshold, horizon="30min"):
    """Median minutes-to-failure per probability bin, from warned windows followed by a failure within the horizon."""
    ok = warn & (tte <= pd.Timedelta(horizon).total_seconds() / 60)
    if ok.sum() < 3:
        return [threshold, 1.0 + 1e-9], [round(float(np.median(tte[ok])), 1) if ok.any() else None]
    edges = np.unique(np.quantile(prob[ok], [0, 1 / 3, 2 / 3, 1]))
    edges[0], edges[-1] = threshold, 1.0 + 1e-9
    med = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = ok & (prob >= a) & (prob < b)
        med.append(round(float(np.median(tte[sel])), 1) if sel.any() else round(float(np.median(tte[ok])), 1))
    return [float(e) for e in edges], med


def low_alarm_threshold(st, prob, y, lab, horizon, max_per_hour=0.1, default=None):
    """Threshold that warns the most episodes ahead while keeping false warning runs <= max_per_hour (validation)."""
    best = (default, -1.0)
    for t in np.unique(np.quantile(prob, np.linspace(0.5, 0.9995, 80))):
        r = evaluate(st, prob >= t, y, lab, horizon, ~lab)
        if r["false_warnings_per_hour"] <= max_per_hour and (r["share_warned_ahead"] or 0) > best[1]:
            best = (float(t), r["share_warned_ahead"] or 0)
    return best[0]


def eta_for(p, edges, med):
    for a, b, m in zip(edges[:-1], edges[1:], med):
        if a <= p < b:
            return m
    return med[-1] if med else None


# ---------------- agent ----------------
def _drv(pairs):
    """[(text, template key or None)] -> {"drivers": texts, "driver_tids": template keys}."""
    return {"drivers": [t for t, _ in pairs], "driver_tids": [k for _, k in pairs if k]}


FRIENDLY = {"log_lines": "log volume", "log_err": "errors in this minute", "err_ratio": "share of error lines",
            "gap_min": "silence before this minute", "err_5min": "errors in the last 5 min",
            "err_15min": "errors in the last 15 min", "err_60min": "errors in the last hour",
            "err_z": "error rate above its 6-h baseline", "new_tpl": "never-seen patterns",
            "new_tpl_60min": "never-seen patterns in the last hour", "err_6h": "errors in the last 6 h",
            "min_since_err": "time since the last error", "new_tpl_6h": "never-seen patterns in the last 6 h"}


class PredictorAgent(Agent):
    name = "predictor"

    def __init__(self, model=None, window="1min", horizon="30min", min_pos=5):
        self.bundle = None
        if model is not None:
            import joblib
            self.bundle = joblib.load(model) if isinstance(model, str) else model
            window, horizon = self.bundle["window"], self.bundle["horizon"]
        self.window, self.horizon, self.min_pos = window, horizon, min_pos

    def name_of(self, f, source, catalogue, trained):
        if f in FRIENDLY:
            return FRIENDLY[f]
        if f.startswith("E"):
            raw, recent = (f[1:-4], True) if f.endswith("_15m") else (f[1:], False)
            key = f"{source}:{raw}" if trained else raw
            txt = catalogue.get(key, {}).get("template", raw)[:70]
            return f'"{txt}"' + (" in the last 15 min" if recent else " now")
        return f

    def drivers(self, model, X_row, names, source, catalogue, trained, k=3):
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(X_row.reshape(1, -1)), pred_contribs=True)[0][:-1]
        out = []
        for i in np.argsort(-contrib)[:k]:
            if contrib[i] <= 0:
                break
            f = names[i]
            key = None
            if f.startswith("E") and f not in FRIENDLY:
                raw = f[1:-4] if f.endswith("_15m") else f[1:]
                key = f"{source}:{raw}" if trained else raw
            out.append((self.name_of(f, source, catalogue, trained), key))
        return out

    # ----- fitting on the log itself (no bundle) -----
    def fit_online(self, df, win, st, levels, w_det):
        from ..train import best_threshold, fit_xgb
        if st["label"].notna().any() and (st["label"] > 0).any():
            target_src = "labels"
        else:
            target_src = "detector alerts"
            st["label"] = 0.0
            if w_det is not None and len(w_det) and "alert" in w_det:
                for _, r in w_det[w_det["alert"].astype(bool)].iterrows():
                    st.loc[(st.index >= r["start"].floor(self.window)) & (st.index <= r["end"]), "label"] = 1.0
        y, tte, lab = make_target(st, self.horizon)
        after = np.ones(len(st), bool)
        if w_det is not None and len(w_det) and "is_train" in w_det and w_det["is_train"].any():
            after = st.index > w_det.loc[w_det["is_train"].astype(bool), "end"].max()
        cand = np.where(after)[0]
        n = len(cand)
        fit_rows, val_rows = cand[: int(n * 0.6)], cand[int(n * 0.6): int(n * 0.8)]
        fit_rows, val_rows = fit_rows[~lab[fit_rows]], val_rows[~lab[val_rows]]
        if y[fit_rows].sum() < self.min_pos or y[val_rows].sum() < 1:
            return None, target_src
        feat = choose_templates(df, win, st, y, fit_rows, levels)
        X = build_features(df, win, st, feat)
        model = fit_xgb(X.to_numpy(), y, fit_rows, val_rows)
        p_val = model.predict_proba(X.to_numpy()[val_rows])[:, 1]
        thr = float(best_threshold(p_val, y[val_rows]))
        edges, med = eta_bins(p_val, tte[val_rows], p_val >= thr, thr, self.horizon)
        return {"model": model, "threshold": thr, "threshold_high": None, "feat_tpl": feat, "known": [], "feature_names": list(X.columns),
                "eta_edges": edges, "eta_med": med, "window": self.window, "horizon": self.horizon,
                "test_from": st.index[cand[int(n * 0.8)]] if n else None}, target_src

    # ----- main -----
    def run(self, state):
        if state.get("mode") == "session":
            return self.session_risk(state)
        events, catalogue = state["events"], state["templates"]
        ev = events_frame(events)
        source = ev["source"].value_counts().idxmax()
        ev = ev[ev["source"] == source]
        trained = self.bundle is not None and self.bundle["dataset"] == source
        tid = ev["template_id"].map(lambda t: int(str(t).rsplit(":", 1)[1])) if trained else ev["template_id"]
        df = lines_frame(ev["ts"], tid.to_numpy(), ev["is_err"].to_numpy(), ev["label"].to_numpy())
        df["row"] = ev["row"].to_numpy()[np.argsort(ev["ts"].to_numpy(), kind="stable")]
        st, win = window_stats(df, self.window)
        w_det = state.get("windows")
        if w_det is not None and len(w_det) and "source" in w_det:
            w_det = w_det[w_det["source"] == source]
        levels = {}
        for k, c in catalogue.items():
            key = int(str(k).rsplit(":", 1)[1]) if trained and k.startswith(f"{source}:") else k
            levels[key] = major_level(c)

        if trained:
            b, kind = self.bundle, "trained"
        else:
            b, target_src = self.fit_online(df, win, st.copy(), levels, w_det)
            kind = f"online (target: {target_src})" if b else "heuristic"
        if b:
            X = build_features(df, win, st, b["feat_tpl"], b.get("known", ()))
            X = X.reindex(columns=b["feature_names"], fill_value=0)
            prob = b["model"].predict_proba(X.to_numpy())[:, 1]
            thr = b["threshold"]
        else:
            X = build_features(df, win, st, [])
            prob = 1 / (1 + np.exp(-(X["err_z"].to_numpy() - 3)))
            thr = 0.5
        # windows inside a detected incident are "ongoing", not predictions
        ongoing = np.zeros(len(st), bool)
        for inc in state.get("incidents", []):
            if inc.get("source", source) == source:
                ongoing |= (st.index >= pd.Timestamp(inc["start"]).floor(self.window)) & (st.index <= pd.Timestamp(inc["end"]))
        warn = (prob >= thr) & ~ongoing
        eta = np.array([eta_for(p, b["eta_edges"], b["eta_med"]) if b and w else np.nan for p, w in zip(prob, warn)],
                       dtype=float)
        rw = pd.DataFrame({"start": st.index, "risk_prob": prob, "warn": warn, "ongoing": ongoing, "eta_min": eta,
                           "n_err": st["n_err"].to_numpy()})
        state["risk_windows"] = rw
        Xn = X.to_numpy() if b else None
        names = list(X.columns)

        def why(i):
            if b is None:
                return [("error rate above its 6-h baseline", None)] if X["err_z"].iat[i] > 3 else []
            return self.drivers(b["model"], Xn[i], names, source, catalogue, trained)

        H = pd.Timedelta(self.horizon)
        for inc in state.get("incidents", []):
            if inc.get("source", source) != source:
                continue
            s = pd.Timestamp(inc["start"])
            before = np.where(warn & (st.index >= s - H) & (st.index < s.floor(self.window)))[0]
            if len(before):
                i = before[0]
                inc["prediction"] = {"warned": True, "first_warning_at": str(st.index[i]),
                                     "lead_min": round((s - st.index[i]).total_seconds() / 60, 1),
                                     "prob": round(float(prob[before].max()), 3),
                                     "confident": bool(prob[before].max() >= ((b or {}).get("threshold_high") or 1.1)),
                                     "eta_min": None if np.isnan(eta[i]) else float(eta[i]),
                                     **_drv(why(i))}
            else:
                inc["prediction"] = {"warned": False, "lead_min": 0.0,
                                     "prob": round(float(prob[max(0, np.searchsorted(st.index, s) - 1)]), 3)}
        i = len(st) - 1
        p = float(prob[i])
        hi = (b or {}).get("threshold_high") or max(0.7, thr)
        level = "ONGOING" if ongoing[i] else "HIGH" if warn[i] and p >= hi else "MEDIUM" if warn[i] else "LOW"
        state["risk"] = {"at": str(st.index[i]), "level": level, "prob": round(p, 3), "threshold": round(thr, 3),
                         "horizon_min": H.total_seconds() / 60, "eta_min": None if np.isnan(eta[i]) else float(eta[i]),
                         **_drv(why(i) if warn[i] or ongoing[i] else []), "kind": kind, "source": source,
                         "path": self.path_ahead(state.get("causal_graph"), df, st, i, trained, source),
                         "warnings": int(warn.sum()), "windows": len(st)}
        state["predictor"] = {"kind": kind, "threshold": thr, "window": self.window, "horizon": self.horizon,
                              "metrics": (self.bundle or {}).get("metrics")}
        return state

    def path_ahead(self, G, df, st, i, trained, source):
        """Correlator edges from signals active in the last 15 min to FATAL patterns not yet seen: what may follow."""
        if G is None or not G.number_of_edges():
            return []
        t = st.index[i]
        recent = df[(df["ts"] >= t - pd.Timedelta("15min")) & (df["ts"] <= t + pd.Timedelta(self.window))]
        active = {f"{source}:{x}" if trained else x for x in recent["tid"].unique()}
        out = []
        for a in active & set(G.nodes):
            for b_ in G.successors(a):
                if G.nodes[b_].get("level") == "FATAL" and b_ not in active:
                    d = G.edges[a, b_]
                    out.append({"from": G.nodes[a]["label"], "to": G.nodes[b_]["label"], "lift": d.get("lift"),
                                "lag_s": d.get("lag_s"), "label": d.get("label")})
        return sorted(out, key=lambda e: -(e["lift"] or 0))[:3]

    def session_risk(self, state):
        inc = state.get("incidents", [])
        w = state.get("windows")
        top = max(inc, key=lambda i: i.get("peak_score", 0)) if inc else None
        state["risk"] = {"level": top["severity"] if top else "LOW", "kind": "session (detector score)",
                         "prob": None, "eta_min": None, "drivers": [], "path": [],
                         "at_risk_sessions": len(inc), "sessions": int(len(w)) if w is not None else 0}
        for i in inc:
            i["prediction"] = {"warned": False, "lead_min": 0.0, "note": "session logs: scored when the session ends"}
        state["predictor"] = {"kind": "session", "metrics": None}
        return state
