"""Detector agent: windows of parsed events -> anomalies with a reason.

Three signals per window:
  1. Isolation Forest on the pattern mix (template counts, TF-IDF weighted + volume/error stats)
  2. Error-rate trend: error count jumps above its EWMA baseline AND is rising (early warning)
  3. New-pattern rule: a template never seen during training appears, at WARN+ or with a risky tag

Severity = how many signals agree (1 LOW, 2 MEDIUM, 3 HIGH). Consecutive flagged windows are
merged into incidents, and each incident carries a rule-based reason + evidence lines.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .base import Agent

ERROR_LEVELS = ("ERROR", "FATAL")
WARN_PLUS = ("WARN", "ERROR", "FATAL")
RISKY_TAGS = {"memory", "disk", "power", "thermal", "kernel"}
SEVERITY = {1: "LOW", 2: "MEDIUM", 3: "HIGH"}


def events_frame(events):
    df = pd.DataFrame({
        "ts": pd.to_datetime([e["ts"] for e in events]),
        "source": [e["source"] for e in events],
        "host": [e["host"] for e in events],
        "level": [e["level"] for e in events],
        "template_id": [e["template_id"] for e in events],
        "is_new": [bool(e.get("is_new")) for e in events],
        "label": [e["label"] if e["label"] is not None else np.nan for e in events],
        "session": [e["session"] for e in events],
    })
    df["is_err"] = df["level"].isin(ERROR_LEVELS)
    df["row"] = np.arange(len(df))  # index back into the events list (evidence)
    return df


def _rolling_slope(x, n):
    """Least-squares slope of the last n points at every position (0 until n points exist)."""
    if len(x) < n:
        return np.zeros(len(x))
    t = np.arange(n) - (n - 1) / 2
    w = t / (t ** 2).sum()
    s = np.convolve(x, w[::-1], mode="valid")
    return np.concatenate([np.zeros(n - 1), s])


class DetectorAgent(Agent):
    name = "detector"

    def __init__(self, mode="time", window="5min", top_k=50, train_frac=0.4, if_pct=97.0,
                 trend_z=3.0, trend_n=5, ewm_span=30, min_err=3, merge_gap=2,
                 clean_train=False, features="share", n_estimators=200, max_evidence=5, random_state=42,
                 model=None):
        """model: path to (or loaded) bundle from `python -m logpulse.train`. With a model the Detector runs in
        supervised mode: signals = trained model + never-seen ERROR/FATAL pattern rule + error trend."""
        self.bundle = None
        if model is not None:
            import joblib
            self.bundle = joblib.load(model) if isinstance(model, str) else model
            mode = self.bundle["mode"]
            window = self.bundle["window"] or window
        self.mode, self.window, self.features = mode, window, features
        self.top_k, self.train_frac, self.if_pct = top_k, train_frac, if_pct
        self.trend_z, self.trend_n, self.ewm_span, self.min_err = trend_z, trend_n, ewm_span, min_err
        self.merge_gap, self.clean_train = merge_gap, clean_train
        self.n_estimators, self.max_evidence, self.random_state = n_estimators, max_evidence, random_state

    # ---------- windowing ----------
    def assign_windows(self, df):
        if self.mode == "session":
            df = df[df["session"] != ""].copy()
            df["win"] = df["session"]
        else:
            df = df.copy()
            df["win"] = df["ts"].dt.floor(self.window)
        return df

    def window_table(self, df):
        g = df.groupby("win", sort=False)
        w = pd.DataFrame({
            "start": g["ts"].min(), "end": g["ts"].max(), "n_lines": g.size(),
            "n_err": g["is_err"].sum(), "n_unique": g["template_id"].nunique(),
        })
        if df["label"].notna().any():
            w["label"] = g["label"].max().fillna(0).astype(int)
        w["err_ratio"] = w["n_err"] / w["n_lines"]
        return w.sort_values("start")

    # ---------- signals ----------
    def isolation_forest(self, counts, w, train_idx):
        train_counts = counts.loc[train_idx]
        top = train_counts.sum().sort_values(ascending=False).index[: self.top_k]
        X = counts.reindex(columns=top, fill_value=0)
        X["__other"] = counts.sum(axis=1) - X.sum(axis=1)
        df_t = (X.loc[train_idx] > 0).sum()
        idf = np.log((1 + len(train_idx)) / (1 + df_t)) + 1
        if self.features == "share":  # pattern mix as a share of the window (volume handled below)
            X = X.div(w["n_lines"], axis=0) * idf
        else:
            X = np.log1p(X) * idf
        X["n_lines"] = np.log1p(w["n_lines"])
        X["n_err"] = np.log1p(w["n_err"])
        X["err_ratio"] = w["err_ratio"]
        X["n_unique"] = np.log1p(w["n_unique"])
        scaler = StandardScaler().fit(X.loc[train_idx])
        Z = scaler.transform(X)
        tr = X.index.get_indexer(train_idx)
        model = IsolationForest(n_estimators=self.n_estimators, random_state=self.random_state).fit(Z[tr])
        score = -model.score_samples(Z)
        thr = np.percentile(score[tr], self.if_pct)
        spread = score[tr].std() + 1e-9
        return pd.Series((score - thr) / spread, index=X.index), pd.Series(score > thr, index=X.index)

    def error_trend(self, w):
        x = np.log1p(w["n_err"].to_numpy(dtype=float))
        prev = pd.Series(x).shift(1)
        mu = prev.ewm(span=self.ewm_span, min_periods=3).mean().to_numpy()
        sd = prev.ewm(span=self.ewm_span, min_periods=3).std().to_numpy()
        z = np.nan_to_num((x - mu) / (np.nan_to_num(sd) + 0.25))
        slope = _rolling_slope(x, self.trend_n)
        flag = (z > self.trend_z) & (slope > 0) & (w["n_err"].to_numpy() >= self.min_err)
        return pd.Series(z, index=w.index), pd.Series(slope, index=w.index), pd.Series(flag, index=w.index)

    def new_patterns(self, df, w, train_period, train_used, catalogue):
        """Templates never seen in the windows the model learned from (`train_used`), found after the
        training period, at WARN+ or with a risky tag.

        Isolation Forest cannot see these: a template absent from training is a constant-zero feature there.
        """
        train_tpl = set(df.loc[df["win"].isin(train_used), "template_id"].unique())
        new = df[~df["win"].isin(train_period) & ~df["template_id"].isin(train_tpl)]
        risky = new["level"].isin(WARN_PLUS) | new["template_id"].map(
            lambda t: catalogue.get(t, {}).get("tag") in RISKY_TAGS)
        hits = new[risky].groupby("win")["template_id"].unique().apply(list)
        return pd.Series(w.index.isin(hits.index), index=w.index), hits

    # ---------- explanation ----------
    def baseline(self, counts, train_idx):
        tc = counts.loc[train_idx]
        return tc.mean(), tc.std(ddof=0)

    def explain(self, win, df_win, counts_row, mu, sd, catalogue, events, new_hits, row):
        nz = counts_row[counts_row > 0]
        m = mu.reindex(nz.index, fill_value=0.0)
        s = sd.reindex(nz.index, fill_value=0.0)
        z = (nz - m) / (s + 0.5)
        top = z[nz > m].sort_values(ascending=False).index[:3]
        patterns, evidence = [], []
        for tid in top:
            cat = catalogue.get(tid, {})
            lines = df_win[df_win["template_id"] == tid]
            host = lines["host"].mode().iat[0] if (lines["host"] != "").any() else ""
            base = float(m[tid])
            patterns.append({
                "template_id": tid, "template": cat.get("template", tid), "tag": cat.get("tag", "app"),
                "count": int(nz[tid]), "baseline": round(base, 2),
                "ratio": None if base == 0 else round(float(nz[tid]) / base, 1),
                "new": base == 0, "host": host,
            })
            ordered = lines.sort_values("is_err", ascending=False)["row"].to_numpy()
            evidence.extend(int(r) for r in ordered[:2])
        for tid in (new_hits.get(win, []) if new_hits is not None else []):
            if tid not in top and len(patterns) < 5:
                cat = catalogue.get(tid, {})
                patterns.append({"template_id": tid, "template": cat.get("template", tid),
                                 "tag": cat.get("tag", "app"), "count": int(counts_row.get(tid, 0)),
                                 "baseline": 0.0, "ratio": None, "new": True, "host": ""})
        evidence = evidence[: self.max_evidence]
        parts = []
        for p in patterns[:3]:
            how = "NEW pattern" if p["new"] else f'{p["ratio"]}x baseline' if p["ratio"] else f'{p["count"]} lines'
            where = f' on {p["host"]}' if p["host"] else ""
            parts.append(f'"{p["template"][:80]}" ({p["tag"]}) {how}{where}')
        if row.get("trend_flag"):
            parts.append(f'error count rising (z={row["trend_z"]:.1f}, {int(row["n_err"])} errors in window)')
        if not patterns:  # nothing rose: the anomaly is a drop or a silence (e.g. a service stopped logging)
            expected = float(mu.sum())
            parts.append(f'volume {int(row["n_lines"])} lines vs ~{expected:.0f} usual')
            missing = mu[(counts_row.reindex(mu.index, fill_value=0) == 0) & (mu >= 1)].sort_values(ascending=False)
            for tid in missing.index[:2]:
                parts.append(f'usual pattern missing: "{catalogue.get(tid, {}).get("template", tid)[:70]}" '
                             f'(~{mu[tid]:.0f}/window)')
            evidence = [int(r) for r in df_win.sort_values("is_err", ascending=False)["row"].to_numpy()[:3]]
        text = "; ".join(parts)
        return {"patterns": patterns, "text": text,
                "evidence": [{"row": r, "line": events[r]["raw"]} for r in evidence]}

    # ---------- incidents ----------
    def incidents(self, w):
        flagged = w[w["n_signals"] > 0]
        if flagged.empty:
            return []
        if self.mode == "session":
            groups = [[i] for i in flagged.index]
        else:
            gap = pd.Timedelta(self.window) * self.merge_gap
            groups, cur, last_end = [], [], None
            for idx, r in flagged.iterrows():
                if cur and r["start"] - last_end > gap:
                    groups.append(cur)
                    cur = []
                cur.append(idx)
                last_end = r["start"]
            groups.append(cur)
        out = []
        for g in groups:
            part = w.loc[g]
            peak = part["rank_score"].idxmax()
            sigs = sorted({s for s, col in SIGNALS if col in part and part[col].any()})
            out.append({"start": part["start"].min(), "end": part["end"].max(), "windows": len(g), "peak_window": peak,
                        "peak_score": float(part["rank_score"].max()), "signals": sigs,
                        "severity": severity(sigs), "first_signal": _first_signal(part)})
        return out

    # ---------- supervised mode ----------
    def supervised(self, df, w, counts, catalogue):
        """Trained model + never-seen ERROR/FATAL rule. Returns (prob, model_flag, new_flag, new_hits, X)."""
        from ..features import templates_from_catalogue
        b = self.bundle
        src_cat = {t: c for t, c in catalogue.items() if t.rsplit(":", 1)[0] == df["source"].iat[0]}
        tpl = templates_from_catalogue(src_cat)
        cnt = counts.copy()
        cnt.columns = [int(str(c).rsplit(":", 1)[1]) for c in cnt.columns]
        traces = None
        if "pairs" in b["spec"].groups:  # ordered template ids per session, same order as w
            # keep file order within equal timestamps (HDFS has 1 s resolution), exactly like training traces
            seqs = df.sort_values(["ts", "row"], kind="stable").groupby("win")["template_id"].apply(
                lambda s: [int(str(t).rsplit(":", 1)[1]) for t in s])
            traces = [seqs.get(win, []) for win in w.index]
        X = b["spec"].transform(cnt, w[["n_lines", "n_err", "start"]], tpl, traces)
        prob = b["model"].predict_proba(X)[:, 1]
        known = set(b["known_templates"])
        unseen_cols = [c for c in cnt.columns if c not in known and tpl["level"].get(c) in b["unseen_levels"]]
        unseen = cnt[unseen_cols].sum(axis=1) if unseen_cols else pd.Series(0, index=cnt.index)
        new_flag = unseen >= b["k_unseen"]
        src = df["source"].iat[0]
        hits = {win: [f"{src}:{c}" for c in unseen_cols if cnt.at[win, c] > 0] for win in new_flag[new_flag].index}
        return (pd.Series(prob, index=w.index), pd.Series(prob >= b["threshold"], index=w.index),
                pd.Series(new_flag.to_numpy(), index=w.index), hits, X)

    def model_reason(self, X_row, catalogue, source):
        """Top features pushing this window towards 'failure' (XGBoost SHAP contributions)."""
        import xgboost as xgb
        contrib = self.bundle["model"].get_booster().predict(xgb.DMatrix(X_row.reshape(1, -1)), pred_contribs=True)[0][:-1]
        names = self.bundle["spec"].names
        out = []
        for i in np.argsort(-contrib)[:3]:
            if contrib[i] <= 0:
                break
            n = names[i]
            if n.startswith("E") and n[1:].isdigit():
                n = '"' + catalogue.get(f"{source}:{n[1:]}", {}).get("template", n)[:60] + '"'
            elif n.startswith("word:"):
                n = f'word "{n[5:]}"'
            elif n.startswith("level:"):
                n = f"{n[6:]} lines"
            out.append(n)
        return out

    # ---------- main ----------
    def detect(self, df, catalogue, events):
        df = self.assign_windows(df)
        w = self.window_table(df)
        counts = df.groupby(["win", "template_id"]).size().unstack(fill_value=0).reindex(w.index, fill_value=0)
        n_train = max(10, int(len(w) * self.train_frac))
        train_idx = w.index[:n_train]
        if self.clean_train and "label" in w:
            train_idx = train_idx[w.loc[train_idx, "label"].to_numpy() == 0]
        if self.mode == "time":
            w["trend_z"], w["trend_slope"], w["trend_flag"] = self.error_trend(w)
        else:
            w["trend_z"], w["trend_slope"], w["trend_flag"] = 0.0, 0.0, False
        X = None
        if self.bundle is not None:  # supervised: the model was trained offline, every window is scored
            w["is_train"] = False
            w["model_prob"], w["model_flag"], w["new_flag"], new_hits, X = self.supervised(df, w, counts, catalogue)
            w["if_score"], w["if_flag"] = w["model_prob"], False
            sig_cols = ["model_flag", "trend_flag", "new_flag"]
            w["rank_score"] = w[sig_cols].sum(axis=1) + w["model_prob"]
        else:
            w["is_train"] = w.index.isin(w.index[:n_train])
            w["if_score"], w["if_flag"] = self.isolation_forest(counts, w, train_idx)
            w["new_flag"], new_hits = self.new_patterns(df, w, set(w.index[:n_train]), set(train_idx), catalogue)
            sig_cols = ["if_flag", "trend_flag", "new_flag"]
            w["rank_score"] = w[sig_cols].sum(axis=1) + w["if_score"].clip(lower=0) / 10
        w["n_signals"] = w[sig_cols].sum(axis=1)
        w["severity"] = [severity([s for s, c in SIGNALS if c in w and w.at[i, c]]) for i in w.index]

        incidents = self.incidents(w[~w["is_train"]])
        mu, sd = self.baseline(counts, train_idx)
        by_win = df.groupby("win")
        # explain the strongest incidents only (session mode can flag thousands of sessions)
        incidents = sorted(incidents, key=lambda i: -i["peak_score"])
        for k, inc in enumerate(incidents):
            inc["source"] = df["source"].iat[0]
            if k >= 300:
                inc["reason"] = {"patterns": [], "text": "(not explained: outside top 300)", "evidence": []}
                continue
            win = inc["peak_window"]
            inc["reason"] = self.explain(win, by_win.get_group(win), counts.loc[win], mu, sd, catalogue, events,
                                         new_hits, w.loc[win])
            if X is not None and w.at[win, "model_flag"]:
                drivers = self.model_reason(X[w.index.get_loc(win)], catalogue, inc["source"])
                inc["reason"]["model_drivers"] = drivers
                inc["reason"]["text"] = (f'model {w.at[win, "model_prob"]:.0%} failure-like'
                                         + (f' (driven by {", ".join(drivers)})' if drivers else "")
                                         + "; " + inc["reason"]["text"])
        return w, incidents

    def run(self, state):
        events, catalogue = state["events"], state["templates"]
        df = events_frame(events)
        windows, incidents = [], []
        for source, part in df.groupby("source", sort=False):
            w, inc = self.detect(part, catalogue, events)
            w["source"] = source
            windows.append(w)
            incidents.extend(inc)
        state["windows"] = pd.concat(windows) if windows else pd.DataFrame()
        state["incidents"] = sorted(incidents, key=lambda i: i["start"])
        return state


SIGNALS = [("trend", "trend_flag"), ("model", "model_flag"), ("iforest", "if_flag"), ("new_pattern", "new_flag")]


def severity(sigs):
    """Trained model: alone MEDIUM, confirmed by another signal HIGH. Otherwise 1 LOW, 2 MEDIUM, 3 HIGH."""
    n = len(sigs)
    if "model" in sigs:
        return "HIGH" if n >= 2 else "MEDIUM"
    return {0: "", 1: "LOW", 2: "MEDIUM"}.get(n, "HIGH")


def _first_signal(part):
    """Which signal fired first inside an incident (shows whether the trend gave early warning)."""
    for idx, r in part.iterrows():
        fired = [s for s, col in SIGNALS if col in r and r[col]]
        if fired:
            return {"signal": fired[0], "at": r["start"]}
    return None
