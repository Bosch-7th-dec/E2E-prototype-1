"""Correlator agent: which signals precede which -> a "likely cause" graph and a root-cause path per incident.

Edges mean "A tends to come before B, more than chance and more than a general error burst would explain". They
are NOT proven causes (only fault injection proves cause); every edge is labelled "likely cause" or "hypothesis".

Time mode (BGL-style logs):
  nodes   ~30 template signals (the incidents' patterns + frequent WARN+/risky-tag templates) and error activity per
          rack/midplane (BGL host R02-M1-N0-C:J12-U11 -> rack R02-M1), so a failure spreading across racks shows.
  grid    short windows (default 30 s, shorter than the Detector's) so second-scale cascades keep their direction.
  edge    A -> B at lag l (1..max_lag windows): lift = P(B at t+l | A at t) / P(B at t+l), smoothed (add-alpha) so
          thin evidence shrinks towards 1. Same-window pairs (lag 0) count only when A's first line comes before B's
          in >= order_min of the windows they share.
  burst   A must predict B better than "any error happened" does (lift(A->B) > burst_margin * lift(errors->B)),
          otherwise A is just part of the storm.
  confounder  for each B, a weaker predecessor A is dropped if A -> B no longer holds once windows where a stronger
          predecessor C of B is active are removed (A only "works" because it travels with C).
  The graph is fitted on the whole log without labels: it is a post-hoc explanation. (The Predictor fits its own
  copy on the training part only.)

Session mode (HDFS-style logs): sessions have no shared clock, so the root cause is the session's first WARN+ line
or the Detector's broken count invariant (a lifecycle step that happened too few times), and the path is the order
in which the session's templates first appeared. The graph holds lifecycle edges (A first seen right before B),
marked "likely cause" when that transition is >= min_lift times more common in alerted sessions.

Backtrack (time mode): from each incident's anomalous patterns, walk to graph predecessors that were active in the
lookback before the incident and started no later than the node they explain. No predecessor -> tag-prior edge
(thermal -> power, memory -> kernel, ...) as a hypothesis, else fall back to the Detector's own reason.
"""
import re
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

from .base import Agent
from .detector_agent import ERROR_LEVELS, RISKY_TAGS, WARN_PLUS, events_frame, major_level

RACK_RX = re.compile(r"^(R\d+-M\d)")
FAULT_RX = re.compile(r"exception|error|fail|unexpected|refused|timeout|timed out|corrupt|panic", re.I)
TAG_PRIORS = {("thermal", "power"), ("thermal", "kernel"), ("power", "kernel"), ("power", "memory"),
              ("memory", "kernel"), ("disk", "app"), ("disk", "network"), ("network", "app"), ("kernel", "app")}


def rack_of(host):
    m = RACK_RX.match(host or "")
    return m.group(1) if m else ""


def _dilate(x, before, after):
    """y[t] = any(x[t-before .. t+after])."""
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    n = len(x)
    lo = np.clip(np.arange(n) - before, 0, n)
    hi = np.clip(np.arange(n) + after + 1, 0, n)
    return (c[hi] - c[lo]) > 0


class CorrelatorAgent(Agent):
    name = "correlator"

    def __init__(self, window="30s", max_lag=4, lookback="30min", n_templates=30, n_racks=10,
                 min_lift=2.0, min_support=3, likely_support=5, alpha=5.0, burst_margin=1.2, order_min=0.7,
                 max_depth=4, max_incidents=300):
        self.window, self.max_lag, self.lookback = pd.Timedelta(window), max_lag, pd.Timedelta(lookback)
        self.n_templates, self.n_racks = n_templates, n_racks
        self.min_lift, self.min_support, self.alpha = min_lift, min_support, alpha
        self.likely_support = likely_support
        self.burst_margin, self.order_min, self.max_depth = burst_margin, order_min, max_depth
        self.max_incidents = max_incidents

    # ---------- nodes ----------
    def pick_nodes(self, df, catalogue, incidents):
        """Template signals: incident patterns first, then frequent WARN+ / risky-tag templates. Plus busiest racks."""
        present = set(df["template_id"].unique())
        inc_tpl = Counter(p["template_id"] for i in incidents for p in (i.get("reason") or {}).get("patterns", [])
                          if p["template_id"] in present)
        counts = df["template_id"].value_counts()
        chosen = [t for t, _ in inc_tpl.most_common(self.n_templates)]

        def fill(cands):
            for t in cands:
                if len(chosen) >= self.n_templates:
                    return
                if t not in chosen and counts.get(t, 0) >= self.min_support:
                    chosen.append(t)
        fill([t for t in counts.index if major_level(catalogue.get(t, {})) in WARN_PLUS])
        fill([t for t in counts.index if catalogue.get(t, {}).get("tag") in RISKY_TAGS])

        err_racks = df.loc[df["is_err"], "host"].map(rack_of)
        rack_counts = err_racks[err_racks != ""].value_counts()
        inc_racks = [rack_of(p.get("host", "")) for i in incidents for p in (i.get("reason") or {}).get("patterns", [])]
        racks = [r for r in dict.fromkeys(inc_racks) if r and r in rack_counts.index][: self.n_racks]
        racks += [r for r in rack_counts.index if r not in racks][: self.n_racks - len(racks)]
        return chosen, racks

    def node_meta(self, node, catalogue):
        if node.startswith("rack:"):
            return {"kind": "rack", "label": f"errors on rack {node[5:]}", "tag": "hardware"}
        cat = catalogue.get(node, {})
        return {"kind": "template", "label": cat.get("template", node)[:90], "tag": cat.get("tag", "app"),
                "level": major_level(cat) if cat else "INFO"}

    # ---------- time mode ----------
    def occurrences(self, df, templates, racks):
        """One row per (event, node it lights up): node index, grid window, ts, event row."""
        nodes = list(templates) + [f"rack:{r}" for r in racks]
        idx = {n: i for i, n in enumerate(nodes)}
        t0 = df["ts"].min()
        g = ((df["ts"] - t0) // self.window).to_numpy(dtype=np.int64)
        parts = []
        m = df["template_id"].isin(idx)
        parts.append(pd.DataFrame({"node": df.loc[m, "template_id"].map(idx).to_numpy(), "g": g[m.to_numpy()],
                                   "ts": df.loc[m, "ts"].to_numpy(), "row": df.loc[m, "row"].to_numpy()}))
        if racks:
            rk = df["host"].map(rack_of)
            m = df["is_err"] & rk.isin(set(racks))
            parts.append(pd.DataFrame({"node": rk[m].map(lambda r: idx[f"rack:{r}"]).to_numpy(), "g": g[m.to_numpy()],
                                       "ts": df.loc[m, "ts"].to_numpy(), "row": df.loc[m, "row"].to_numpy()}))
        occ = pd.concat(parts, ignore_index=True).sort_values(["ts", "row"], kind="stable")
        return nodes, occ, g, t0

    def lift_edges(self, occ, g, err, n_nodes, is_rack):
        """All A -> B edges passing lift, support, burst and order checks. Returns list of edge dicts (by index)."""
        N = int(g.max()) + 1
        X = np.zeros((N, n_nodes), dtype=bool)
        X[occ["g"].to_numpy(), occ["node"].to_numpy()] = True
        active = np.zeros(N, dtype=bool)
        active[g] = True
        E = np.zeros(N, dtype=bool)
        E[g[err]] = True
        Xf, Ef, Af = X.astype(np.float32), E.astype(np.float32), active.astype(np.float32)
        nA = X.sum(axis=0).astype(float)
        a = self.alpha
        best = {}  # (i, j) -> edge

        def consider(i, j, lag, hits, lift, lift_e, extra=None):
            if lift < self.min_lift or lift <= self.burst_margin * lift_e or hits < 2:
                return
            e = {"src": i, "dst": j, "lag": lag, "hits": int(hits), "lift": float(lift), "lift_errors": float(lift_e)}
            if extra:
                e.update(extra)
            if (i, j) not in best or e["lift"] > best[(i, j)]["lift"]:
                best[(i, j)] = e

        for lag in range(1, self.max_lag + 1):
            H = Xf[:-lag].T @ Xf[lag:]                       # H[i, j] = #t with A_i at t and B_j at t+lag
            pB = (Af[:-lag] @ Xf[lag:]) / max(Af[:-lag].sum(), 1)  # P(B at t+lag | some log at t)
            nE = Ef[:-lag].sum()
            hE = Ef[:-lag] @ Xf[lag:]
            for j in range(n_nodes):
                if pB[j] <= 0:
                    continue
                lift_e = ((hE[j] + a * pB[j]) / (nE + a)) / pB[j]
                conf = (H[:, j] + a * pB[j]) / (nA + a)
                lift = conf / pB[j]
                for i in np.where((lift >= self.min_lift) & (H[:, j] > 0))[0]:
                    if i != j:
                        consider(i, j, lag, H[i, j], lift[i], lift_e)

        # lag 0: same short window, A's first line strictly before B's in most shared windows
        first = occ.drop_duplicates(["g", "node"]).pivot(index="g", columns="node", values="ts")
        C0 = Xf.T @ Xf
        pB0 = nA / max(active.sum(), 1)
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i == j or C0[i, j] < self.min_support or i not in first or j not in first:
                    continue
                if is_rack[i] != is_rack[j]:  # a rack's errors include the template's own lines: circular
                    continue
                both = first[[i, j]].dropna()
                frac = float((both[i] < both[j]).mean()) if len(both) else 0.0
                if frac < self.order_min:
                    continue
                hits = C0[i, j] * frac
                lift = ((hits + a * pB0[j]) / (nA[i] + a)) / pB0[j]
                # burst baseline at lag 0: share of error windows that contain B (B is often an error itself)
                lift_e = ((X[E, j].sum() + a * pB0[j]) / (E.sum() + a)) / pB0[j]
                consider(i, j, 0, hits, lift, lift_e, {"order": round(frac, 2)})

        # keep one direction when the reverse is much stronger (periodic coincidences go both ways, weakly)
        edges = [e for (i, j), e in best.items()
                 if not ((j, i) in best and best[(j, i)]["lift"] >= 3 * e["lift"])]
        edges = self.drop_confounded(edges, X)
        for e in edges:
            e["label"] = "likely cause" if e["hits"] >= self.likely_support else "hypothesis"
        return edges

    def drop_confounded(self, edges, X):
        """Per target B, test each weaker predecessor A against the strongest one C: drop A if, without the windows
        where C is around, A no longer lifts B."""
        by_dst = {}
        for e in edges:
            by_dst.setdefault(e["dst"], []).append(e)
        kept = []
        a = self.alpha
        for j, es in by_dst.items():
            es.sort(key=lambda e: -e["lift"] * np.log1p(e["hits"]))
            kept.append(es[0])
            c = es[0]
            Cn = _dilate(X[:, c["src"]], self.max_lag, self.max_lag)
            for e in es[1:]:
                lag, i = max(e["lag"], 0), e["src"]
                A = X[: len(X) - lag, i] & ~Cn[: len(X) - lag]
                B = X[lag:, j]
                n = A.sum()
                pB = B.mean() or 1e-9
                lift_wo = ((np.sum(A & B) + a * pB) / (n + a)) / pB
                if lift_wo >= self.min_lift:
                    e["lift_without_" + "strongest"] = round(float(lift_wo), 2)
                    kept.append(e)
        return kept

    def time_mode(self, df, catalogue, incidents, events):
        templates, racks = self.pick_nodes(df, catalogue, incidents)
        if not templates and not racks:
            return nx.DiGraph(), {}
        nodes, occ, g, t0 = self.occurrences(df, templates, racks)
        edges = self.lift_edges(occ, g, df["is_err"].to_numpy(), len(nodes), [n.startswith("rack:") for n in nodes])
        G = nx.DiGraph()
        for n in nodes:
            G.add_node(n, **self.node_meta(n, catalogue))
        for e in edges:
            G.add_edge(nodes[e["src"]], nodes[e["dst"]], lag_s=e["lag"] * self.window.total_seconds(),
                       lift=round(e["lift"], 2), support=e["hits"], label=e["label"],
                       lift_vs_errors=round(e["lift"] / max(e["lift_errors"], 1e-9), 2),
                       **({"order": e["order"]} if "order" in e else {}))
        # per-node sorted occurrence times, for the backtrack
        per_node = {nodes[k]: (grp["ts"].to_numpy(), grp["row"].to_numpy()) for k, grp in occ.groupby("node")}
        for inc in incidents[: self.max_incidents]:
            inc["causal"] = self.backtrack(inc, G, per_node, catalogue, events)
        return G, per_node

    def first_in(self, per_node, node, lo, hi):
        """First line of `node` in [lo, hi] -> (ts, row) or None."""
        if node not in per_node:
            return None
        ts, rows = per_node[node]
        k = np.searchsorted(ts, np.datetime64(lo))
        if k < len(ts) and ts[k] <= np.datetime64(hi):
            return pd.Timestamp(ts[k]), int(rows[k])
        return None

    def last_in(self, per_node, node, lo, hi):
        """Last line of `node` in [lo, hi] -> (ts, row) or None."""
        if node not in per_node:
            return None
        ts, rows = per_node[node]
        k = np.searchsorted(ts, np.datetime64(hi), side="right") - 1
        if k >= 0 and ts[k] >= np.datetime64(lo):
            return pd.Timestamp(ts[k]), int(rows[k])
        return None

    def backtrack(self, inc, G, per_node, catalogue, events):
        """Walk back from the incident's anomalous patterns. Each hop must fit its edge's timing: the predecessor's
        last line before the node it explains lies within lag + 2 windows of it (priors: within max_lag windows)."""
        start, end = pd.Timestamp(inc["start"]), pd.Timestamp(inc["end"])
        lo = start - self.lookback
        pats = (inc.get("reason") or {}).get("patterns", [])
        targets = [p["template_id"] for p in pats if p["template_id"] in G]
        targets += [f"rack:{rack_of(p.get('host', ''))}" for p in pats if f"rack:{rack_of(p.get('host', ''))}" in G]
        targets = list(dict.fromkeys(targets))
        slack = 2 * self.window

        best = None
        for t in targets:
            at = self.first_in(per_node, t, start - self.window, end) or self.first_in(per_node, t, lo, end)
            if at is None:
                continue
            path, links, when = [t], [], {t: at}
            cur = t
            for _ in range(self.max_depth):
                tc = when[cur][0]
                cands = []
                for p in G.predecessors(cur):
                    d = G.edges[p, cur]
                    f = None if p in path else self.last_in(per_node, p, max(lo, tc - pd.Timedelta(seconds=d["lag_s"]) - slack), tc)
                    if f is None or f[1] == when[cur][1]:
                        continue
                    cands.append((d["lift"] * np.log1p(d["support"]) * (1.0 if d["label"] == "likely cause" else 0.5),
                                  p, dict(d), f))
                if not cands and cur == t:  # no data edge: a tag prior among nodes active just before
                    ct = G.nodes[cur].get("tag")
                    for p in G.nodes:
                        if p in path or (G.nodes[p].get("tag"), ct) not in TAG_PRIORS:
                            continue
                        f = self.last_in(per_node, p, max(lo, tc - self.max_lag * self.window), tc)
                        if f is not None and f[1] != when[cur][1]:
                            cands.append((0.1, p, {"lag_s": (tc - f[0]).total_seconds(), "lift": None, "support": 0,
                                                   "label": "hypothesis", "prior": True}, f))
                if not cands:
                    break
                _, p, d, f = max(cands, key=lambda c: c[0])
                d["gap_s"] = round((tc - f[0]).total_seconds(), 1)
                links.append({"src": p, "dst": cur, **d})
                path.append(p)
                when[p] = f
                cur = p
            score = sum(np.log1p(l["lift"] or 1.0) for l in links)
            if best is None or score > best[0]:
                best = (score, path[::-1], links[::-1], when)

        if best is None or len(best[1]) == 1:  # nothing earlier explains it: the Detector's reason stands
            sym = best[1][0] if best else (targets[0] if targets else None)
            root_p = pats[0] if pats else {}
            return {"root": sym, "root_label": (G.nodes[sym]["label"] if sym in G else root_p.get("template", "")),
                    "root_tag": (G.nodes[sym]["tag"] if sym in G else root_p.get("tag", "")),
                    "symptom": sym, "path": self.path_steps(best[1], G, best[3], events) if best else [],
                    "edges": [], "fallback": True,
                    "text": ("no earlier signal explains it; " + ("NEW pattern: " if root_p.get("new") else "")
                             + (inc.get("reason") or {}).get("text", ""))[:300]}
        _, path, links, when = best
        steps = self.path_steps(path, G, when, events)
        hops = [f'{s["label"][:60]}' + (f' [{s["at"]}]' if s.get("at") else "") for s in steps]
        weak = any(l["label"] != "likely cause" for l in links)
        return {"root": path[0], "root_label": G.nodes[path[0]]["label"], "root_tag": G.nodes[path[0]]["tag"],
                "symptom": path[-1], "path": steps, "edges": links, "fallback": False,
                "text": ("hypothesis: " if weak else "likely root cause: ") + " -> ".join(hops)}

    def path_steps(self, path, G, when, events):
        out = []
        for n in path:
            f = when.get(n)
            out.append({"node": n, "label": G.nodes[n]["label"], "tag": G.nodes[n]["tag"], "kind": G.nodes[n]["kind"],
                        "at": str(f[0]) if f else None, "row": f[1] if f else None,
                        "line": events[f[1]]["raw"] if f else None})
        return out

    # ---------- session mode ----------
    def session_mode(self, df, catalogue, incidents, events):
        d = df[df["session"] != ""].sort_values(["session", "ts", "row"], kind="stable")
        firsts = d.drop_duplicates(["session", "template_id"])
        nxt = firsts.groupby("session")["template_id"].shift(-1)
        pairs = pd.DataFrame({"session": firsts["session"].to_numpy(), "a": firsts["template_id"].to_numpy(),
                              "b": nxt.to_numpy()}).dropna()
        alerted = {i["peak_window"] for i in incidents}
        n_all, n_al = max(firsts["session"].nunique(), 1), max(len(alerted), 1)
        allc = pairs.groupby(["a", "b"]).size()
        alc = pairs[pairs["session"].isin(alerted)].groupby(["a", "b"]).size()
        G = nx.DiGraph()
        for (a, b), c in allc.items():
            if c < self.min_support and alc.get((a, b), 0) < self.min_support:
                continue
            ca = alc.get((a, b), 0)
            lift = ((ca + self.alpha * c / n_all) / (n_al + self.alpha)) / (c / n_all)
            for n in (a, b):
                if n not in G:
                    G.add_node(n, **self.node_meta(n, catalogue))
            G.add_edge(a, b, lag_s=None, lift=round(float(lift), 2), support=int(c),
                       label="likely cause" if lift >= self.min_lift and ca >= self.likely_support else "lifecycle")
        by_sess = d.groupby("session")
        for inc in incidents[: self.max_incidents]:
            sid = inc["peak_window"]
            if sid not in by_sess.groups:
                continue
            s = by_sess.get_group(sid)
            seq = s.drop_duplicates("template_id")
            steps = [{"node": t, "label": catalogue.get(t, {}).get("template", t)[:90],
                      "tag": catalogue.get(t, {}).get("tag", "app"), "kind": "template", "at": str(ts),
                      "row": int(r), "line": events[int(r)]["raw"]}
                     for t, ts, r in zip(seq["template_id"], seq["ts"], seq["row"])][:10]
            bad_txt = seq["template_id"].map(lambda t: bool(FAULT_RX.search(catalogue.get(t, {}).get("template", ""))))
            warn = seq[seq["level"].isin(WARN_PLUS).to_numpy() | bad_txt.to_numpy()]
            inv = (inc.get("reason") or {}).get("invariants", [])
            short = None
            if inv:  # the lifecycle step with the biggest shortfall vs what its partner step implies
                gaps = []
                for v in inv:
                    if v["ka"] * v["count_a"] < v["kb"] * v["count_b"]:
                        gaps.append((v["kb"] * v["count_b"] / v["ka"] - v["count_a"], v["a"], v["count_a"],
                                     v["kb"] * v["count_b"] / v["ka"]))
                    else:
                        gaps.append((v["ka"] * v["count_a"] / v["kb"] - v["count_b"], v["b"], v["count_b"],
                                     v["ka"] * v["count_a"] / v["kb"]))
                _, short, seen_n, expect = max(gaps)
                short_txt = (f'lifecycle step "{catalogue.get(short, {}).get("template", short)[:70]}" '
                             f'seen {seen_n}x, expected {expect:g}x')
            if len(warn):
                root = warn["template_id"].iat[0]
                why = f'first fault line in the session: "{catalogue.get(root, {}).get("template", root)[:80]}"'
                if short:
                    why += f" -> {short_txt}"
            elif short:
                root, why = short, short_txt
            else:
                root = steps[-1]["node"] if steps else None
                why = (inc.get("reason") or {}).get("text", "")[:200]
            inc["causal"] = {"root": root, "root_label": catalogue.get(root, {}).get("template", str(root))[:90],
                             "root_tag": catalogue.get(root, {}).get("tag", "app"),
                             "symptom": short or root, "path": steps, "edges": [],
                             "fallback": not len(warn) and not short, "text": f"session {sid}: {why}"}
        return G

    # ---------- main ----------
    def run(self, state):
        events, catalogue, incidents = state["events"], state["templates"], state.get("incidents", [])
        mode = state.get("mode") or "time"
        df = events_frame(events)
        G = nx.DiGraph()
        for source, part in df.groupby("source", sort=False):
            inc = [i for i in incidents if i.get("source") == source]
            inc.sort(key=lambda i: -i.get("peak_score", 0))  # explain the strongest first (cap: max_incidents)
            g = self.session_mode(part, catalogue, inc, events) if mode == "session" \
                else self.time_mode(part, catalogue, inc, events)[0]
            G = nx.compose(G, g)
        state["causal_graph"] = G
        return state


def graph_summary(G, max_edges=40):
    """JSON-friendly view: strongest edges first."""
    edges = sorted(G.edges(data=True), key=lambda e: (e[2].get("label") != "likely cause",
                                                      -(e[2].get("lift") or 0) * np.log1p(e[2].get("support") or 0)))
    edges = edges[:max_edges]
    keep = {n for a, b, _ in edges for n in (a, b)}
    return {"nodes": [{"id": n, **G.nodes[n]} for n in G.nodes if n in keep],
            "edges": [{"src": a, "dst": b, **d} for a, b, d in edges]}
