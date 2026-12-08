"""Recommender agent: incident -> ranked, evidence-cited action cards from a reviewed playbook (no LLM).

Matching (playbook order, first entries are the most specific): the Correlator's root cause (weight 3), its path
(2), the Detector's symptom patterns / broken invariants (1.5), the evidence lines (1), then tags (0.5, generic
entries only). Up to 3 distinct cards per incident; every card says what it matched on and cites E# lines.

Ranking: FMEA risk priority number RPN = S x O x D (each 1-10), shown with its parts.
  S severity    Detector severity (LOW 4 / MEDIUM 6 / HIGH 8), +1 FATAL lines, +1 more than one host/rack
  O occurrence  incidents with the same root in this log (1 -> 1, 2 -> 3, 4 -> 5, 8 -> 7 ...), +1 if risk is up
  D detection   3 predicted ahead, 6 caught at onset with a causal path, 8 no causal path
Cards are "reactive" (fix this incident) or "preventive" (the Predictor's current risk: act before it lands).
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

from ..evidence import TemplateIndex, build_pack, hosts_and_racks, ids_for
from .base import Agent

PLAYBOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "playbooks", "playbook.json")
SEV_S = {"LOW": 4, "MEDIUM": 6, "HIGH": 8}
RISK_UP = {"MEDIUM", "HIGH"}


REQUIRED = ("id", "title", "problem", "steps", "benefit", "risk", "reversibility", "safer_alternative", "verify")
TIERS = {"L0", "L1", "L2"}


def load_playbook(path=PLAYBOOK):
    """Load and validate: a broken playbook edit fails here, loudly, not as a silent missing card."""
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)["entries"]
    seen = set()
    for e in entries:
        missing = [k for k in REQUIRED if not e.get(k)]
        if missing:
            raise ValueError(f"playbook entry {e.get('id', '?')}: missing {missing}")
        if e["id"] in seen:
            raise ValueError(f"playbook: duplicate id {e['id']}")
        seen.add(e["id"])
        if not e.get("match") and not e.get("tags"):
            raise ValueError(f"playbook entry {e['id']}: needs 'match' (regex) or 'tags'")
        bad = [st.get("tier") for st in e["steps"] if st.get("tier") not in TIERS or not st.get("text")]
        if bad:
            raise ValueError(f"playbook entry {e['id']}: steps need text and a tier in {sorted(TIERS)}")
        if e.get("applies_to", "both") not in ("reactive", "preventive", "both"):
            raise ValueError(f"playbook entry {e['id']}: bad applies_to")
        e["_rx"] = re.compile(e["match"], re.I) if e.get("match") else None
    if not any(e["id"] == "gen_app" for e in entries):
        raise ValueError("playbook needs the catch-all entry gen_app")
    return entries


class _Fill(dict):
    def __missing__(self, k):
        return "{" + k + "}"


def fill(text, hosts, racks):
    return text.format_map(_Fill(host=hosts[0] if hosts else "the affected node",
                                 hosts=", ".join(hosts[:3]) if hosts else "the affected nodes",
                                 rack=racks[0] if racks else "the affected rack",
                                 racks=", ".join(racks[:3]) if racks else "the affected racks"))


class RecommenderAgent(Agent):
    name = "recommender"

    def __init__(self, playbook=PLAYBOOK, max_cards=3, max_incidents=300, escalate_after=2):
        self.entries = load_playbook(playbook) if isinstance(playbook, str) else playbook
        self.max_cards, self.max_incidents, self.escalate_after = max_cards, max_incidents, escalate_after

    # ---------- matching ----------
    def texts(self, inc, catalogue):
        """(weight, role, text) the playbook is matched against."""
        out = []
        c = inc.get("causal") or {}
        if c and not c.get("fallback") and c.get("root_label"):
            out.append((3.0, "root cause", c["root_label"]))
        for s in (c.get("path") or [])[1:]:
            out.append((2.0, "causal path", s["label"]))
        r = inc.get("reason") or {}
        for p in r.get("patterns", []):
            out.append((1.5, "symptom", p.get("template", "")))
        for v in r.get("invariants", []):
            for k in ("a", "b"):
                out.append((1.5, "broken lifecycle step", catalogue.get(v[k], {}).get("template", "")))
        if c.get("fallback") and c.get("root_label"):
            out.append((1.5, "symptom", c["root_label"]))
        for p in inc.get("evidence_pack", []):
            out.append((1.0, "evidence line", p["line"]))
        return out

    def tags(self, inc):
        c = inc.get("causal") or {}
        t = [c.get("root_tag")] + [p.get("tag") for p in (inc.get("reason") or {}).get("patterns", [])]
        return [x for x in t if x]

    def match(self, texts, tags, source, kinds=("reactive", "both")):
        scored = []
        for order, e in enumerate(self.entries):
            if e.get("applies_to", "both") not in kinds:
                continue
            if e.get("datasets") and source not in e["datasets"]:
                continue
            best, why, hits = 0.0, None, 0
            if e["_rx"] is not None:
                for w, role, txt in texts:
                    m = e["_rx"].search(txt or "")
                    if m:
                        hits += 1
                        if w > best:
                            best, why = w, f'{role} "{(txt or "")[:70]}" matches "{m.group(0)}"'
            elif e.get("tags"):
                hit = [t for t in tags if t in e["tags"]]
                if hit:
                    best, why, hits = 0.5, f"tag {hit[0]}", 1
            if best > 0:
                scored.append((best + 0.05 * min(hits, 5), -order, e, why))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked = [(s, e, why) for s, _, e, why in scored if e["_rx"] is not None][: self.max_cards]
        if not picked:  # nothing specific: best generic entry, else the catch-all
            gen = [(s, e, why) for s, _, e, why in scored if e["_rx"] is None]
            picked = gen[:1] or [(0.1, next(e for e in self.entries if e["id"] == "gen_app"), "no specific match")]
        return picked

    # ---------- scoring ----------
    def rpn(self, inc, events, root_counts, risk_level):
        pack = inc.get("evidence_pack", [])
        hosts, racks = hosts_and_racks(inc, pack)
        s = SEV_S.get(inc.get("severity"), 5)
        s += any(events[p["row"]].get("level") == "FATAL" for p in pack)
        s += (len(racks) > 1) or (len(hosts) > 1)
        n = root_counts.get(self.root_key(inc), 1)
        o = 1 + round(2 * math.log2(max(n, 1))) + (risk_level in RISK_UP)
        c = inc.get("causal") or {}
        d = 3 if (inc.get("prediction") or {}).get("warned") else 6 if c and not c.get("fallback") else 8
        s, o = min(s, 10), min(o, 10)
        return {"rpn": s * o * d, "s": s, "o": o, "d": d, "same_root_incidents": n}

    @staticmethod
    def root_key(inc):
        c = inc.get("causal") or {}
        if c.get("root"):
            return c["root"]
        pats = (inc.get("reason") or {}).get("patterns", [])
        return pats[0]["template_id"] if pats else None

    # ---------- cards ----------
    @staticmethod
    def confidence(score):
        return "specific" if score >= 2.0 else "supporting" if score >= 1.0 else "generic"

    def card(self, inc_id, e, why, score, pack, hosts, racks, kind, r):
        ev = ids_for(pack, pattern=e["_rx"]) if e["_rx"] is not None else []
        if not ev:
            ev = ids_for(pack, roles={"root", "invariant", "symptom"})[:3] or [p["id"] for p in pack[:2]]
        return {"card_id": f"{inc_id}:{e['id']}", "playbook_id": e["id"], "kind": kind,
                "title": e["title"], "problem": fill(e["problem"], hosts, racks),
                "steps": [{"text": fill(s["text"], hosts, racks), "tier": s["tier"],
                           "needs_approval": s["tier"] == "L2"} for s in e["steps"]],
                "benefit": fill(e["benefit"], hosts, racks), "risk": fill(e["risk"], hosts, racks),
                "reversibility": e["reversibility"], "skill": e.get("skill", ""),
                "safer_alternative": fill(e["safer_alternative"], hosts, racks), "verify": fill(e["verify"], hosts, racks),
                "matched_on": why, "match_score": round(score, 2), "confidence": self.confidence(score),
                "evidence": ev[:4], **(r or {})}

    def run(self, state):
        events, catalogue = state["events"], state["templates"]
        incidents = state.get("incidents", [])
        risk = state.get("risk") or {}
        for k, inc in enumerate(sorted(incidents, key=lambda i: str(i["start"])), 1):
            inc.setdefault("id", f"INC{k:03d}")

        # precursor lines behind the Predictor's drivers (one pass over the events)
        tids = {t for i in incidents for t in (i.get("prediction") or {}).get("driver_tids", [])}
        tids |= set(risk.get("driver_tids", []))
        tidx = TemplateIndex(events, tids) if tids else None
        for inc in incidents:
            p = inc.get("prediction") or {}
            if tidx and p.get("warned") and p.get("driver_tids"):
                p["precursor_rows"] = [r for r in (tidx.last_before(t, p["first_warning_at"]) for t in p["driver_tids"])
                                       if r is not None]

        work = sorted(incidents, key=lambda i: -i.get("peak_score", 0))[: self.max_incidents]
        for inc in work:
            build_pack(inc, events)
        root_counts = Counter(self.root_key(i) for i in incidents)
        level = risk.get("level")
        history = self.repeat_history(work)
        fleet = defaultdict(lambda: {"incidents": 0, "racks": set(), "max_rpn": 0, "first": None, "last": None})
        for inc in work:
            pack = inc["evidence_pack"]
            hosts, racks = hosts_and_racks(inc, pack)
            r = self.rpn(inc, events, root_counts, level)
            inc["rpn"] = r
            picks = self.match(self.texts(inc, catalogue), self.tags(inc), inc.get("source"))
            cards = [self.card(inc["id"], e, why, sc, pack, hosts, racks, "reactive", r) for sc, e, why in picks]
            pred = inc.get("prediction") or {}
            if pred.get("warned"):  # the action could have started at the first warning
                for c in cards:
                    c["act_by"] = pred.get("first_warning_at")
                    c["lead_min"] = pred.get("lead_min")
            rep_n = history.get(inc["id"], 0)
            if rep_n >= self.escalate_after:
                for c in cards:
                    l2 = [st_ for st_ in c["steps"] if st_["tier"] == "L2"]
                    c["escalate"] = {"earlier_incidents_24h": rep_n, "racks": racks[:3],
                                     "why": f"same root cause on {', '.join(racks[:2]) or 'this node'} "
                                            f"{rep_n} times in the previous 24 h: the reversible steps did not hold"}
                    if l2:  # repeat offender: the disruptive fix goes first (still needs approval)
                        c["steps"] = l2 + [st_ for st_ in c["steps"] if st_["tier"] != "L2"]
            inc["actions"] = cards
            self.cards_on_tree(inc, cards)
            for c in cards:
                f = fleet[c["playbook_id"]]
                f["title"] = c["title"]
                f["incidents"] += 1
                f["racks"].update(racks)
                f["max_rpn"] = max(f["max_rpn"], r["rpn"])
                f["first"] = min(filter(None, [f["first"], str(inc["start"])]))
                f["last"] = max(filter(None, [f["last"], str(inc["start"])]))
        state["action_summary"] = sorted(
            [{"playbook_id": k, **{kk: (sorted(v)[:8] if kk == "racks" else v) for kk, v in f.items()}}
             for k, f in fleet.items()], key=lambda x: (-x["max_rpn"], -x["incidents"]))
        state["incident_ranking"] = [i["id"] for i in sorted(work, key=lambda i: -i["rpn"]["rpn"])]
        state["preventive_actions"] = self.preventive(state, risk, tidx, events)
        return state

    def cards_on_tree(self, inc, cards):
        """Each root candidate of the root-cause tree gets the playbook card that fixes it ('fix here')."""
        by_pb = {c["playbook_id"]: c for c in cards}
        hosts, racks = hosts_and_racks(inc, inc.get("evidence_pack", []))
        nodes = (inc.get("rca") or {}).get("nodes", [])
        symptoms = [(2.0, "symptom", n["label"]) for n in nodes if n.get("depth") == 0]
        for n in nodes:
            if "share" not in n:
                continue
            picks = self.match([(3.0, "root candidate", n["label"]), (1.0, "evidence line", n.get("line") or "")]
                               + symptoms, [n.get("tag")], inc.get("source"))
            sc, e, why = picks[0]
            n["card"] = {"playbook_id": e["id"], "title": e["title"], "confidence": self.confidence(sc),
                         "card_id": by_pb[e["id"]]["card_id"] if e["id"] in by_pb else None,
                         "first_step": fill(e["steps"][0]["text"], [n["host"]] if n.get("host") else hosts, racks)}

    def repeat_history(self, incidents):
        """incident id -> earlier incidents (previous 24 h) with the same root cause on a shared rack/host."""
        import pandas as pd
        rows = []
        for i in incidents:
            hosts, racks = hosts_and_racks(i, i.get("evidence_pack", []))
            rows.append((pd.Timestamp(i["start"]), self.root_key(i), set(racks) or set(hosts), i["id"]))
        rows.sort(key=lambda x: x[0])
        out = {}
        for k, (t, key, where, iid) in enumerate(rows):
            n = 0
            for t2, key2, where2, _ in rows[:k]:
                if key2 == key and key is not None and where & where2 and t - t2 <= pd.Timedelta("24h"):
                    n += 1
            out[iid] = n
        return out

    def preventive(self, state, risk, tidx, events):
        """Cards for the Predictor's current risk, matched on its drivers and the 'may follow' path."""
        if risk.get("level") not in RISK_UP:
            return []
        rows = [r for r in (tidx.last_before(t, risk["at"]) for t in risk.get("driver_tids", []))
                if r is not None] if tidx else []
        pseudo = {"id": "RISK", "start": risk.get("at"), "end": risk.get("at"), "source": risk.get("source"),
                  "prediction": {"precursor_rows": rows}}
        pack = build_pack(pseudo, events)
        risk["evidence_pack"] = pack
        texts = [(2.0, "risk driver", d) for d in risk.get("drivers", [])]
        texts += [(2.0, "may follow", f'{p["from"]} -> {p["to"]}') for p in risk.get("path", [])]
        texts += [(1.0, "evidence line", p["line"]) for p in pack]
        hosts, racks = hosts_and_racks(pseudo, pack)
        picks = self.match(texts, [], risk.get("source"), kinds=("preventive", "both"))
        out = []
        for sc, e, why in picks:
            c = self.card("RISK", e, why, sc, pack, hosts, racks, "preventive", None)
            c["act_within_min"] = risk.get("eta_min") or risk.get("horizon_min")
            c["risk_prob"] = risk.get("prob")
            out.append(c)
        return out
