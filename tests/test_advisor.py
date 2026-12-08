"""Advisor: the evidence check drops fabricated statements; LLM down -> template; redaction round-trips."""
import json

from logpulse import llm
from logpulse.agents.advisor_agent import AdvisorAgent, validate
from logpulse.agents.recommender_agent import RecommenderAgent
from logpulse.redact import Redactor
from test_recommender import ev, incident


def state():
    events = [ev(0, "data read plb error 10.1.2.3"), ev(1, "d-cache search parity error")]
    st = RecommenderAgent().run({"events": events, "templates": {}, "incidents": [incident("data <*> plb <*>", 0, 1)],
                                 "risk": {"level": "LOW"}})
    return st


def fake_llm(monkeypatch, payload):
    monkeypatch.setattr(llm, "available", lambda model=None, timeout=3: (True, "ok"))
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: json.dumps(payload))


GOOD = {"headline": "PLB errors then parity errors on R03-M0",
        "what_happened": [{"text": "A PLB bus error hit R03-M0-N1-C:J02-U11 and was followed by a parity error.",
                           "cites": ["E1", "E2"]}],
        "why": [{"text": "The bus error came first, so it is the likely cause.", "cites": ["E1"]}],
        "what_next": [{"text": "More parity errors are likely on this node.", "cites": ["E2"]}],
        "recommended": [{"card_id": "C1", "reason": "matches the root cause", "cites": ["E1"]}],
        "confidence": "medium"}


def test_valid_llm_output_is_kept(monkeypatch, tmp_path):
    fake_llm(monkeypatch, GOOD)
    st = AdvisorAgent(cache=str(tmp_path / "c.json")).run(state())
    a = st["incidents"][0]["advice"]
    assert a["source"] == "llm" and a["verdict"]["kept"] == 3 and not a["verdict"]["dropped"]
    assert a["recommended"][0]["card"].endswith("bgl_plb_bus")


def test_fabrications_are_dropped(monkeypatch, tmp_path):
    bad = json.loads(json.dumps(GOOD))
    bad["what_happened"] += [
        {"text": "Rack R77-M1 also failed.", "cites": ["E1"]},                 # host not in evidence/facts
        {"text": "This happens every 45 minutes.", "cites": ["E2"]},          # invented number
        {"text": "The fan controller is broken.", "cites": []},               # no citation
    ]
    bad["why"] += [{"text": "Disk is full.", "cites": ["E9"]}]                # unknown evidence id
    bad["recommended"].append({"card_id": "C9", "reason": "made up", "cites": ["E1"]})
    fake_llm(monkeypatch, bad)
    a = AdvisorAgent(cache=str(tmp_path / "c.json"), min_kept=0.3).run(state())["incidents"][0]["advice"]
    assert a["source"] == "llm"
    reasons = [d["reason"] for d in a["verdict"]["dropped"]]
    assert a["verdict"]["kept"] == 3 and len(reasons) == 5
    assert any("R77-M1" in r for r in reasons) and any("45" in r for r in reasons)
    assert "unknown card id" in reasons and reasons.count("no valid citation") == 2
    assert [p["card_id"] for p in a["recommended"]] == ["C1"]


def test_mostly_fabricated_falls_back_to_template(monkeypatch, tmp_path):
    bad = dict(GOOD, what_happened=[{"text": "Rack R77-M1 exploded.", "cites": ["E1"]}],
               why=[{"text": "Cosmic rays.", "cites": []}], what_next=[{"text": "Doom.", "cites": []}])
    fake_llm(monkeypatch, bad)
    a = AdvisorAgent(cache=str(tmp_path / "c.json")).run(state())["incidents"][0]["advice"]
    assert a["source"] == "template" and a["what_happened"]


def test_llm_down_gives_template(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "available", lambda model=None, timeout=3: (False, "ollama not reachable"))
    a = AdvisorAgent(cache=str(tmp_path / "c.json")).run(state())["incidents"][0]["advice"]
    assert a["source"] == "template" and "not reachable" in a["why_template"]
    assert all(st["cites"] for s in ("what_happened", "why", "what_next") for st in a[s])


def test_ask_uses_cards_and_citations(monkeypatch, tmp_path):
    fake_llm(monkeypatch, {"answer": [{"text": "The PLB error on R03-M0 is the likely cause.", "cites": ["E1"]}],
                           "cards": ["C1", "C7"], "followups": []})
    ans = AdvisorAgent(cache=str(tmp_path / "c.json")).ask(state(), "why did R03-M0 fail?")
    assert ans["source"] == "llm" and ans["cards"] == ["C1"] and ans["answer"][0]["cites"] == ["E1"]


def test_redaction_round_trip():
    r = Redactor()
    t = "login from 10.1.2.3:22 by user=alice mail bob@example.com path /home/alice/x"
    red = r.redact(t)
    assert "10.1.2.3" not in red and "alice" not in red and "bob@example.com" not in red
    assert r.redact("again 10.1.2.3") == "again <IP1>"
    assert r.restore(red) == t


def test_validate_numbers_allow_rounding():
    pack = [{"id": "E1", "line": "warned 22.7 min ahead"}]
    obj = {"what_happened": [{"text": "It was predicted about 23 min ahead.", "cites": ["E1"]}], "why": [], "what_next": []}
    assert validate(obj, pack, "", set())["kept"] == 1
