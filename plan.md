# LogPulse – Build Plan

Bosch BGSW AI Innovation Hackathon · VIT Chennai · 7–8 Dec 2026
Design rationale: LogPulse – Workflow & Design Rationale (Claude Doc)

## Goal

Warn before a failure, explain why, and recommend risk-rated fixes, using a multi-agent pipeline over logs and system metrics.

Pipeline:

```
Watchdogs / Replay → Collector → Parser → Detector → Correlator → Predictor → Advisor → Skeptic → Dashboard
```

- Local, no LLM: Watchdogs, Collector, Parser, Detector, Correlator, Predictor
- LLM (external API, Ollama fallback): Advisor, Skeptic
- Orchestration: LangGraph

## Must-ship (from the brief)

- [ ] Working prototype (Web + Docker)
- [ ] 3–5+ agents (we have 7)
- [ ] Dashboard: events, predictions, risks
- [ ] Prediction with explanation (why + what next)
- [ ] ≤ 5 min presentation

Stretch: evidence graph RCA · time to failure · natural-language query · service health & risk view · LangGraph

## Repo layout

```
logpulse/
  watchdogs/
    eventlog_wd.py      # Get-WinEvent poll, every 10 s
    usage_wd.py         # psutil, every 2 s, top-5 processes
    hwinfo_wd.py        # tail HWiNFO64 CSV, every 2 s
    health_wd.py        # Reliability Monitor, battery, SSD, hourly
    replay_wd.py        # stream Loghub files as live
    supervisor.py       # heartbeats, restart, self-overhead
  collector.py          # unified schema -> SQLite, UTC, 10 s windows
  parsers/              # one loader per dataset -> unified schema
  agents/
    parser_agent.py     # Drain3
    detector_agent.py   # Isolation Forest + error-rate trend + new-event rule + explained spikes
    correlator_agent.py # lagged lift / Granger / PCMCI -> causal graph
    predictor_agent.py  # graph propagation + XGBoost time-to-incident
    advisor_agent.py    # LLM + RAG, redacted input
    skeptic_agent.py    # evidence check
  graph.py              # LangGraph wiring
  fault_inject/         # cpu_stress, mem_leak, disk_fill, spooler_toggle
  rag/                  # runbooks, event-ID docs, past incidents
  app.py                # Streamlit dashboard
  api.py                # FastAPI
  Dockerfile
  eval/                 # F1, lead time, false alarms, overhead
```

Unified schema: `timestamp (UTC), source, host, component, level, template_id, message, metrics..., label`

## Data

| Dataset | Use |
|---|---|
| Own laptop (Event Viewer, psutil, HWiNFO) | Live demo, causal graph, fault injection |
| BGL | Labeled F1 score, multi-node correlation |
| HDFS v1 | Standard Detector benchmark |
| OpenStack | Multi-service root cause |
| Linux, OpenSSH | Brute-force / security scenario |
| Mac | Thermal + memory pressure lines |
| Android v1 | Normal-behaviour baseline |
| Windows (Loghub) | CBS update logs only, extra |

Note: Loghub Windows is CBS.log, not Event Viewer. Live export is the real Windows source.

## Phase 0 – Setup (30 min)

- [ ] Confirm with mentor: single host OK or multi-node expected? Data provided? LLM API allowed? Templates allowed?
- [ ] Download BGL, HDFS v1, OpenStack, Linux, Mac, Android v1, OpenSSH (Zenodo 8196385)
- [ ] `conda activate bosch`, `pip install drain3 langgraph networkx statsmodels tigramite psutil pywin32`
- [ ] Start HWiNFO64 with CSV logging at 2 s
- [ ] `.env` with API key; check Ollama runs

## Phase 1 – Data in (Day 1, ~3 h)

- [ ] Watchdogs: eventlog, usage, hwinfo writing to SQLite
- [ ] Supervisor with heartbeat + overhead logging
- [ ] Replay watchdog for Loghub files
- [ ] Loaders: BGL, HDFS, OpenSSH, Linux, Mac, Android → unified schema
- [ ] Drain3 parser agent; check templates against Loghub 2k ground truth

Done when: one SQLite table holds live + replayed events with template IDs.

## Phase 2 – Detect + correlate (Day 1, ~4 h)

- [ ] Windowing (10 s / 1 min) → template counts + metric features
- [ ] Detector: Isolation Forest + error-rate trend + new-event rule
- [ ] Explained spikes: suppress if a known heavy process explains it
- [ ] Correlator: lagged co-occurrence lift on top 20–30 signals → NetworkX DiGraph with lag on edges
- [ ] Domain prior edges (heat → throttling → latency, WHEA → BugCheck)
- [ ] Root-cause backtrack function
- [ ] BGL F1 vs count-vector / new-event baselines

Done when: an injected fault shows up as an anomaly with a causal path.

## Phase 3 – Predict + inject (Day 1 night / Day 2 early, ~3 h)

- [ ] Fault scripts: CPU stress, memory leak, disk fill, Print Spooler stop/start (all reversible)
- [ ] Log injection timestamps as labels; mark confirmed edges
- [ ] Predictor: forward propagation (probability + lead time) + XGBoost "incident in next N min"
- [ ] What-if: inject a hypothetical node, return cascade timeline
- [ ] Measure lead time and false alarms per hour

Done when: dashboard says "X% chance of hang in ~N min" before the injected failure lands.

## Phase 4 – LLM agents + orchestration (Day 2, ~3 h)

- [ ] Redaction (users, hostnames, IPs, paths)
- [ ] Advisor: prompt with anomaly window + causal path + ≤20 evidence lines; RAG over runbooks + event-ID docs
- [ ] Action cards: benefit, risk, reversibility, skill, tier L0/L1/L2, safer alternative; FMEA RPN ranking
- [ ] Skeptic: drop claims without a cited log line / metric window
- [ ] Incident batching (one LLM call per cascade)
- [ ] LangGraph wiring of all agents; Ollama fallback

## Phase 5 – Dashboard + packaging (Day 2, ~2 h)

- [ ] Streamlit: live timeline, anomaly flags, component health + RPN, evidence graph, action cards, what-if panel, chat
- [ ] FastAPI `/predict`, `/ask`, `/health`
- [ ] Dockerfile builds and runs
- [ ] Feature freeze by mid-day Day 2

## Phase 6 – Pitch (Day 2, last 2 h)

- [ ] Fill results: BGL F1 vs baselines, lead time, false alarms/h, overhead %, LLM calls per incident
- [ ] Record backup demo video
- [ ] Slides: problem → live injection → evidence graph → action cards → chat → results → impact
- [ ] Rehearse 3× under 5 min
- [ ] Prep Q&A: baseline, FP vs FN, unseen data, Bosch deployment, next 3 months

## Team split (adjust to team size)

| Role | Owns |
|---|---|
| A – Data | Watchdogs, supervisor, loaders, Drain3, fault injection |
| B – ML | Detector, Correlator, Predictor, evaluation |
| C – Agents + UI | LangGraph, Advisor, Skeptic, RAG, dashboard, Docker, slides |

## Cut order if behind

1. HWiNFO watchdog
2. PCMCI (keep lagged lift)
3. What-if panel
4. Android / Mac replay
5. Docker (keep Streamlit web app)

Never cut: live injection demo, evidence graph, action cards, BGL score.

## Risks

| Risk | Fallback |
|---|---|
| Internet down | Ollama; datasets pre-downloaded |
| Live demo fails | Backup video |
| Admin rights missing | Skip HWiNFO/some channels; psutil + System/Application logs |
| Correlator too slow | Top 20 signals, 1-min windows |
| Unlabeled data | Weak labels + injected faults; F1 from BGL/HDFS |
