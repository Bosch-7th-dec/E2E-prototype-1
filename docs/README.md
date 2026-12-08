# LogPulse – multi-agent log intelligence (BGL, HDFS)

LogPulse reads system logs and warns before a failure. For each incident it explains the likely cause with the log lines that show it, gives a risk estimate, and recommends ranked, risk-rated actions. A local LLM answers questions about the incidents, citing log lines.

```
Watchdogs / Replay -> Collector -> Parser -> Detector -> Correlator -> Predictor -> Recommender -> Advisor (NLP) -> API / dashboard
                                   Drain3    anomalies   root-cause    risk in      action cards    cited explanation
                                             + reason    tree          next 30 min  (playbook,RPN)  + Q&A (Ollama)
```

Every agent is `run(state) -> state` (`logpulse/agents/base.py`), so they chain in `logpulse/run_pipeline.py` and fit a LangGraph node as-is. Every claim carries **evidence ids (E1, E2, …) that resolve to real log lines**.

## Agents

| Agent | What it does | Output per incident |
|---|---|---|
| Parser (`parser_agent.py`) | Drain3 templates, masking, tags (memory, disk, network, …), new-pattern flag | template id per line |
| Detector (`detector_agent.py`) | Unsupervised: rare-pattern + count-invariant alerts, with Isolation Forest + error trend raising severity. Supervised: trained XGBoost. | incidents, severity, rule-based reason, evidence |
| Correlator (`correlator_agent.py`) | Lagged-lift graph between patterns and racks (30 s windows) with burst control and confounder pruning. **Multi-hypothesis root-cause tree** per incident: candidate causes ranked by evidence share; HDFS trees end in the missing lifecycle step. | `rca` tree, `causal` best chain |
| Predictor (`predictor_agent.py`) | XGBoost on 1-min windows (error trend, novelty, precursor patterns): P(failure starts within 30 min), ETA, drivers. Trained offline (`train_predictor.py`) or on the log itself. | `prediction` (lead time, drivers), current `risk` |
| Recommender (`recommender_agent.py` + `playbooks/playbook.json`) | Matches the root cause, causal path and symptoms against a validated playbook. Steps are tiered L0 observe / L1 reversible / L2 needs approval. Cards are ranked by FMEA RPN = severity × occurrence × detection. Repeat offenders escalate to L2. Preventive cards cover the current risk. | `actions`, fleet view |
| Advisor (`advisor_agent.py`) | Local LLM (Ollama, default `llama3.2:3b`, chosen by the bake-off below; JSON-schema output) explains what happened / why / what next and picks cards **by id only**. A deterministic check drops any statement without a valid citation or with hosts, numbers or quotes not in the evidence. A template fallback covers a missing, slow or invalid model. Input is redacted (IPs, users, emails). | `advice`, `/logpulse/ask` |

## Results (time-ordered splits; settings chosen on validation; test scored once)

### Detector

| Detector | Dataset | Precision | Recall | F1 |
|---|---|---|---|---|
| Supervised (XGBoost + new-pattern rule) | BGL test | 0.946 | 0.933 | 0.940 |
| Supervised, full pipeline on unseen log tail | BGL (623k lines) | 0.932 | 0.978 | 0.954 |
| Supervised | HDFS test | 1.000 | 0.977 | 0.988 |
| Supervised, full pipeline on unseen complete blocks | HDFS (115k blocks) | 1.000 | 0.995 | 0.997 |
| Unsupervised: rare FATAL pattern (q, level chosen on validation) | BGL test | 0.784 | 0.987 | 0.874 |
| Unsupervised, full pipeline, first 1M lines (was 0.57 with the ≥2-signal vote) | BGL | 0.489 | 0.815 | 0.611 |
| Unsupervised: count invariants + rare pattern (chosen on validation) | HDFS test | 0.775 | 1.000 | 0.873 |
| Unsupervised, full pipeline, first 2M lines (was 0.72 with Isolation Forest) | HDFS | 0.996 | 0.610 | 0.756 |
| Unsupervised, full pipeline on the **whole** log (`eval.full_eval`; ≥2-signal vote: 0.50) | BGL (4.7M lines, 8.7k test windows) | 0.729 | 0.933 | 0.819 |
| Unsupervised, full pipeline on the **whole** log (`eval.full_eval`) | HDFS (11.2M lines, 345k complete blocks) | 0.827 | 1.000 | 0.905 |
| *for reference:* Isolation Forest, threshold chosen on validation | BGL / HDFS test | 1.00 / 0.35 | 0.34 / 0.87 | 0.51 / 0.50 |

The unsupervised detector uses no labels. A window alerts when:
- a template that appeared in under 1% of the training windows shows up (time mode: FATAL templates, or ERROR/FATAL when the log has no FATAL; session mode: any level), or
- a session breaks a count invariant mined from training (e.g. `Received block` ×3 but `addStoredBlock` ×2).

Isolation Forest and the error trend only raise severity.

In session mode, WARN+ templates count as rare below 5% (chosen on full-HDFS validation). An invariant is only checked once the session is old enough for both templates to be due (p95 of training delays). Otherwise blocks written shortly before the log ends break `written == deleted` rules (full-HDFS F1 0.09 without this check).

Parser (Drain3) grouping accuracy on the Loghub-2k ground truth: BGL 0.969, HDFS 0.998, SSH 0.995, Apache 1.0.

### Predictor: "a failure starts within 30 min"
BGL, last 20% held out (1,358 h, 150 failure episodes). Only windows not already inside a failure are scored.

| | Episodes warned ahead | Median lead | False warnings / h |
|---|---|---|---|
| Predictor, balanced threshold | 29% | 21 min | 0.34 |
| Predictor, low-alarm threshold (shown as HIGH) | 9% | 21 min | 0.09 |
| Baseline: errors in last 15 min (tuned the same way) | 11% | 20 min | 0.09 |

Most BGL failures start suddenly. The Predictor catches recurrences (44% of episodes that follow another within 6 h are warned) but few fresh failures (10%); those are caught at onset by the Detector. Strongest precursors: node-card service actions (`EndServiceAction`, `Node card is not fully functional`, `ciodb has been restarted`), errors over the last hour, new patterns.

### Correlator / root-cause tree
No dataset has ground-truth root causes, so the checks are:
- synthetic tests: recovers a known cause and its lag, two independent causes with shares, and never makes a confounder or an error burst a root;
- roots must come before their symptoms.

| Run | Incidents with a tree | With a timed causal chain | Median root → symptom |
|---|---|---|---|
| BGL, first 1M lines | 23 / 23 | 15 | 6 s |
| Demo sample (60k lines) | 12 / 12 | 7 | |

Typical BGL chain: `data read plb error` → `d-cache parity error` → register dump. Typical HDFS chain: `writeBlock … IOException` → `addStoredBlock` seen 0×, expected 3×.

### Recommender
BGL unseen tail: 151 incidents → 265 cards (145 matched on the root cause or path, 115 on symptoms, 5 generic), 9 repeat-offender escalations. Every card cites at least one evidence line.

### Advisor
Bake-off (`eval.advisor_bench`, top 4 BGL + 4 HDFS incidents, no cache):

| Model | Explained by the LLM (rest: template) | Statements kept by the evidence check | Median latency (RTX 3070 Ti) |
|---|---|---|---|
| llama3.2:3b (default) | 8 / 8 | 76% (26 / 34) | 19 s |
| qwen2.5:3b | 4 / 8 | 53% (20 / 38) | 31 s* |

\*Qwen's run shared the GPU with a test run, so its latency is inflated; the quality columns are not affected. Every dropped statement lacked a valid citation (Qwen also returned one invalid JSON). No invented host or number got through the check. Pick the model with `OLLAMA_MODEL` or `--llm-model`. The repeated demo questions come from the answer cache, so they're instant.

## Quick start

```bash
pip install -r requirements-logpulse.txt
# raw Loghub data (BGL.zip, HDFS_v1.zip, ...) goes in Dataset/  – https://zenodo.org/records/8196385

# full pipeline on a log (format auto-detected); report with trees, predictions, cards
python -m logpulse.run_pipeline --input demo_logs/BGL_sample.log
python -m logpulse.run_pipeline --input Dataset/BGL.zip --max-lines 1000000
python -m logpulse.run_pipeline --input Dataset/HDFS_v1.zip --mode session --max-lines 2000000

# trained models on unseen BGL data
python -m logpulse.run_pipeline --input Dataset/BGL.zip --format BGL --skip-lines 3770000 \
       --predictor models/BGL_predictor.joblib            # (+ --model models/BGL_detector.joblib for supervised)

# LLM advisor (local): ollama pull llama3.2:3b
python -m logpulse.run_pipeline --input demo_logs/BGL_sample.log --advise --ask "what will fail next?"

# API for the dashboard (Longpulse_frontend calls http://127.0.0.1:8000)
uvicorn logpulse.server:app --port 8000

# training / evaluation
python -m logpulse.preprocess --datasets BGL HDFS        # rebuild Dataset/preprocessed
python -m logpulse.train --dataset BGL --experiments     # detector feature-set comparison; without the flag: train + save
python -m logpulse.train_predictor --dataset BGL         # predictor + test report vs baseline
python -m logpulse.eval.full_eval --dataset HDFS         # unsupervised detector, whole dataset
python -m logpulse.eval.parser_accuracy
python -m logpulse.eval.advisor_bench --models qwen2.5:3b llama3.2:3b
python -m logpulse.seq_model --dataset HDFS              # DeepLog-style LSTM (optional, needs torch)
python -m logpulse.watchdogs.supervisor --replay Dataset/SSH.tar.gz --detect   # live watchdogs + replay
python -m pytest tests                                   # 21 tests
```

LLM settings (optional `.env` in the repo root): `LLM_PROVIDER=ollama` (default) with `OLLAMA_MODEL=llama3.2:3b` (default), or `LLM_PROVIDER=openai` with `API_BASE_URL`, `API_KEY` and `API_MODEL` for any OpenAI-compatible endpoint. With no model, the Advisor uses its template text, so the pipeline never needs an LLM.

## Layout

```
logpulse/
  agents/              parser, detector, correlator, predictor, recommender, advisor (+ base.py)
  playbooks/           playbook.json – remediation steps (validated at load)
  evidence.py          evidence pack (E# ids) + facts shared by recommender, advisor and UI
  rca.py               root-cause tree layout + ASCII view
  llm.py, redact.py    Ollama / OpenAI-compatible JSON client; redaction before any prompt
  server.py            FastAPI: /logpulse/analyze, /logpulse/ask
  frontend_adapter.py  pipeline state -> dashboard JSON
  run_pipeline.py      CLI: log -> report
  schema.py, formats.py, loaders.py   unified event schema; Loghub formats + generic sniffing loader; zip/tar streaming
  preprocess.py, features.py, train.py, train_predictor.py, seq_model.py
  watchdogs/, collector.py, live.py   live sources (Windows Event Log, psutil, replay) -> SQLite -> agents
  eval/                metrics, BGL/HDFS eval, full-dataset eval, parser accuracy, model benchmark, advisor bake-off
models/                BGL/HDFS detectors, BGL predictor, HDFS LSTM
Dataset/preprocessed/{BGL,HDFS}/   Drain3 state + templates the models depend on (raw data not included)
demo_logs/             BGL_sample.log (60k lines) for the dashboard demo
tests/                 synthetic tests for correlator, predictor, recommender, advisor
```

## Caveats
- Root-cause edges mean "came before, more often than chance", not proven cause. Shares are evidence shares among the candidates found, not probabilities.
- The supervised models need labelled past failures. Unsupervised mode needs no labels.
- On HDFS, the validation split could not separate the feature sets; test F1 ranges from 0.94 to 0.99 across them.
- Live HDFS-style sessions must be scored only once complete; fragments of sessions produce false alarms. Their risk is the Detector's score: the Predictor forecasts time-based logs only.
- HDFS 2M-line run: only 6% of test blocks are complete inside the slice, and every missed anomaly is a truncated block whose failing events come later. On the complete blocks recall is 1.0.
- Remaining unsupervised HDFS false positives are one pattern, block re-replication: labelled anomalous in 68% of training and 79% of validation blocks but 23% of test blocks. No rule fixed before test can follow that label shift.
- BGL 1M-line run has only 27 anomalous test windows, so its F1 is noisy; the 60/20/20 rows use the whole dataset.
- Playbook steps are generic operator actions (and standard Hadoop commands). Review them for a real site.
