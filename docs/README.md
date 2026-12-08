# LogPulse – Parser + Detector agents (BGL, HDFS)

The first stage of LogPulse is a pipeline that reads logs continuously and raises a warning, with a reason, before a failure. This repository covers everything up to correlation:

```
Watchdogs / Replay -> Collector (SQLite) -> Parser agent (Drain3) -> Detector agent -> incidents
```

## Results (time-ordered 60/20/20 split; settings chosen on validation; test scored once)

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

Unsupervised detector (no labels): a window alerts when a template that appeared in under 1% of the training windows shows up (time mode: FATAL templates, or ERROR/FATAL when the log has no FATAL; session mode: any level), or when a session breaks a count invariant mined from training (e.g. `Received block` ×3 but `addStoredBlock` ×2). Isolation Forest and error trend only raise severity. In session mode WARN+ templates count as rare below 5% (chosen on full-HDFS validation), and an invariant is only checked once the session is old enough for both templates to be due (p95 of training delays): otherwise blocks written shortly before the log ends break `written == deleted` rules (full-HDFS F1 0.09 without this check).

Parser (Drain3) grouping accuracy on the Loghub-2k ground truth: BGL 0.969, HDFS 0.998, SSH 0.995, Apache 1.0.

Caveats:
- The supervised models need labelled past failures.
- On HDFS, the validation split could not separate the feature sets; test F1 ranges from 0.94 to 0.99 across them.
- Live HDFS-style sessions must be scored only once complete. Fragments of sessions produce false alarms.
- HDFS 2M-line run: only 6% of test blocks are complete inside the slice, and every missed anomaly is a truncated block whose failing events come later. On the complete blocks recall is 1.0.
- Remaining unsupervised HDFS false positives are one pattern, block re-replication: labelled anomalous in 68% of training and 79% of validation blocks but 23% of test blocks. No rule fixed before test can follow that label shift.
- BGL 1M-line run has only 27 anomalous test windows, so its F1 is noisy; the 60/20/20 rows use the whole dataset.

## Layout

```
logpulse/
  schema.py, formats.py, loaders.py   unified event schema; Loghub formats + generic sniffing loader; zip/tar streaming
  collector.py                        batched SQLite writer, heartbeats
  watchdogs/                          replay (any log as live), Windows Event Log, psutil usage, supervisor
  agents/parser_agent.py              Drain3 templates, masking, per-source presets, tags, new-pattern flag
  agents/detector_agent.py            windows/sessions; unsupervised (rare pattern + invariants; IF + trend corroborate) or supervised (saved model)
  features.py                         ids / semantic (levels, tags, words) / context / pattern-pair features
  preprocess.py                       raw archive -> structured.parquet, templates.csv, event_matrix, traces, Drain3 state
  train.py                            feature experiments + train/save models/<DATASET>_detector.joblib
  live.py                             live loop: SQLite -> parser -> detector -> anomalies table
  run_pipeline.py                     CLI: log -> report
  eval/                               metrics, BGL/HDFS eval, parser accuracy, model benchmark
models/                               trained BGL and HDFS detectors
Dataset/preprocessed/{BGL,HDFS}/      Drain3 state + templates the models depend on (raw data not included)
```

## Usage

```bash
pip install -r requirements-logpulse.txt
# raw Loghub data (BGL.zip, HDFS_v1.zip, ...) goes in Dataset/  — https://zenodo.org/records/8196385

python -m logpulse.run_pipeline --input Dataset/BGL.zip --max-lines 1000000                 # unsupervised
python -m logpulse.run_pipeline --input Dataset/BGL.zip --format BGL \
       --model models/BGL_detector.joblib --skip-lines 4090171                              # supervised, unseen tail
python -m logpulse.preprocess --datasets BGL HDFS                                           # rebuild preprocessed data
python -m logpulse.train --dataset BGL --experiments                                        # feature-set comparison
python -m logpulse.watchdogs.supervisor --replay Dataset/SSH.tar.gz --detect                # live watchdogs + replay
python -m logpulse.eval.parser_accuracy
python -m logpulse.eval.full_eval --dataset HDFS                                            # unsupervised, whole dataset
```
