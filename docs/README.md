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
| Unsupervised (Isolation Forest + error trend + new pattern) | BGL, ≥2 signals | 0.58 | 0.56 | 0.57 |
| Unsupervised Isolation Forest | HDFS | 0.99 | 0.57 | 0.72 |

Parser (Drain3) grouping accuracy on the Loghub-2k ground truth: BGL 0.969, HDFS 0.998, SSH 0.995, Apache 1.0.

Caveats:
- The supervised models need labelled past failures.
- On HDFS, the validation split could not separate the feature sets; test F1 ranges from 0.94 to 0.99 across them.
- Live HDFS-style sessions must be scored only once complete. Fragments of sessions produce false alarms.

## Layout

```
logpulse/
  schema.py, formats.py, loaders.py   unified event schema; Loghub formats + generic sniffing loader; zip/tar streaming
  collector.py                        batched SQLite writer, heartbeats
  watchdogs/                          replay (any log as live), Windows Event Log, psutil usage, supervisor
  agents/parser_agent.py              Drain3 templates, masking, per-source presets, tags, new-pattern flag
  agents/detector_agent.py            windows/sessions; unsupervised (IF + trend + new pattern) or supervised (saved model)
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
```
