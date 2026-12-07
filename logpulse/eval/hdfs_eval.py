"""HDFS benchmark: session (block id) F1 vs baselines.

    python -m logpulse.eval.hdfs_eval                      # first 2M lines (~108k block sessions)
"""
import argparse

from ..run_pipeline import run
from .metrics import score_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Dataset/HDFS_v1.zip")
    ap.add_argument("--max-lines", type=int, default=2_000_000)
    ap.add_argument("--clean-train", action="store_true")
    a = ap.parse_args()
    st = run(a.input, "HDFS", max_lines=a.max_lines, mode="session", clean_train=a.clean_train, verbose=False)
    w = st["windows"]
    print(f"HDFS {len(st['events']):,} lines, {len(st['templates'])} templates, {len(w):,} block sessions, "
          f"{'semi-supervised (clean train)' if a.clean_train else 'unsupervised'}; timing {st['timing']}\n")
    print(score_table(w).drop(index=["  error trend only", "baseline: error-count > p99"]).to_string())


if __name__ == "__main__":
    main()
