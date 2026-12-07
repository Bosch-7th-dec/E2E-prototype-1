"""BGL benchmark: window F1 vs baselines, lead time, false alarms/hour.

    python -m logpulse.eval.bgl_eval                       # first 1M lines, unsupervised
    python -m logpulse.eval.bgl_eval --max-lines 2000000 --clean-train
"""
import argparse

from ..run_pipeline import run
from .metrics import lead_and_false_alarms, score_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Dataset/BGL.zip")
    ap.add_argument("--max-lines", type=int, default=1_000_000)
    ap.add_argument("--window", default="5min")
    ap.add_argument("--clean-train", action="store_true")
    a = ap.parse_args()
    st = run(a.input, "BGL", max_lines=a.max_lines, window=a.window, clean_train=a.clean_train, verbose=False)
    w = st["windows"]
    print(f"BGL {len(st['events']):,} lines, {len(st['templates'])} templates, {len(w):,} windows of {a.window}, "
          f"{'semi-supervised (clean train)' if a.clean_train else 'unsupervised'}; timing {st['timing']}\n")
    print(score_table(w).to_string())
    print("\n", lead_and_false_alarms(w, st["incidents"]))


if __name__ == "__main__":
    main()
