"""Parser agent check: Drain3 grouping accuracy vs Loghub-2k hand-labelled templates.

    python -m logpulse.eval.parser_accuracy            # downloads the small *_2k CSVs once into Dataset/loghub2k/

Grouping accuracy (Zhu et al., ICSE-SEIP'19): a line counts as correct only if the set of lines in its
predicted group is exactly the set of lines in its ground-truth group.
"""
import os
import urllib.request
from collections import defaultdict

import pandas as pd

from ..agents.parser_agent import ParserAgent

URL = "https://raw.githubusercontent.com/logpai/loghub/master/{d}/{d}_2k.log_structured.csv"
DATASETS = ["BGL", "HDFS", "OpenStack", "OpenSSH", "Linux", "Mac", "Android", "Apache"]
CACHE = os.path.join("Dataset", "loghub2k")


def load(name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}_2k.log_structured.csv")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(d=name), path)
    return pd.read_csv(path)


def grouping_accuracy(truth, pred):
    t_groups, p_groups = defaultdict(set), defaultdict(set)
    for i, (t, p) in enumerate(zip(truth, pred)):
        t_groups[t].add(i)
        p_groups[p].add(i)
    correct = sum(len(members) for members in p_groups.values()
                  if t_groups[truth[next(iter(members))]] == members)
    return correct / len(truth)


def main():
    rows = []
    for name in DATASETS:
        try:
            df = load(name)
        except Exception as exc:  # offline: skip what is not cached
            print(f"{name}: skipped ({exc})")
            continue
        agent = ParserAgent()
        events = [{"source": name, "content": str(c), "level": "INFO", "ts": None} for c in df["Content"]]
        for e in events:
            agent.parse_event(e)
        pred = [e["template_id"] for e in events]
        acc = grouping_accuracy(list(df["EventId"]), pred)
        rows.append({"dataset": name, "grouping_accuracy": round(acc, 3),
                     "true_templates": df["EventId"].nunique(), "drain3_templates": len(set(pred))})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
