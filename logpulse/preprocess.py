"""Build the preprocessed datasets: raw Loghub archives -> structured lines, templates, event matrices.

    python -m logpulse.preprocess                          # all datasets (except Windows CBS), full size
    python -m logpulse.preprocess --datasets BGL HDFS --max-lines 1000000

Output, per dataset, in Dataset/preprocessed/<Name>/ :
    structured.parquet    one row per log line: line_no, ts, host, component, level, template_id, is_new,
                          label, session, content
    templates.csv         template_id, template, tag, worst_level, count, first_seen, level counts
    event_matrix.parquet  one row per time window (or session): start, end, n_lines, n_err, n_new, label,
                          E<template_id> counts            <- what the Detector agent consumes
    event_traces.parquet  session datasets only: session, label, start, n_lines, trace (template ids in order)
    drain3_<Name>.bin     Drain3 state, so the Parser agent reproduces the same template ids at runtime
    meta.json             source file, format, sizes, label stats, timing

Streams in chunks, so the full BGL (4.7M lines) and HDFS (11M lines) fit in a few GB of RAM.
"""
import argparse
import itertools
import json
import os
import time
from collections import defaultdict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .agents.parser_agent import ParserAgent
from .loaders import iter_events

DATA_DIR = "Dataset"
OUT_DIR = os.path.join(DATA_DIR, "preprocessed")

# name -> (archive, format, grouping)   grouping: "time" = fixed windows, "session" = block / instance id
DATASETS = {
    "BGL": ("BGL.zip", "BGL", "time"),
    "HDFS": ("HDFS_v1.zip", "HDFS", "session"),
    "OpenStack": ("OpenStack.tar.gz", "OpenStack", "session"),
    "SSH": ("SSH.tar.gz", "SSH", "time"),
    "Linux": ("Linux.tar.gz", "Linux", "time"),
    "Mac": ("Mac.tar.gz", "Mac", "time"),
    "Apache": ("Apache.tar.gz", "Apache", "time"),
    "Android": ("Android_v1.zip", "Android", "time"),
}

SCHEMA = pa.schema([
    ("line_no", pa.int64()), ("ts", pa.timestamp("us")), ("host", pa.string()), ("component", pa.string()),
    ("level", pa.string()), ("template_id", pa.int32()), ("is_new", pa.bool_()), ("label", pa.int8()),
    ("session", pa.string()), ("content", pa.string()),
])
ERR = {"ERROR", "FATAL"}


def _chunks(it, n):
    while True:
        block = list(itertools.islice(it, n))
        if not block:
            return
        yield block


def preprocess(name, window="5min", max_lines=None, chunk=200_000, data_dir=DATA_DIR, out_dir=OUT_DIR):
    archive, fmt, grouping = DATASETS[name]
    src = os.path.join(data_dir, archive)
    dst = os.path.join(out_dir, name)
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    parser, stats = ParserAgent(), {}
    writer = pq.ParquetWriter(os.path.join(dst, "structured.parquet"), SCHEMA, compression="zstd")
    count_parts, stat_parts = [], []
    traces = defaultdict(list) if grouping == "session" else None
    line_no = 0
    try:
        for block in _chunks(iter_events(src, fmt, name, max_lines, stats=stats), chunk):
            for e in block:
                parser.parse_event(e)
            df = pd.DataFrame({
                "line_no": range(line_no, line_no + len(block)),
                "ts": pd.to_datetime([e["ts"] for e in block]).astype("datetime64[us]"),
                "host": [e["host"] for e in block],
                "component": [e["component"] for e in block],
                "level": [e["level"] for e in block],
                "template_id": [int(e["template_id"].rsplit(":", 1)[1]) for e in block],
                "is_new": [bool(e["is_new"]) for e in block],
                "label": pd.array([e["label"] for e in block], dtype="Int8"),
                "session": [e["session"] for e in block],
                "content": [e["content"] for e in block],
            })
            line_no += len(block)
            writer.write_table(pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False))

            part = df[df["session"] != ""] if grouping == "session" else df
            key = part["session"] if grouping == "session" else part["ts"].dt.floor(window)
            part = part.assign(win=key.to_numpy(), is_err=part["level"].isin(ERR))
            count_parts.append(part.groupby(["win", "template_id"]).size())
            stat_parts.append(part.groupby("win").agg(
                start=("ts", "min"), end=("ts", "max"), n_lines=("ts", "size"), n_err=("is_err", "sum"),
                n_new=("is_new", "sum"), label=("label", "max")))
            if traces is not None:
                for s, t in zip(part["session"].to_numpy(), part["template_id"].to_numpy()):
                    traces[s].append(int(t))
            print(f"  {name}: {line_no:,} lines, {len(parser.catalogue)} templates, {time.time() - t0:.0f}s",
                  flush=True)
    finally:
        writer.close()

    # Drain3 state: the Parser agent loads this (state_dir=dst) so live template ids match the trained model
    from drain3.file_persistence import FilePersistence
    miner = parser.miners[name]
    miner.persistence_handler = FilePersistence(os.path.join(dst, f"drain3_{name}.bin"))
    miner.save_state("preprocess")

    # templates
    cat = parser.finalize_catalogue()
    tpl = pd.DataFrame([{
        "template_id": int(c["template_id"].rsplit(":", 1)[1]), "template": c["template"], "tag": c["tag"],
        "worst_level": c["worst_level"], "count": c["count"], "first_seen": c["first_seen"],
        **{f"n_{lvl}": n for lvl, n in c["levels"].items()},
    } for c in cat.values()]).sort_values("count", ascending=False)
    tpl.to_csv(os.path.join(dst, "templates.csv"), index=False)

    # event matrix (windows/sessions x templates)
    counts = pd.concat(count_parts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    counts.columns = [f"E{c}" for c in counts.columns]
    st = pd.concat(stat_parts).groupby(level=0).agg(
        {"start": "min", "end": "max", "n_lines": "sum", "n_err": "sum", "n_new": "sum", "label": "max"})
    matrix = st.join(counts).sort_values("start")
    matrix.index.name = "session" if grouping == "session" else "window"
    matrix = matrix.reset_index()
    if grouping == "time":
        matrix["window"] = matrix["window"].astype("datetime64[us]")
    matrix.to_parquet(os.path.join(dst, "event_matrix.parquet"), compression="zstd", index=False)

    # traces (session datasets): the ordered pattern sequence of each block / instance
    if traces is not None:
        tr = pd.DataFrame({"session": list(traces.keys()),
                           "trace": [" ".join(map(str, v)) for v in traces.values()]})
        tr = tr.merge(st[["label", "start", "n_lines"]], left_on="session", right_index=True)
        tr[["session", "label", "start", "n_lines", "trace"]].sort_values("start").to_parquet(
            os.path.join(dst, "event_traces.parquet"), compression="zstd", index=False)

    lab = matrix["label"].dropna()
    meta = {
        "dataset": name, "source_file": archive, "format": stats.get("format"), "grouping": grouping,
        "window": window if grouping == "time" else "session id", "lines": line_no,
        "unparsed_lines": stats.get("unparsed_lines"), "templates": len(tpl),
        "rows_in_event_matrix": len(matrix),
        "labelled": bool(len(lab)), "anomalous_rows": int((lab > 0).sum()) if len(lab) else None,
        "anomalous_lines": int(pd.read_parquet(os.path.join(dst, "structured.parquet"), columns=["label"])["label"]
                               .fillna(0).astype(int).sum()) if len(lab) else None,
        "time_span": [str(matrix["start"].min()), str(matrix["end"].max())],
        "max_lines": max_lines, "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(dst, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--max-lines", type=int, help="cap per dataset (default: whole file)")
    ap.add_argument("--window", default="5min", help="time window for the event matrix")
    a = ap.parse_args()
    summary = []
    for name in a.datasets:
        print(f"== {name}", flush=True)
        summary.append(preprocess(name, a.window, a.max_lines))
    cols = ["dataset", "lines", "templates", "grouping", "rows_in_event_matrix", "anomalous_rows", "seconds"]
    print("\n" + pd.DataFrame(summary)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
