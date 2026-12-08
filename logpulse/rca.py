"""Root-cause tree helpers: readable template text, tidy layout (col/row per node) and an ASCII view.

A tree (inc["rca"]) has the incident's symptom(s) at depth 0 and candidate causes deeper; leaves are the root
candidates, each with an evidence share. Layout: symptom on the right, causes to the left; leaves get consecutive
lanes and every parent sits at the mean lane of its children. Several symptoms -> a forest, stacked.
"""
import re

_PRETTY = [(re.compile(r"\.{4,}"), " "),  # BGL pads messages with dots: drop the padding first
           (re.compile(r"<\*>"), "..."), (re.compile(r"<NUM>"), "N"), (re.compile(r"<HEX>"), "0x..."),
           (re.compile(r"<IP>"), "IP"), (re.compile(r"<BLK>"), "blk"), (re.compile(r"<PATH>"), "path"),
           (re.compile(r"(?:\.\.\.\s*){2,}"), "... ")]


def pretty(template):
    """Drain3 template -> readable text ("data <*> plb <*>" -> "data ... plb ...")."""
    s = template or ""
    for rx, rep in _PRETTY:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()


def children_map(nodes):
    kids = {n["id"]: [] for n in nodes}
    for n in nodes:
        if n.get("parent") is not None:
            kids[n["parent"]].append(n["id"])
    by_id = {n["id"]: n for n in nodes}
    for k in kids:  # best branch first, then by share / depth of evidence
        kids[k].sort(key=lambda c: (not by_id[c].get("best"), -(by_id[c].get("subtree_share") or 0)))
    return kids


def layout(rca):
    """Add col/lane to every node in place (col 0 = leftmost, lane = vertical slot). Returns (n_cols, n_lanes).
    (`row` on a node is its event row in the log, not a layout coordinate.)"""
    nodes = rca.get("nodes", [])
    if not nodes:
        return 0, 0
    by_id = {n["id"]: n for n in nodes}
    kids = children_map(nodes)
    # share of the leaves below each node, to order branches
    def sub(nid):
        n = by_id[nid]
        n["subtree_share"] = n.get("share") or 0.0
        for c in kids[nid]:
            n["subtree_share"] += sub(c)
        return n["subtree_share"]
    tops = [n["id"] for n in nodes if n.get("parent") is None]
    for t in tops:
        sub(t)
    kids = children_map(nodes)
    max_depth = max(n["depth"] for n in nodes)
    row = [0]

    def place(nid):
        n = by_id[nid]
        n["col"] = max_depth - n["depth"]
        if not kids[nid]:
            n["lane"] = float(row[0])
            row[0] += 1
        else:
            rows = [place(c) for c in kids[nid]]
            n["lane"] = sum(rows) / len(rows)
        return n["lane"]
    for t in sorted(tops, key=lambda t: (not by_id[t].get("best"), -by_id[t]["subtree_share"])):
        place(t)
    for n in nodes:
        n.pop("subtree_share", None)
    rca["cols"], rca["lanes"] = max_depth + 1, row[0]
    return max_depth + 1, row[0]


def ascii_tree(rca, width=80):
    """Symptom first, causes indented below it."""
    nodes = rca.get("nodes", [])
    if not nodes:
        return []
    by_id = {n["id"]: n for n in nodes}
    edge = {e["src"]: e for e in rca.get("edges", [])}
    kids = children_map(nodes)
    out = []

    def walk(nid, indent):
        n = by_id[nid]
        e = edge.get(nid)
        how = ""
        if e:
            lag = f'+{e["gap_s"]:.0f}s' if e.get("gap_s") is not None else "before"
            lift = f' {e["lift"]:.0f}x' if e.get("lift") else ""
            how = f'<- {lag}{lift} {e.get("label", "")}: '
        tail = ""
        if n.get("share") is not None:
            tail = f'  [root {n["share"]:.0%}' + (f' -> fix: {n["card"]["title"]}' if n.get("card") else "") + "]"
        mark = "*" if n.get("best") else " "
        ev = f' ({n["evidence_id"]})' if n.get("evidence_id") else ""
        label = n["label"][: max(20, width - len(how) - indent)]
        out.append(f'{" " * indent}{mark}{how}{label}{ev}{tail}')
        for c in kids[nid]:
            walk(c, indent + 4)
    for t in [n["id"] for n in nodes if n.get("parent") is None]:
        walk(t, 0)
    return out
