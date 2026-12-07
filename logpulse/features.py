"""Window/session features shared by training (train.py) and the live Detector agent.

Everything is derived from two things the pipeline always has:
    counts   DataFrame  rows = windows or sessions, columns = int template ids, values = line counts
    tpl      DataFrame  index = int template id, columns: template (text), tag, level
plus per-row n_lines / n_err / start.

Feature groups
    ids       log1p count per known template id (fitted on training)        -> exact known patterns
    semantic  log1p counts per level, per tag, and per word of the template -> generalises to NEW patterns
    volume    log1p n_lines, n_err, error ratio, distinct templates
    context   (time mode) previous window's volume/levels, errors in the last 3 windows, gap since last window
    pairs     (session mode) counts of consecutive template pairs (a -> b) + how many pairs were never seen
"""
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LEVELS = ["TRACE", "DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
TAGS = ["thermal", "power", "memory", "disk", "auth", "network", "kernel", "app"]
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")
_MASKS = {"NUM", "HEX", "IP", "BLK", "UUID", "PATH", "NODE"}


def template_words(text):
    return [w.lower() for w in _WORD.findall(str(text)) if w not in _MASKS]


def templates_from_csv(path):
    """templates.csv (preprocess.py) -> tpl frame. Level = the level most of the template's lines have."""
    t = pd.read_csv(path).set_index("template_id")
    lvl_cols = [c for c in t.columns if c.startswith("n_") and c[2:] in LEVELS]
    level = t[lvl_cols].fillna(0).idxmax(axis=1).str[2:] if lvl_cols else t["worst_level"]
    return pd.DataFrame({"template": t["template"], "tag": t["tag"], "level": level})


def templates_from_catalogue(catalogue):
    """ParserAgent catalogue ({"SRC:12": {...}}) -> tpl frame indexed by int id."""
    rows = {}
    for tid, c in catalogue.items():
        lv = c["levels"].most_common(1)[0][0] if c.get("levels") else c.get("worst_level", "INFO")
        rows[int(str(tid).rsplit(":", 1)[1])] = {"template": c["template"], "tag": c.get("tag", "app"), "level": lv}
    return pd.DataFrame.from_dict(rows, orient="index")


@dataclass
class FeatureSpec:
    columns: list                       # known template ids (from training)
    vocab: list                         # words used as features
    context: bool = True
    groups: tuple = ("ids", "semantic", "volume", "context")
    names: list = field(default_factory=list)
    pairs: list = field(default_factory=list)       # top consecutive template pairs (session mode)
    pair_set: frozenset = frozenset()               # every pair seen in training

    @classmethod
    def fit(cls, counts_train, tpl, top_words=400, context=True, groups=("ids", "semantic", "volume", "context"),
            traces_train=None, top_pairs=300):
        columns = [int(c) for c in counts_train.columns[counts_train.sum(axis=0).to_numpy() > 0]]
        weight = counts_train.sum(axis=0)
        words = Counter()
        for tid, n in weight.items():
            if n > 0 and tid in tpl.index:
                for w in set(template_words(tpl.at[tid, "template"])):
                    words[w] += 1  # document frequency over templates, not line volume
        vocab = [w for w, _ in words.most_common(top_words)]
        spec = cls(columns=columns, vocab=vocab, context=context, groups=tuple(groups))
        if "pairs" in groups and traces_train is not None:
            pc = Counter()
            for seq in traces_train:
                pc.update(set(zip(seq, seq[1:])))
            spec.pairs = [p for p, _ in pc.most_common(top_pairs)]
            spec.pair_set = frozenset(pc)
        return spec

    def transform(self, counts, stats, tpl, traces=None):
        """counts: rows x int template ids; stats: same rows with n_lines, n_err, start (sorted by start)."""
        counts = counts.copy()
        counts.columns = [int(c) for c in counts.columns]
        blocks, names = [], []
        if "ids" in self.groups:
            ids = counts.reindex(columns=self.columns, fill_value=0).to_numpy(dtype=float)
            blocks.append(np.log1p(ids))
            names += [f"E{c}" for c in self.columns]
        if "semantic" in self.groups or "context" in self.groups:
            known = [c for c in counts.columns if c in tpl.index]
            C = counts[known].to_numpy(dtype=float)
            lv = tpl.loc[known, "level"].to_numpy()
            tg = tpl.loc[known, "tag"].to_numpy()
            level_counts = np.stack([C[:, lv == L].sum(axis=1) for L in LEVELS], axis=1)
        if "semantic" in self.groups:
            tag_counts = np.stack([C[:, tg == T].sum(axis=1) for T in TAGS], axis=1)
            widx = {w: i for i, w in enumerate(self.vocab)}
            W = np.zeros((len(known), len(self.vocab)))
            for r, tid in enumerate(known):
                for w in template_words(tpl.at[tid, "template"]):
                    if w in widx:
                        W[r, widx[w]] += 1
            blocks += [np.log1p(level_counts), np.log1p(tag_counts), np.log1p(C @ W)]
            names += [f"level:{L}" for L in LEVELS] + [f"tag:{T}" for T in TAGS] + [f"word:{w}" for w in self.vocab]
        n_lines = stats["n_lines"].to_numpy(dtype=float)
        n_err = stats["n_err"].to_numpy(dtype=float)
        if "volume" in self.groups:
            blocks.append(np.stack([np.log1p(n_lines), np.log1p(n_err), n_err / np.maximum(n_lines, 1),
                                    np.log1p((counts.to_numpy() > 0).sum(axis=1))], axis=1))
            names += ["n_lines", "n_err", "err_ratio", "n_unique"]
        if "context" in self.groups and self.context:
            base = np.log1p(np.column_stack([n_lines, n_err, level_counts[:, 5], level_counts[:, 4]]))
            prev = np.vstack([np.zeros((1, base.shape[1])), base[:-1]])
            err3 = pd.Series(n_err).shift(1).rolling(3, min_periods=1).sum().fillna(0).to_numpy()
            start = pd.to_datetime(stats["start"]).to_numpy()
            gap = np.concatenate([[0.0], np.diff(start).astype("timedelta64[s]").astype(float) / 60])
            blocks += [prev, np.column_stack([np.log1p(err3), np.log1p(np.maximum(gap, 0))])]
            names += ["prev:n_lines", "prev:n_err", "prev:FATAL", "prev:ERROR", "err_last3", "gap_min"]
        if "pairs" in self.groups and traces is not None:
            pidx = {p: i for i, p in enumerate(self.pairs)}
            P = np.zeros((len(traces), len(self.pairs) + 2))
            for r, seq in enumerate(traces):
                for p in zip(seq, seq[1:]):
                    if p in pidx:
                        P[r, pidx[p]] += 1
                    if p not in self.pair_set:
                        P[r, -2] += 1
                P[r, -1] = len(seq)
            blocks.append(np.log1p(P))
            names += [f"pair:{a}>{b}" for a, b in self.pairs] + ["pairs_unseen", "seq_len"]
        self.names = names
        return np.hstack(blocks)
