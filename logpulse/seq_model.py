"""DeepLog-style next-pattern LSTM for session logs (HDFS block ids). Unsupervised: labels are never used.

The model reads a session's template ids in order and predicts the next one. A normal session is predictable;
a failing one takes turns the model ranks low (an unusual retry, a missing step, an error branch).
Per session we keep the rank of every true next template; "misses at g" = steps whose true template was not
in the model's top-g guesses. Runs on the GPU when torch sees one (an RTX 3070 Ti trains HDFS in ~1 min).

    python -m logpulse.seq_model --dataset HDFS          # train on the first 60% of sessions, save models/HDFS_seq_lstm.pt

Training is "self-cleaned": sessions the rule detector (rare pattern / count invariant) already flags are left out,
still without labels. Trained on everything instead, the LSTM learns the ~3% failure branches as normal turns
(HDFS test F1 0.22); self-cleaned, its max-NLL score reaches F1 0.87, level with the rules but not above them.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

PAD, BOS, EOS, UNK, OFFSET = 0, 1, 2, 3, 4
PRE = os.path.join("Dataset", "preprocessed")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NextPattern(nn.Module):
    def __init__(self, vocab, emb=32, hidden=128, layers=2):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h)


def encode(seq, vocab, max_len):
    """template ids -> (input, target): input = BOS + seq, target = seq + EOS (truncated to max_len steps)."""
    s = [t + OFFSET if t + OFFSET < vocab else UNK for t in seq[:max_len]]
    return [BOS] + s, s + [EOS]


def _batches(seqs, vocab, max_len, batch, order):
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        pairs = [encode(seqs[i], vocab, max_len) for i in idx]
        L = max(len(a) for a, _ in pairs)
        X = np.zeros((len(idx), L), np.int64)
        Y = np.zeros((len(idx), L), np.int64)
        for r, (a, b) in enumerate(pairs):
            X[r, :len(a)], Y[r, :len(b)] = a, b
        yield idx, torch.from_numpy(X), torch.from_numpy(Y)


def train(seqs, vocab, epochs=3, batch=512, max_len=200, lr=2e-3, seed=42, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    model = NextPattern(vocab).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD)
    lengths = np.array([len(s) for s in seqs])
    for ep in range(epochs):
        t0, tot, n = time.time(), 0.0, 0
        # bucket by length (fast, little padding), shuffle bucket order
        order = np.argsort(lengths + rng.random(len(lengths)))
        chunks = [order[k:k + batch] for k in range(0, len(order), batch)]
        rng.shuffle(chunks)
        model.train()
        for idx, X, Y in _batches(seqs, vocab, max_len, batch, np.concatenate(chunks)):
            X, Y = X.to(dev, non_blocking=True), Y.to(dev, non_blocking=True)
            loss = lossf(model(X).reshape(-1, vocab), Y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        if verbose:
            print(f"  epoch {ep + 1}/{epochs}: loss {tot / n:.4f}  ({time.time() - t0:.1f}s on {dev})")
    return model


@torch.no_grad()
def ranks(model, seqs, max_len=200, batch=2048):
    """Per session: array of ranks (0 = model's top guess) of each true next template, EOS included."""
    dev = next(model.parameters()).device
    model.eval()
    out = [None] * len(seqs)
    order = np.argsort([len(s) for s in seqs])
    for idx, X, Y in _batches(seqs, model.vocab, max_len, batch, order):
        logits = model(X.to(dev))
        Yd = Y.to(dev)
        true = logits.gather(-1, Yd.clamp(min=0).unsqueeze(-1))
        rk = (logits > true).sum(-1).cpu().numpy()
        mask = (Y != PAD).numpy()
        for r, i in enumerate(idx):
            out[i] = rk[r][mask[r]]
    return out


def misses(rank_list, gs=range(1, 21)):
    """Matrix sessions x len(gs): number of steps whose true template was outside the top-g."""
    gs = np.asarray(list(gs))
    return np.stack([(r[:, None] >= gs[None, :]).sum(0) for r in rank_list])


def score_unique(model, seqs, **kw):
    """Score each distinct trace once (HDFS has far fewer distinct traces than sessions)."""
    keys = pd.Series([" ".join(map(str, s)) for s in seqs])
    codes, uniq = pd.factorize(keys)
    first = pd.Series(np.arange(len(codes))).groupby(codes).first().to_numpy()
    r = ranks(model, [seqs[i] for i in first], **kw)
    return [r[c] for c in codes]


def load_traces(name):
    """Sessions in time order (same order as model_bench) -> (event_matrix frame, list of template-id lists)."""
    m = pd.read_parquet(os.path.join(PRE, name, "event_matrix.parquet")).sort_values("start").reset_index(drop=True)
    tr = pd.read_parquet(os.path.join(PRE, name, "event_traces.parquet")).set_index("session").loc[m["session"]]
    seqs = [list(map(int, t.split())) for t in tr["trace"]]
    return m, seqs


def vocab_size(name):
    tpl = pd.read_csv(os.path.join(PRE, name, "templates.csv"))
    return int(tpl["template_id"].max()) + OFFSET + 1


def save(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state": model.state_dict(), "vocab": model.vocab}, path)


def load(path):
    b = torch.load(path, map_location=device())
    model = NextPattern(b["vocab"]).to(device())
    model.load_state_dict(b["state"])
    return model


@torch.no_grad()
def max_nll(model, seqs, max_len=200, batch=2048):
    """Per session: largest -log p(true next template) over its steps (one very unlikely turn = suspicious)."""
    dev = next(model.parameters()).device
    model.eval()
    keys = pd.Series([" ".join(map(str, s)) for s in seqs])
    codes, _ = pd.factorize(keys)
    first = pd.Series(np.arange(len(codes))).groupby(codes).first().to_numpy()
    uniq = [seqs[i] for i in first]
    out = np.zeros(len(uniq))
    for idx, X, Y in _batches(uniq, model.vocab, max_len, batch, np.argsort([len(s) for s in uniq])):
        nll = -torch.log_softmax(model(X.to(dev)), -1).gather(-1, Y.to(dev).unsqueeze(-1)).squeeze(-1)
        nll = nll.masked_fill(Y.to(dev) == PAD, 0).max(-1).values.cpu().numpy()
        out[idx] = nll
    return out[codes]


def main():
    from .eval.metrics import prf
    from .eval.model_bench import best_threshold, mine_invariants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="HDFS")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m, seqs = load_traces(a.dataset)
    y = (m["label"].fillna(0) > 0).to_numpy()
    n = len(seqs)
    i, j = int(n * 0.6), int(n * 0.8)
    tr, va, te = np.arange(i), np.arange(i, j), np.arange(j, n)
    E = m[[c for c in m.columns if c.startswith("E")]].to_numpy()
    flagged = ((E > 0) & ((E[tr] > 0).mean(0) < 0.01)).any(1)
    for x, z, ka, kb in mine_invariants(E, tr):
        flagged |= ka * E[:, x] != kb * E[:, z]
    clean = [seqs[k] for k in tr if not flagged[k]]
    t = time.time()
    model = train(clean, vocab_size(a.dataset), epochs=a.epochs)
    print(f"trained on {len(clean):,} of {len(tr):,} training sessions (rule-flagged left out, labels unused) "
          f"in {time.time() - t:.0f}s on {device()}")
    s = max_nll(model, seqs)
    thr = best_threshold(s[va], y[va])
    print(f"max-NLL >= {thr:.2f} (chosen on validation): val {prf(y[va], s[va] >= thr)}")
    print(f"  test {prf(y[te], s[te] >= thr)}")
    out = a.out or os.path.join("models", f"{a.dataset}_seq_lstm.pt")
    save(model, out)
    print("saved", out)


if __name__ == "__main__":
    main()
