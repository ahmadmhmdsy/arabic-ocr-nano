"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_neutral.py (R-035). Do not edit here."""
import numpy as np, torch
from .. import lmbeam as L


GROUPS = ["اأإآ", "يى"]


VC = L.C.VOCAB


TID = {u: i for i, u in enumerate(VC)}


MEM = [[[i for i, u in enumerate(VC) if i and u[0] == c] for c in s] for s in GROUPS]


def form_fix(seq, lp):
    """lp may be a list (one per reader): each reader finds the letters' places itself, the peaks are averaged.
    seq: decoded tokens in scan order; lp [T, V] reader log-probs in scan order. Letters stay; the form of alef / final ya is the one with the highest reader peak there."""
    S = len(seq); T = len(lp); gr = [next((g for g, s in enumerate(GROUPS) if VC[t][0] in s), -1) for t in seq]
    if max(gr, default=-1) < 0: return seq
    lps = lp if isinstance(lp, list) else [lp]; pk = [p for p in (form_peaks(seq, q, gr) for q in lps) if p]; out = list(seq)
    for j, t in enumerate(seq) if pk else ():
        g = gr[j]
        if g < 0 or (g == 1 and j + 1 < S and VC[seq[j + 1]][0].isalpha()): continue
        k = int(np.mean([p[j] for p in pk], 0).argmax()); u = (GROUPS[g][k],) + tuple(VC[t][1:]); out[j] = TID.get(u, min(MEM[g][k], key=lambda i: sum(VC[i][1:])))
    return out


def form_peaks(seq, lp, gr):
    """per letter of a group: the highest probability of each of its forms at the place this reader marks it; None if the text does not fit"""
    S = len(seq); T = len(lp); P = np.exp(lp); base = [np.stack([P[:, m].sum(1) for m in M], 1) for M in MEM]
    em = np.full((T, 2 * S + 1), 0., np.float64); em[:, 0::2] = lp[:, :1]
    for j, t in enumerate(seq): em[:, 2 * j + 1] = np.log(base[gr[j]].sum(1) + 1e-30) if gr[j] >= 0 else lp[:, t]
    skip = np.zeros(2 * S + 1, bool); skip[3::2] = [not (a == b or (g >= 0 and g == h)) for a, b, g, h in zip(seq, seq[1:], gr, gr[1:])]
    d = np.full(2 * S + 1, -1e30); d[0], d[1] = em[0, 0], em[0, 1]; bk = np.zeros((T, 2 * S + 1), np.int8)      # Viterbi, form-free
    for f in range(1, T):
        c = np.stack([d, np.r_[-1e30, d[:-1]], np.where(skip, np.r_[-1e30, -1e30, d[:-2]], -1e30)]); bk[f] = c.argmax(0); d = c.max(0) + em[f]
    s = 2 * S if d[2 * S] >= d[2 * S - 1] else 2 * S - 1
    if d[s] < -1e29: return None
    a, b = [T] * S, [-1] * S
    for f in range(T - 1, -1, -1):
        if s % 2: j = s // 2; a[j] = f; b[j] = max(b[j], f)
        s -= int(bk[f, s])
    out = {}
    for j, g in enumerate(gr):
        if g < 0: continue
        lo = b[j - 1] + 1 if j else 0; hi = a[j + 1] if j + 1 < S else T
        out[j] = base[g][min(lo, a[j]):max(hi, b[j] + 1)].max(0)
    return out


def after_beam(r):
    """Ours._beam unchanged, plus form_fix on its token sequences."""
    from .. import lmbeam_np as LN
    nplm = LN.NpGru(r.lm)

    def f(lg, ws):
        v = torch.log_softmax(torch.as_tensor(lg).float(), -1); q, i = v.topk(r.topk, -1); lines = [(i[n, :w // 2].cpu().numpy(), q[n, :w // 2].cpu().numpy()) for n, w in enumerate(ws)]
        if r.squeeze < 0: lines = [L.squeeze(a, b, r.squeeze) for a, b in lines]
        seqs = LN.decode_batch(lines, r.beam, nplm, r.alpha, r.beta)      # NumPy port of the same search: runs in parallel on CPU cores
        v = v.cpu().numpy(); return [L.text(form_fix(s, v[n, :w // 2][::-1])) for n, (s, w) in enumerate(zip(seqs, ws))]
    return f
