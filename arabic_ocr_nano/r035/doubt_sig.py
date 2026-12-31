"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_doubt_sig.py (R-035). Do not edit here."""
import itertools
import numpy as np, torch
from .. import joint as JM, lmbeam as LB
from . import score2 as S


VC = LB.C.VOCAB


BASE = np.array([-1] + [LB.TOKB[t] for t in range(1, len(VC))])


SP = {i for i, u in enumerate(VC) if i and u[0] == " "}


class T(str): pass


def align(seq, lp):
    """forced alignment, marks ignored: per token the highest probability of its letter at its place, and the highest of any other letter there"""
    P = np.exp(lp); S_ = len(seq); F = len(P); em = np.full((F, 2 * S_ + 1), -30.); em[:, 0::2] = lp[:, :1]
    m = [BASE == BASE[t] for t in seq]; q = np.stack([P[:, k].sum(1) for k in m], 1); em[:, 1::2] = np.log(q + 1e-13)
    sk = np.zeros(2 * S_ + 1, bool); sk[3::2] = [BASE[a] != BASE[b] for a, b in zip(seq, seq[1:])]
    d = np.full(2 * S_ + 1, -1e30); d[0], d[1] = em[0, 0], em[0, 1]; bk = np.zeros((F, 2 * S_ + 1), np.int8)
    for f in range(1, F):
        c = np.stack([d, np.r_[-1e30, d[:-1]], np.where(sk, np.r_[-1e30, -1e30, d[:-2]], -1e30)]); bk[f] = c.argmax(0); d = c.max(0) + em[f]
    s = 2 * S_ if d[2 * S_] >= d[2 * S_ - 1] else 2 * S_ - 1; st = np.zeros(F, int)
    for f in range(F - 1, -1, -1): st[f] = s; s -= int(bk[f, s])
    p = np.zeros(S_); o = np.zeros(S_); nb = P[:, 1:]
    for j in range(S_):
        a = np.flatnonzero(st == 2 * j + 1); p[j] = q[a, j].max() if len(a) else 0
        w = np.flatnonzero(np.abs(st - 2 * j - 1) <= 1); o[j] = (P[w][:, 1:] * ~m[j][1:]).max(1)[st[w] != 2 * j + 1].max(initial=0)      # another letter seen in the gaps around it
    return p, o


def split(seq):
    g, c = [], []
    for j, t in enumerate(seq):
        if t in SP: g += [c] if c else []; c = []
        else: c.append(j)
    return g + ([c] if c else [])


def wt(x): return [LB.text([x[j] for j in g]) for g in split(x)]


class J2(JM.Joint):
    def logp(s, *a): v = super().logp(*a); s._L = getattr(s, "_L", []) + [v]; return v
    def alone(s, L): s._Q = super().alone(L); return s._Q
    def tokens(s, ims):
        s._L = []; best, conf = super().tokens(ims); L, Q = s._L, s._Q; dev = s.recs[0].dev; s.F = getattr(s, "F", [])
        X = np.zeros((len(best), max(map(len, best), default=0) + 1), np.int64)
        for k, b in enumerate(best): X[k, :len(b)] = LB.TOKB[list(b)] if len(b) else 0
        X = torch.from_numpy(X).to(dev); h = torch.zeros(len(best), s.lm.L, s.lm.H, device=dev); prev = X[:, 0] * 0; LMS = []
        for t in range(X.shape[1]): h, d = s.lm.step(h, prev); LMS.append(d.gather(1, X[:, t:t + 1])[:, 0]); prev = X[:, t]
        LMS = torch.stack(LMS, 1).cpu().numpy()
        for k, b in enumerate(best):
            b = list(b); G = split(b)
            if not G: s.F.append([]); continue
            lps = [lp[k, :w[k]].float().cpu().numpy()[::-1] for lp, w in L]; A = [align(b, x) for x in lps]
            greedy = [[int(t) for i, t in enumerate(x.argmax(1)) if t and (i == 0 or t != x[i - 1].argmax())] for x in lps]
            l = LMS[k]
            C = [list(x) for x in dict.fromkeys([tuple(b)] + [tuple(x) for a, c in itertools.combinations(Q, 2) for x in JM.mixes(a[k], c[k])])]; mar = [20.] * len(G)
            if len(C) > 1:
                n = torch.tensor([len(x) for x in C]); tg = torch.zeros(len(C), int(n.max()), dtype=torch.long); tot = s.recs[0].alpha * s.lmscore(C, dev) + s.recs[0].beta * n.to(dev)
                for i, x in enumerate(C): tg[i, :len(x)] = torch.tensor(x[::-1])
                for lp, w in L: tot = tot - torch.nn.functional.ctc_loss(lp[k:k + 1].expand(len(C), -1, -1).transpose(0, 1), tg.to(dev), torch.full((len(C),), w[k]).to(dev), n.to(dev), reduction="none") / len(L)
                tot = tot.cpu().numpy(); me = wt(b)
                for i in range(1, len(C)):
                    for o in JM.difflib.SequenceMatcher(None, me, wt(C[i]), False).get_opcodes():
                        if o[0] != "equal":
                            for j in range(o[1], max(o[2], o[1] + 1)):
                                if j < len(G): mar[j] = min(mar[j], float(tot[0] - tot[i]))
            def same(x):
                r = [0] * len(G)
                for o in JM.difflib.SequenceMatcher(None, [S.words(y) for y in wt(b)], [S.words(y) for y in wt(x)], False).get_matching_blocks() if 0 else JM.difflib.SequenceMatcher(None, [" ".join(S.words(y)) for y in wt(b)], [" ".join(S.words(y)) for y in wt(x)], False).get_matching_blocks():
                    for j in range(o.a, o.a + o.size): r[j] = 1
                return r
            ag = [same(q[k]) for q in Q]; gg = [same(x) for x in greedy]; W = wt(b); f = []
            for i, g in enumerate(G):
                z = [j for j in (g[0] - 1, g[-1] + 1) if 0 <= j < len(b)]
                f.append(dict(t=W[i], p=[float(a[0][g].min()) for a in A], o=[float(a[1][g].max()) for a in A], sp=[float(a[0][z].min()) if z else 1. for a in A],
                              lm=float(min(l[j] for j in g)), lmm=float(np.mean([l[j] for j in g])), m=mar[i], ag=[x[i] for x in ag], gr=[x[i] for x in gg], n=len(g), c=float(conf[k])))
            s.F.append(f)
        return best, conf
    def __call__(s, ims, **kw):
        s.F = []; o = super().__call__(ims, **kw); r = []
        for q, f in zip(o, s.F):
            t = T(q[0] if isinstance(q, tuple) else q); t.f = f; r.append((t, q[1]) if isinstance(q, tuple) else t)
        return r
