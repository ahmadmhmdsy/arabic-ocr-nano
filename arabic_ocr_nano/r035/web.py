"""v0.4 without torch: the same reading system as Book() (r035/__init__.py) on ONNX Runtime and NumPy, for the browser
(Pyodide) and for machines without torch. The torch steps of Joint, J2, after_beam and Marks are written again here in
NumPy, step for step; everything else is the shared code. Not byte-identical to Book(): ONNX and NumPy round differently
from torch, so a close call between two readings can fall the other way. release/check_v04.py web measures how often.
  from arabic_ocr_nano.r035.web import WebBook; b = WebBook(); P = b.page(gray)"""
import itertools
import numpy as np

from pathlib import Path
from .. import lineseg as LS, raised as X, lmbeam as LB, lmbeam_np as LN, joint as JM
from ..contents import reread
from ..pipeline import Config, Pipeline
from ..recognizer import _resize_h
from . import finder_fix as FX, doubt_sig as DS
from .base4 import finish
from .doubt_out import CUT, PAGE, outside, score, signals, show, data
from .neutral import form_fix
from .t_sys import Rec
from . import Book, FINDER, ALPHA, BETA, H, _margins
from .np_ctc import ctc_loss

WD = Path(__file__).resolve().parents[1] / "weights"


def lsm(x):
    x = np.asarray(x, np.float32); m = x.max(-1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def topk(v, k):
    """largest k along the last axis, largest first (ties: lower index first)"""
    i = np.argpartition(-v, k - 1, -1)[..., :k]; q = np.take_along_axis(v, i, -1); o = np.lexsort((i, -q), -1)
    return np.take_along_axis(q, o, -1), np.take_along_axis(i, o, -1)


def align(seq, lp):
    """doubt_sig.align with the same numbers, without np.r_ (most of its time)"""
    P = np.exp(lp); S_ = len(seq); F = len(P); em = np.full((F, 2 * S_ + 1), -30.); em[:, 0::2] = lp[:, :1]; BASE = DS.BASE
    m = [BASE == BASE[t] for t in seq]; q = np.stack([P[:, k].sum(1) for k in m], 1); em[:, 1::2] = np.log(q + 1e-13)
    sk = np.zeros(2 * S_ + 1, bool); sk[3::2] = [BASE[a] != BASE[b] for a, b in zip(seq, seq[1:])]
    d = np.full(2 * S_ + 1, -1e30); d[0], d[1] = em[0, 0], em[0, 1]; bk = np.zeros((F, 2 * S_ + 1), np.int8); c = np.empty((3, 2 * S_ + 1))
    for f in range(1, F):
        c[0] = d; c[1, 0] = -1e30; c[1, 1:] = d[:-1]; c[2, :2] = -1e30; c[2, 2:] = d[:-2]; c[2] = np.where(sk, c[2], -1e30)
        bk[f] = c.argmax(0); d = c.max(0) + em[f]
    s = 2 * S_ if d[2 * S_] >= d[2 * S_ - 1] else 2 * S_ - 1; st = np.zeros(F, int)
    for f in range(F - 1, -1, -1): st[f] = s; s -= int(bk[f, s])
    p = np.zeros(S_); o = np.zeros(S_)
    for j in range(S_):
        a = np.flatnonzero(st == 2 * j + 1); p[j] = q[a, j].max() if len(a) else 0
        w = np.flatnonzero(np.abs(st - 2 * j - 1) <= 1); o[j] = (P[w][:, 1:] * ~m[j][1:]).max(1)[st[w] != 2 * j + 1].max(initial=0)
    return p, o


class Gru(LN.NpGru):
    """NpGru from the language model's weight file, no torch"""
    def __init__(s, name):
        z = np.load(WD / f"{name}.npz"); s.L = int(z["L"]); s.H = int(z["H"])
        s.W = [tuple(z[f"{a}{k}"] for a in ("wih", "whh", "bih", "bhh")) for k in range(s.L)]
        s.WihT = [w[0].T.copy() for w in s.W]; s.WhhT = [w[1].T.copy() for w in s.W]
        s.X0 = z["emb"] @ s.W[0][0].T + s.W[0][2]; s.WoT, s.bo = z["wo"].T.copy(), z["bo"]


def beam_np(r):
    """neutral.after_beam in NumPy"""
    def f(lg, ws):
        v = lsm(lg); q, i = topk(v, r.topk); lines = [(i[n, :w // 2], q[n, :w // 2]) for n, w in enumerate(ws)]
        if r.squeeze < 0: lines = [LB.squeeze(a, b, r.squeeze) for a, b in lines]
        seqs = LN.decode_batch(lines, r.beam, r.np_lm, r.alpha, r.beta)
        return [LB.text(form_fix(s, v[n, :w // 2][::-1])) for n, (s, w) in enumerate(zip(seqs, ws))]
    return f


def lm_steps(lm, C):
    """per text, the language model's log-prob of each token and of the end: [N, T]"""
    n = np.array([len(c) for c in C]); T = int(n.max()) + 1; tok = np.zeros((len(C), T), np.int64)
    for k, c in enumerate(C): tok[k, :len(c)] = LB.TOKB[list(c)] if len(c) else 0
    h = np.zeros((len(C), lm.L, lm.H), np.float32); prev = tok[:, 0] * 0; out = np.zeros((len(C), T), np.float32)
    for t in range(T): h, d = lm.step(h, prev); out[:, t] = np.take_along_axis(d, tok[:, t:t + 1], 1)[:, 0]; prev = tok[:, t]
    return out, n


class NpJoint(DS.J2):
    """Joint + J2 (doubt signals) with the readers' nets on ONNX Runtime and every other step in NumPy"""
    def __init__(s, recs, resize, fix=None):
        s.recs, s.resize, s.fix = list(recs), resize, fix; s.lm = recs[0].np_lm; s.np = s.lm; s.sure = JM.SURE; s.beam = 8; s.nets = [r.sess for r in s.recs]

    def holes(s): return 0                       # the browser bridge counts net calls it could not answer yet

    def logp(s, r, net, ims):
        rs = [s.resize(im, r.H) for im in ims]; ws = [x.shape[1] for x in rs]; W = max(ws) + (-max(ws)) % 4
        x = np.zeros((len(rs), 1, r.H, W), np.uint8)
        for k, q in enumerate(rs): x[k, 0, :, :ws[k]] = 255 - q
        v = (lsm(net.run(None, {"lines": x.astype(np.float32) / 255})[0]), [w // 2 for w in ws]); s._L = getattr(s, "_L", []) + [v]; return v

    def alone(s, L):
        r = s.recs[0]; x = []
        for lp, n in L: v, i = topk(lp, r.topk); x += [(i[k, :t], v[k, :t]) for k, t in enumerate(n)]
        x = [LB.squeeze(a, b, s.sure) for a, b in x] if s.sure else x
        o = sorted(range(len(x)), key=lambda k: len(x[k][0])); q = [None] * len(x)
        for a in range(0, len(o), 32):
            for k, y in zip(o[a:a + 32], LN.decode_batch([x[k] for k in o[a:a + 32]], s.beam, s.np, r.alpha, r.beta)): q[k] = y
        s._Q = [q[a:a + len(L[0][1])] for a in range(0, len(q), len(L[0][1]))]; return s._Q

    def lmscore(s, C, dev=None):
        out, n = lm_steps(s.lm, C); return (out * (np.arange(out.shape[1])[None] <= n[:, None])).sum(1)

    def _score(s, C, parts):
        """alpha LM + beta length - mean CTC loss over readers; parts: [(log-probs [T, V], frames)] of one line per reader"""
        tot = s.recs[0].alpha * s.lmscore(C) + s.recs[0].beta * np.array([len(c) for c in C], np.float32)
        for lp, w in parts: tot = tot - ctc_loss(lp[:w].astype(np.float64), [c[::-1] for c in C]) / len(parts)
        return tot

    def base(s, ims):
        """Joint.tokens"""
        h0 = s.holes(); L = [s.logp(r, m, ims) for r, m in zip(s.recs, s.nets)]
        if s.holes() != h0: s._Q = [[[] for _ in ims] for _ in L]; return [[] for _ in ims], [0.] * len(ims)     # browser: a net has not answered yet
        Q = s.alone(L); best, conf = [None] * len(ims), []
        for k in range(len(ims)):
            C = [list(x) for x in dict.fromkeys(tuple(x) for a, b in itertools.combinations(Q, 2) for x in JM.mixes(a[k], b[k]))]
            if len(C) == 1: best[k] = C[0]
            else: best[k] = C[int(s._score(C, [(lp[k], w[k]) for lp, w in L]).argmax())]
        for k in range(len(ims)):
            m = 1.0
            for lp, w in L:
                x = lp[k, :w[k]]; p, t = np.exp(x.max(-1)), x.argmax(-1); on = 0.0
                for f in range(len(t)):
                    if t[f]: on = max(on, p[f]) if f and t[f] == t[f - 1] else p[f]
                    if t[f] and (f + 1 == len(t) or t[f + 1] != t[f]): m = min(m, on)
            conf.append(round(float(m), 4))
            if s.fix: best[k] = s.fix(list(best[k]), [q[s.few(q)] for lp, w in L for q in [lp[k, :w[k]][::-1]]])
        return best, conf

    def tokens(s, ims):
        """J2.tokens"""
        s._L = []; best, conf = s.base(ims); L, Q = s._L, s._Q; s.F = getattr(s, "F", [])
        LMS = lm_steps(s.lm, [list(b) for b in best])[0] if best else None
        for k, b in enumerate(best):
            b = list(b); G = DS.split(b)
            if not G: s.F.append([]); continue
            lps = [lp[k, :w[k]][::-1] for lp, w in L]; A = [align(b, x) for x in lps]
            greedy = [[int(t) for i, t in enumerate(x.argmax(1)) if t and (i == 0 or t != x[i - 1].argmax())] for x in lps]
            l = LMS[k]; C = [list(x) for x in dict.fromkeys([tuple(b)] + [tuple(x) for a, c in itertools.combinations(Q, 2) for x in JM.mixes(a[k], c[k])])]; mar = [20.] * len(G)
            if len(C) > 1:
                tot = s._score(C, [(lp[k], w[k]) for lp, w in L]); me = DS.wt(b)
                for i in range(1, len(C)):
                    for o in JM.difflib.SequenceMatcher(None, me, DS.wt(C[i]), False).get_opcodes():
                        if o[0] != "equal":
                            for j in range(o[1], max(o[2], o[1] + 1)):
                                if j < len(G): mar[j] = min(mar[j], float(tot[0] - tot[i]))
            def same(x):
                r = [0] * len(G)
                for o in JM.difflib.SequenceMatcher(None, [" ".join(DS.S.words(y)) for y in DS.wt(b)], [" ".join(DS.S.words(y)) for y in DS.wt(x)], False).get_matching_blocks():
                    for j in range(o.a, o.a + o.size): r[j] = 1
                return r
            ag = [same(q[k]) for q in Q]; gg = [same(x) for x in greedy]; W = DS.wt(b); f = []
            for i, g in enumerate(G):
                z = [j for j in (g[0] - 1, g[-1] + 1) if 0 <= j < len(b)]
                f.append(dict(t=W[i], p=[float(a[0][g].min()) for a in A], o=[float(a[1][g].max()) for a in A], sp=[float(a[0][z].min()) if z else 1. for a in A],
                              lm=float(min(l[j] for j in g)), lmm=float(np.mean([l[j] for j in g])), m=mar[i], ag=[x[i] for x in ag], gr=[x[i] for x in gg], n=len(g), c=float(conf[k])))
            s.F.append(f)
        return best, conf


class _A(np.ndarray):
    """Marks.number reads s.all[f].cpu().numpy()"""
    def cpu(s): return s
    def numpy(s): return np.asarray(s)


class NpMarks(X.Marks):
    def letters(s, net, im):
        a = net.run(None, {"lines": (255 - im)[None, None].astype(np.float32) / 255})[0][0]; e = np.exp(a - a.max(-1, keepdims=True)); s.all = (e / e.sum(-1, keepdims=True)).view(_A)
        p, t = s.all.max(-1), s.all.argmax(-1); return [(int(t[f]), f, float(p[f])) for f in range(len(t)) if t[f] and (f == 0 or t[f] != t[f - 1])]


def _pipe(det, rec, lm):
    p = Pipeline(Config(det_ckpt=det + ".onnx", rec_ckpt=rec + ".onnx", lm_ckpt="", device="cpu")); r = p.rec
    r.lm = r.np_lm = Gru(lm); r.lmbeam, r.lmbeam_np, r.topk, r.squeeze, r.beam = LB, LN, 8, -.01, 16
    r.alpha, r.beta = ALPHA, BETA; r._beam = beam_np(r); D = p.find.__self__
    for a, v in FINDER.items(): assert hasattr(D, a), a; setattr(D, a, v)
    return p


def _reader(rec):
    A = _pipe("b4_det", rec, "b4_lm"); A.rec.H = H; A.rec = Rec(A.rec, True); A.page = reread(A.page); return A


class WebBook:
    page = Book.page
    marked, data = (lambda s, P: show(P)), (lambda s, P: data(P))

    def __init__(s, marks=True):
        _margins(); A = _reader("b4_rec"); A.rec.rec = NpJoint([A.rec.rec, _reader("b4_rec2").rec.rec], _resize_h, form_fix)
        s.A = FX.apply(A); s.M = FX.apply(_pipe("m1_det", "m1_rec", "m1_lm")) if marks else None
        s.marks = NpMarks([q.sess for q in s.A.rec.rec.recs], _resize_h, "cpu")
