"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_doubt_out.py (R-035). Do not edit here."""
import numpy as np
from . import doubt as Q


CUT = 1.8613


PAGE = 0.28


def rule(X): X = np.asarray(X, float); return (1 - X[:, 9:13].min(1)) + (1 - X[:, 16]) + (1 - np.exp(X[:, :2].min(1))) * .999


def outside(g, boxes):
    """share of letter-sized ink that no line covers; specks, rules, frames and dark scan edges are not letters"""
    import cv2
    if not boxes: return 1.
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU); _, _, st, c = cv2.connectedComponentsWithStats(b, connectivity=8); h = np.median([y1 - y0 for _, y0, _, y1 in boxes]); H, W = g.shape
    x, y, w, t, a = st.T; ok = (a > (h * .12) ** 2) & (w < 4 * h) & (t < 1.3 * h) & (t > .15 * h) & (x > 2) & (y > 2) & (x + w < W - 2) & (y + t < H - 2); ok[0] = False; m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes: m[max(0, y0):y1, max(0, x0):x1] = True
    return float(a[ok & ~m[c[:, 1].astype(int).clip(0, H - 1), c[:, 0].astype(int).clip(0, W - 1)]].sum() / max(1, a[ok].sum()))


def score(raw, text, other):
    """raw: [(word, signals)]; -> doubt per raw word (None: no Arabic letter or digit), and the scorer's words with the raw words each came from"""
    w = [(q, dict(x, i=[k])) for k, (q, x) in enumerate(raw)]; hw, hx = Q.words(w, text); d = [None] * len(raw)
    if hw:
        for v, x in zip(rule(Q.feats(hw, hx, Q.same(hw, other))), hx):
            for i in x["i"]: d[i] = max(d[i] or 0., float(v))
    return d, hw, [x["i"] for x in hx]


def signals(t):
    raw = t.split(); f = t.f
    if [x["t"] for x in f] != raw:
        g = {}; [g.setdefault(x["t"], []).append(x) for x in f]; f = [(g.get(q) or [max(f, key=lambda x: -min(x["p"]))])[0] for q in raw]
    return list(zip(raw, f))


def show(P):
    o = {}
    for w in P.words: o.setdefault(w["row"], []).append(f"⟦{w['text']}⟧" if w["mark"] else w["text"])
    return ("[page looks clean]" if P.clean else "[check this page]") + "\n" + "\n".join(" ".join(v) for v in o.values())


def data(P): return dict(grade="clean" if P.clean else "check this page", page_doubt=round(P.grade, 4), parts=P.parts, words=P.words)
