"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_doubt.py (R-035). Do not edit here."""
import re
from difflib import SequenceMatcher
import numpy as np
from rapidfuzz.distance import Levenshtein as L
from . import score2 as S


ar = lambda w: bool(re.search(r"[\u0621-\u064a0-9]", w))


def words(w, text):
    """[(raw word, signals)] of a page or line -> scorer words of its text (Arabic words and numbers) with their signals"""
    hw, hx, pre = [], [], None
    for q, x in w:
        v = S.words(q)
        if v == ["و"]:
            if pre: hw.append("و"); hx.append(pre)
            pre = x; continue
        for i, u in enumerate(v):
            if i == 0 and pre: u = "و" + u; x = dict(x, i=x.get("i", []) + pre.get("i", []), **{k: [min(a, b) for a, b in zip(x[k], pre[k])] for k in ("p", "ag", "gr")}, m=min(x["m"], pre["m"]), lm=min(x["lm"], pre["lm"])); pre = None
            hw.append(u); hx.append(x)
    if pre: hw.append("و"); hx.append(pre)
    page = S.words(text); nx = [None] * len(page)
    for o in SequenceMatcher(None, hw, page, False).get_opcodes():
        for q in range(o[3], o[4]): nx[q] = hx[o[1] + q - o[3]] if o[0] == "equal" else hx[min(o[1] + q - o[3], max(o[1], o[2] - 1), len(hx) - 1)]
    k = [i for i, u in enumerate(page) if ar(u)]; return [page[i] for i in k], [nx[i] for i in k]


def same(hw, text):
    z = np.ones(len(hw))
    for o in L.editops(hw, [w for w in S.words(text) if ar(w)]):
        if o.tag != "insert": z[o.src_pos] = 0
    return z


lg = lambda q: float(np.log(max(q, 1e-6)))


def feats(hw, hx, m1): return [[lg(x["p"][0]), lg(x["p"][1]), x["o"][0], x["o"][1], lg(x["sp"][0]), lg(x["sp"][1]), x["lm"], x["lmm"], min(x["m"], 20), *x["ag"], *x["gr"], min(len(w), 12), w.isdigit(), lg(x["c"]), a] for w, x, a in zip(hw, hx, m1)]
