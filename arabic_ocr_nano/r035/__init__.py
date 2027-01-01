"""v0.5 reading system: v0.4 (R-035 base4 with the finder fixes of 2026-12-31) with the two readers retrained on more real print
(the S pair, bench/models/base5_s.py). Needs torch.
  from arabic_ocr_nano import Book; b = Book(); P = b.page(gray); P.text, P.words (doubt, mark), P.grade, P.clean
Built the way the repo loaders build it: experiments/r035_base.py (M1, finder settings, line margins), r035_t_sys.py and
r035_base2.py (two 48 px readers read every line together), r035_doubt_out.py (doubt marks), r035_base4.py (Latin lines,
raised footnote marks), bench/models/_own.py + r035_finder_fix.py (both finder fixes on both finders)."""
import numpy as np

from ._notorch import stub
stub()
from .. import lineseg as LS, raised as X
from ..contents import reread
from ..joint import Joint
from ..pipeline import Config, Pipeline
from ..recognizer import _resize_h
from . import finder_fix as FX
from .base4 import finish
from .doubt_out import CUT, PAGE, outside, score, signals, show, data
from .doubt_sig import J2
from .neutral import after_beam, form_fix
from .t_sys import Rec

FINDER = dict(norm_h=8, norm_tol=1.05, conf=.6, min_h=.5); ALPHA, BETA, PAD, H = .5, .5, (.15, .05), 48


def _margins():
    """r035_base.load: a margin above and below each line box. It changes lineseg.rows_of for every finder in this
    process, so a v0.3 Pipeline made in the same process reads with it too."""
    rows = getattr(LS.rows_of, "plain", LS.rows_of)
    def padded(o): return rows([[a, max(0, int(b - PAD[0] * (e - b))), c, int(e + PAD[1] * (e - b))] for a, b, c, e in o])
    padded.plain = rows; LS.rows_of = padded


def _pipe(det, rec, lm, device):
    """r035_ya_score.pipe + r035_base.load, from this package's weights"""
    k = {} if device is None else {"device": device}
    p = Pipeline(Config(det_ckpt=det + ".safetensors", rec_ckpt=rec + ".safetensors", lm_ckpt=lm + ".safetensors", **k))
    p.rec._beam = after_beam(p.rec); D = p.find.__self__
    for a, v in FINDER.items(): assert hasattr(D, a), a; setattr(D, a, v)
    p.rec.alpha, p.rec.beta = ALPHA, BETA; return p


def _reader(rec, device):
    """r035_t_sys.load(reader, lm, 48, pad=True, contents=True) on the base_R2 finder and language model"""
    A = _pipe("b4_det", rec, "b4_lm", device); A.rec.H, A.rec.alpha, A.rec.beta = H, ALPHA, BETA
    A.rec = Rec(A.rec, True); A.page = reread(A.page); return A


class Book:
    def __init__(s, device=None, marks=True):
        """device: cuda | cpu (default: cuda if torch sees one). marks=False skips the third reader that only scores doubt:
        the same text, about a third less work, every word's doubt None."""
        _margins(); A = _reader("b4_rec", device); A.rec.rec = Joint([A.rec.rec, _reader("b4_rec2", device).rec.rec], _resize_h, form_fix)
        A.rec.rec.__class__ = J2; s.A = FX.apply(A); s.M = FX.apply(_pipe("m1_det", "m1_rec", "m1_lm", device)) if marks else None
        r = s.A.rec.rec; s.marks = X.Marks([q.m for q in r.recs], _resize_h, r.recs[0].dev)

    def page(s, g):
        """g: gray page, uint8 HxW -> page with .text, .lines [(row, box, text)], .words, .grade, .clean"""
        g = np.ascontiguousarray(g); P = s.A.page(g); raw, at = [], []
        for r, b, t in P.lines:
            for q in signals(t): raw.append(q); at.append((r, [int(v) for v in b]))
        if s.M is not None: d, P.hw, P.hi = score(raw, P.text, s.M.page(g).text)
        else: d, P.hw, P.hi = [None] * len(raw), [], []
        P.words = [dict(text=q, row=r, line_box=b, doubt=None if v is None else round(v, 4), mark=v is not None and v > CUT) for (q, _), (r, b), v in zip(raw, at, d)]
        v = [x for x in d if x is not None]; P.parts = dict(doubt=float(np.mean(v)) if v else 1., empty=sum(not t.strip() for *_, t in P.lines) / max(1, len(P.lines)), outside=outside(g, [tuple(map(int, b)) for _, b, _ in P.lines]))
        P.grade = sum(P.parts.values()); P.clean = P.grade <= PAGE and s.M is not None
        return finish(P, g, s.marks)

    def marked(s, P): return show(P)
    def data(s, P): return data(P)
