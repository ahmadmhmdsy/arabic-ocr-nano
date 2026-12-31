"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_t_sys.py (R-035). Do not edit here."""
import numpy as np, cv2


LIM, TO, SIDE = .8, .85, .3


def grow(ims):
    """white border around crops much shorter than the page's lines, so lone numbers keep their size"""
    wide = [c.shape[0] for c in ims if c.shape[1] > 4 * c.shape[0]]
    if not ims: return ims
    med = np.median(wide or [c.shape[0] for c in ims]); o = []
    for c in ims:
        h = c.shape[0]
        if h < LIM * med: a = int(round((TO * med - h) / 2)); b = int(SIDE * med); c = cv2.copyMakeBorder(c, a, a, b, b, cv2.BORDER_CONSTANT, value=int(np.percentile(c, 90)))
        o.append(c)
    return o


class Rec:
    def __init__(s, rec, pad): s.rec, s.pad = rec, pad
    def __getattr__(s, k): return getattr(s.rec, k)
    def __call__(s, ims, **kw): return s.rec(grow(ims) if s.pad else ims, **kw)
