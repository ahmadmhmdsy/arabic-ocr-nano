"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_finder_fix.py (R-035). Do not edit here."""
import cv2, numpy as np


MAX_UP, MED, SPECKS = 2.0, 3, 2.0


MIN_IN = 0


def specks(g):
    """dark marks of 3 px or less per 1000 px"""
    m = (g < np.median(g) - 60).astype(np.uint8); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return 1000 * int((st[1:, 4] <= 3).sum()) / g.size


def apply(A, max_up=MAX_UP, med=MED, min_in=None):
    min_in = MIN_IN if min_in is None else min_in
    if getattr(A, "_fixed", False): return A
    A._fixed = True; f0 = A.find
    if max_up: f0.__self__.max_up = max_up
    D = f0.__self__
    def f1(g):
        if max_up and min_in:
            H, W = g.shape[:2]; Hp = max(H, int(np.ceil(W / 1.4))) if W > 1.4 * H else H; D.max_up = max(max_up, min_in / Hp)
        return f0(cv2.medianBlur(g, med) if med and specks(g) > SPECKS else g)
    A.find = f1
    return A
