"""CTC loss in NumPy, the same number torch.nn.functional.ctc_loss(reduction="none") gives (blank 0), for the browser build.
lp: [T, V] log-probs of one line; tgts: list of token lists -> array of -log p(target | line), inf where impossible."""
import numpy as np

NEG = -1e30


def ctc_loss(lp, tgts, T=None):
    T = len(lp) if T is None else T; lp = lp[:T]; out = np.empty(len(tgts))
    for n, y in enumerate(tgts):
        y = list(y); S = 2 * len(y) + 1; ext = np.zeros(S, np.int64); ext[1::2] = y
        skip = np.zeros(S, bool); skip[3::2] = [a != b for a, b in zip(y, y[1:])]
        a = np.full(S, NEG); a[0] = lp[0, 0]
        if S > 1: a[1] = lp[0, ext[1]]
        b = np.full(S, NEG); c = np.full(S, NEG); E = lp[:, ext]
        with np.errstate(divide="ignore"):
            for t in range(1, T):
                b[1:] = a[:-1]; c[2:] = np.where(skip[2:], a[:-2], NEG)
                m = np.maximum(np.maximum(a, b), c); m2 = np.where(m <= NEG / 2, 0, m)
                a = np.where(m <= NEG / 2, NEG, m2 + np.log(np.exp(a - m2) + np.exp(b - m2) + np.exp(c - m2))) + E[t]
        e = a[-2:] if S > 1 else a[-1:]; m = e.max()
        out[n] = np.inf if m <= NEG / 2 else -(m + np.log(np.exp(e - m).sum()))
    return out
