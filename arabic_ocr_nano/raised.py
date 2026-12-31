"""Raised footnote marks, "(2)" printed small and high after a word (R-035 more-real-print plan). The typed texts our reader
learned from leave them out, so it skips them. Here they are found by their shape: a small pair of brackets above the
middle of the line with one or two signs between them."""
import cv2
import numpy as np

UP = .45                                     # paper above the line that is looked at too, x line height: marks stick out of the line's box


def _bend(m):
    """> 0: bulges to the left like "(", < 0: like ")" (share of its height)"""
    h = len(m); x = np.array([np.flatnonzero(r).mean() if r.any() else np.nan for r in m]); a = np.nanmean(np.r_[x[:max(1, h // 5)], x[-max(1, h // 5):]]); b = np.nanmean(x[h * 2 // 5:max(h * 2 // 5 + 1, h * 3 // 5 + 1)])
    return (a - b) / h


def find(gray, box):
    """-> [(l, t, r, b)] of raised marks in one line of the page, right to left"""
    l, t, r, b = box; h = b - t; y0 = max(0, int(t - UP * h)); g = gray[y0:b, max(0, l):r]
    if h < 16 or g.shape[1] < 8: return []
    th, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); ink = (g <= min(th, 200)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    prof = ink[t - y0:].sum(1).astype(float); base = t - y0 + int(np.argmax(np.convolve(prof, np.ones(max(1, h // 12)), "same")))      # the row with most ink: the writing line
    P = []
    for k in range(1, n):
        x, y, w, q, _ = st[k]
        if .16 * h <= q <= .5 * h and w <= .7 * q and y + q <= base - .12 * h: P.append((x, y, w, q, _bend(lab[y:y + q, x:x + w] == k)))
    C = [tuple(st[k][:4]) for k in range(1, n) if st[k][3] >= .06 * h]; out = []
    for a in P:                              # left bracket, then the right one that fits
        if a[4] < .06: continue
        c = [q for q in P if q[4] < -.06 and .35 * a[3] < q[0] - a[0] - a[2] < 2.2 * a[3] and min(a[3], q[3]) > .7 * max(a[3], q[3]) and abs(a[1] - q[1]) < .25 * a[3]]
        if not c: continue
        q = min(c, key=lambda q: q[0]); top, bot = min(a[1], q[1]), max(a[1] + a[3], q[1] + q[3]); e = .2 * a[3]
        ins = [z for z in C if z[0] >= a[0] + a[2] - 2 and z[0] + z[2] <= q[0] + 2]
        if 1 <= len(ins) <= 3 and all(z[1] > top - e and z[1] + z[3] < bot + e for z in ins): out.append((max(0, l) + int(a[0]), y0 + int(top), max(0, l) + int(q[0] + q[2]), y0 + int(bot)))
    return sorted(out, key=lambda z: -z[2])


import difflib
import re

from . import charset as C, direction as D

H48 = 48
DIG = {chr(z + d): d for z in (48, 0x660) for d in range(10)}
DIG_ID = [[k for k, u in enumerate(C.VOCAB) if u and DIG.get(u[0]) == d] for d in range(10)]


class Marks:
    """puts the raised marks of a line into its text.  Marks(nets, resize, dev); nets: 48 px readers (image -> letters per frame)"""
    def __init__(s, nets, resize, dev="cpu", my=.08, mx=.1): s.nets, s.resize, s.dev, s.my, s.mx = nets, resize, dev, my, mx

    def letters(s, net, im):
        """[(token, frame, certainty)] from left to right"""
        import torch
        with torch.no_grad(): s.all = torch.softmax(net(torch.from_numpy(255 - im)[None, None].to(s.dev).float().div_(255)).float()[0], -1); p, t = s.all.max(-1)
        p, t = p.cpu().numpy(), t.cpu().numpy(); return [(int(t[f]), f, float(p[f])) for f in range(len(t)) if t[f] and (f == 0 or t[f] != t[f - 1])]

    def number(s, gray, q):
        """the sign between the brackets, drawn at the size of ordinary print; None when it is not a number"""
        l, t, r, b = q; h = b - t; c = gray[t:b, l:r]; z = 36 / h; c = cv2.resize(c, (max(4, round((r - l) * z)), 36), interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
        w = int(np.percentile(gray[max(0, t - h):b + h, max(0, l - h):r + h], 90)); im = np.full((H48, (c.shape[1] + 40 + 3) // 4 * 4), w, np.uint8); im[6:42, 20:20 + c.shape[1]] = c; best = None; V = []
        for net in s.nets:
            L = s.letters(net, im); t_ = C.units_to_text(C.from_scan_order([C.VOCAB[k] for k, _, _ in L[::-1]])); m = re.fullmatch(r"[^\w\s]?\s?([0-9\u0660-\u0669]{1,2})\s?[^\w\s]?", t_.strip()); p = min((x[2] for x in L), default=0)
            f = [x[1] for x in L if C.VOCAB[x[0]][0] in DIG]
            if len(f) == 1: a = s.all[f[0]].cpu().numpy(); V.append([sum(a[k] for k in DIG_ID[d]) for d in range(10)])
            if m: k = (sum(c in "()" for c in t_), m[1][0] > "9", p); best = max(best, (k, m[1], p)) if best else (k, m[1], p)      # both brackets, then Arabic digits, then certainty
        return best and (*best[1:], np.mean(V, 0) if V and len(best[1]) == 1 else None)

    def count_up(s, N):
        """N: the marks of one page in reading order (from number()). Notes count upward: where a digit is unsure, the one that fits the row of numbers"""
        if len(N) < 2 or any(n[2] is None for n in N): return N
        E = np.log(np.maximum([n[2][1:] for n in N], 1e-3)); T = np.log(np.array([[.9 if b == a + 1 else .08 / 8 if b > a else .02 if b == 1 else 1e-3 for b in range(1, 10)] for a in range(1, 10)]))
        v = E[0] + np.log([.6] + [.05] * 8); B = []
        for e in E[1:]: m = v[:, None] + T; B.append(m.argmax(0)); v = m.max(0) + e
        k = [int(v.argmax())]
        for b in B[::-1]: k.append(int(b[k[-1]]))
        return [n if n[2].argmax() == q + 1 or n[2][q + 1] < .03 else (chr(0x661 + q), float(n[2][q + 1]), n[2]) for n, q in zip(N, k[::-1])]

    def page(s, gray, lines):
        """[(row, box, text)] in reading order -> the same with raised marks, and per line [(mark box, number, certainty)]"""
        F = [[(q, n) for q in find(gray, b) for n in [s.number(gray, q)] if n] if not D.latin(t) else [] for _, b, t in lines]; N = iter(s.count_up([n for f in F for _, n in f])); F = [[(q, next(N)) for q, _ in f] for f in F]
        o = [s.line(gray, b, t, f) for (_, b, t), f in zip(lines, F)]; return [(i, b, t) for (i, b, _), (t, _) in zip(lines, o)], [d for _, d in o]

    def line(s, gray, box, text, F=None, least=.5):
        """-> (text with its raised marks, [(mark box, number, certainty)])"""
        if F is None: F = [(q, n) for q in find(gray, box) for n in [s.number(gray, q)] if n]
        if not F or D.latin(text): return text, []
        l, t, r, b = box; h = b - t; y0, y1, x0, x1 = max(0, int(t - s.my * h)), min(gray.shape[0], int(b + s.my * h)), max(0, int(l - s.mx * h)), min(gray.shape[1], int(r + s.mx * h))
        im = s.resize(np.ascontiguousarray(gray[y0:y1, x0:x1]), H48); L = s.letters(s.nets[0], im)[::-1]; x = [x0 + (f * 2 + 1) * (y1 - y0) / H48 for _, f, _ in L]; done = []
        u = D.scan(text); seen = [C.VOCAB[k][0] for k, _, _ in L]; have = [q[0] for q in u]; put = []
        for q, n in F:
            if n[1] < (least if n[2] is None else .03): continue
            i = sum(a > (q[0] + q[2]) / 2 for a in x); k = len(have)
            for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, seen, have, False).get_opcodes():
                if a0 <= i <= a1: k = min(b1, b0 + i - a0) if op == "equal" else b1; break
            num = lambda c: C.unicodedata.bidirectional(c[0]) in ("EN", "AN")
            word = lambda j: 0 <= j < len(have) and (have[j][0].isalnum())
            ends = [j for j in range(len(have) + 1) if j and word(j - 1) and not word(j)]; k = 0 if not any(c[0].isalnum() for c in seen[:i]) else min(ends, key=lambda j: (abs(j - k), -j)) if ends else k      # nothing before it: the line starts with the mark
            if not any(num(c) for c in have[k:k + 4]) and not (k and num(have[k - 1]) and have[max(0, k - 2)] in "()"): put.append((k, n, q))      # else the final text has it already
        for k, n, q in sorted(put, key=lambda z: -z[0]):
            e = k
            while e < len(u) and (u[e][0] in ("(", ")", "'", chr(34)) or u[e][0] in "«»" and not any(c[0] in "«»" for c in u[:k])) : e += 1           # what was left of the mark in the reading
            u = u[:k] + C.clusters(" ") + C.to_scan_order(C.clusters(f"({n[0]})")) + ([] if e < len(u) and not have[e][0].isalnum() else C.clusters(" ") if e < len(u) else []) + u[e:]; done.append((q, *n[:2]))
        return (C.units_to_text(C.from_scan_order(u)).strip() if done else text), done
