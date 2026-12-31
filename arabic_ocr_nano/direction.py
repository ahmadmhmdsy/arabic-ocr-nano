"""Lines that are mostly Latin (foreign book titles in footnotes) run from left to right (R-035 more-real-print plan).
The reader's letters come in scan order, right to left, and charset.from_scan_order takes every line as an Arabic one: in
"Empire, II, 157, 174" the page numbers then come first. Here such a line is put together from its left end.
The mark of the note itself, "(1)", stands at the right margin of the Arabic page and stays first."""
import re

from . import charset as C

MARK = r"[(\[)\]]?[\u0660-\u0669]{1,2}[)\](\[]?|[(\[)\]][0-9]{1,2}[)\](\[]"       # 1 or 2 digits: Arabic ones, or any in brackets


def share(text):
    """(Latin letters, Arabic letters)"""
    a = [c for c in text if c.isalpha()]; return sum(c < "\u0250" for c in a), sum("\u0600" <= c <= "\u06ff" for c in a)


def latin(text): l, a = share(text); return l >= 3 and l > 2 * a


def scan(text):
    """the letters of a decoded line as they were met, right to left. A stretch of more than 12 numbers or Latin words is
    left turned round by from_scan_order: then the text itself is the scan order"""
    u = C.clusters(text); y = C.to_scan_order(u)
    return y if C.from_scan_order(y) == u else u


def long_runs(text):
    """an Arabic line with such a long stretch (rows of a table): every number and every Latin stretch turned the right way"""
    u = C.clusters(text); y = scan(text)
    if y != u or C.to_scan_order(u) == u: return text
    k = [C.unicodedata.bidirectional(q[0][0]) for q in u]; L = ("L", "EN", "AN"); i = 0; out = []
    while i < len(u):
        if k[i] not in L: out.append(u[i]); i += 1; continue
        j = i; q = i + 1
        while q < len(u) and k[q] not in ("R", "AL"):
            if k[q] in L and (q == j + 1 or (k[q] == k[j] == "L") or (q == j + 2 and k[q] == k[j] and u[j + 1][0] in ".,/:")): j = q
            elif k[q] in L: break
            q += 1
        out += u[i:j + 1][::-1]; i = j + 1
    return C.units_to_text(out)


TURN = str.maketrans("()[]{}«»<>", ")(][}{»«><")


def brackets(text):
    """a reader taught on Arabic lines calls the left bracket of a Latin line a closing one"""
    def wrong(t):
        n = bad = 0
        for c in t:
            if c in "([{«": n += 1
            elif c in ")]}»": bad += n == 0; n = max(0, n - 1)
        return bad + n
    t = text.translate(TURN); return t if wrong(t) < wrong(text) else text


def left_to_right(text):
    """text decoded as an Arabic line -> the same printed line read as a Latin one; Arabic stretches inside keep their own direction"""
    y = scan(text)[::-1]; kind = [C.unicodedata.bidirectional(u[0][0]) for u in y]; i = 0; out = []
    while i < len(y):
        if kind[i] not in ("R", "AL"): out.append(y[i]); i += 1; continue
        j = k = i                            # up to the last Arabic letter before the next Latin one
        while k + 1 < len(y) and kind[k + 1] != "L":
            k += 1
            if kind[k] in ("R", "AL"): j = k
        out += C.from_scan_order(y[i:j + 1][::-1]); i = j + 1
    t = brackets(C.units_to_text(out)); m = re.search(rf"\s({MARK})$", t)
    return f"{m[1]} {t[:m.start()].rstrip()}" if m else t


def order(lines):
    """[(row, box, text)] in reading order -> the same with Latin lines and Latin rows read from the left"""
    rows = {}
    for q in lines: rows.setdefault(q[0], []).append(q)
    out = []
    for r in rows.values():
        if latin(" ".join(t for *_, t in r)):
            r = sorted(r, key=lambda q: q[1][0])
            if len(r) > 1 and re.fullmatch(MARK, r[-1][2].strip()): r = r[-1:] + r[:-1]
        out += [(i, b, left_to_right(t) if latin(t) else long_runs(t)) for i, b, t in r]
    return out


def text(lines):
    rows = {}
    for i, _, t in lines: rows.setdefault(i, []).append(t)
    return "\n".join(" ".join(r) for r in rows.values())
