"""Contents pages: a column of titles facing a column of page numbers is read row by row (R-035 two-readers plan).
Works after reading, because only the texts tell that a column holds nothing but numbers."""
import re

NUM = re.compile(r"^(?=.*[0-9٠-٩۰-۹])[0-9٠-٩۰-۹\s\-–—ـ.,،:()\[\]…/\u200e\u200f]+$")
WIDE = 9.0                                   # a page range is at most this wide, x its own height


def _union(r): return (min(b[0] for b in r), min(b[1] for b in r), max(b[2] for b in r), max(b[3] for b in r))
def _near(a, b): return min(a[3], b[3]) - max(a[1], b[1]) > 0.3 * min(a[3] - a[1], b[3] - b[1])
def _over(a, b): return min(a[2], b[2]) - max(a[0], b[0]) > 0


def groups(boxes, texts, least=3, share=0.7):
    """boxes: per row a list of (l, t, r, b); texts: per row its text (or the texts of its boxes), both in reading order.
    -> list of lists of row indices: each inner list is one printed row. No contents column: [[0], [1], ...]"""
    n = len(boxes); texts = [[t] if isinstance(t, str) else list(t) for t in texts]
    read = [[b for b, t in zip(r, x) if t.strip()] if len(r) == len(x) else list(r) for r, x in zip(boxes, texts)]      # specks read as nothing do not count
    one = [_union(r) if r else None for r in read]; num = [bool(o) and bool(NUM.match(" ".join(t).strip())) for o, t in zip(one, texts)]
    rows = [i for i in range(n) if one[i]]; to = {}; done = set()
    def slim(o): return o[2] - o[0] <= WIDE * (o[3] - o[1])
    for s in rows:
        if not num[s] or s in done or not slim(one[s]): continue
        # the column under and over this number, in reading order without a break
        col = [s]; at = rows.index(s)
        for d in (1, -1):
            k = at + d
            while 0 <= k < len(rows) and slim(one[rows[k]]) and _over(one[rows[k]], one[s]) and (one[rows[k]][1] - one[col[-1 if d > 0 else 0]][1]) * d > 0:
                col.insert(len(col) if d > 0 else 0, rows[k]); k += d
        done.update(col); titles = [j for j in rows if j not in col and not num[j]]; m = {}
        if sum(num[j] for j in col) < max(least, share * len(col)): continue
        for j in col:
            c = [q for q in titles if _near(one[q], one[j]) and not _over(one[q], one[j]) and q not in m.values()]
            if c: m[j] = min(c, key=lambda q: abs(one[q][1] + one[q][3] - one[j][1] - one[j][3]))
        if len(m) < share * len(col): continue
        for j in col:                        # a number without a partner stays with the title above it
            up = [q for q in m.values() if one[q][1] <= one[j][1]]
            if j not in m and up: m[j] = max(up, key=lambda q: one[q][1])
        to.update(m)
    if not to: return [[i] for i in range(n)]
    out = {i: [i] for i in range(n) if i not in to}
    for j, q in sorted(to.items()): out[q].append(j)
    g = list(out.values()); t = [q for q in g if one[q[0]]]      # one column of titles: read from top to bottom (a centred heading came last)
    if sum(any(a is not b and _near(one[a[0]], one[b[0]]) for b in t) for a in t) <= 0.2 * len(t):
        g = sorted(t, key=lambda q: one[q[0]][1] + one[q[0]][3]) + [q for q in g if not one[q[0]]]
    return g


def reread(page):
    """page: a function image -> PageResult (.text, .lines = [(row, box, text)]); the same with contents pages read row by row"""
    def f(gray):
        P = page(gray); rows = {}
        for i, b, t in P.lines: rows.setdefault(i, []).append((b, t))
        v = list(rows.values()); g = groups([[b for b, _ in r] for r in v], [[t for _, t in r] for r in v])
        if g != [[i] for i in range(len(v))]:
            P.lines = [(k, b, t) for k, q in enumerate(g) for i in q for b, t in v[i]]
            P.text = "\n".join(" ".join(t for i in q for _, t in v[i]) for q in g)
        return P
    f.plain = page; return f
