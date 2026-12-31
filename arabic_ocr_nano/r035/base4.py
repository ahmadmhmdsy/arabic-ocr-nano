"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_base4.py (R-035). Do not edit here."""
from difflib import SequenceMatcher
from .. import direction as D, raised as X


SURE = .8


def finish(P, g, marks):
        """P: a page as r035_base3 gives it (.lines .words .text) -> the same page with both fixes"""
        old = {}; k = 0
        for i, b, t in P.lines: n = len(t.split()); old[id(b)] = P.words[k:k + n]; k += n
        assert k == len(P.words); P.base = P.text; L, M = marks.page(g, D.order(P.lines)); P.words = []
        for (i, b, t), m in zip(L, M):
            o, w = old[id(b)], t.split(); new = [dict(text=q, row=i, line_box=[int(v) for v in b], doubt=None, mark=False) for q in w]; have = {}
            for q in o: have.setdefault(q["text"], []).append(q)
            for op, a0, a1, b0, b1 in SequenceMatcher(None, [q["text"] for q in o], w, False).get_opcodes():
                if op == "equal":
                    for x, y in zip(range(b0, b1), range(a0, a1)): new[x].update(doubt=o[y]["doubt"], mark=o[y]["mark"]); have[w[x]].remove(o[y])
            sure = {f"({n})": c for _, n, c in m}
            for x in new:                    # moved words keep their mark; a new raised mark has its own certainty; a word that changed shape takes the worst of its line
                if x["doubt"] is None and not any(x["text"] == q["text"] and q["doubt"] is None for q in o):
                    q = have.get(x["text"]); c = next((c for n, c in sure.items() if n in x["text"]), None)
                    if q: q = q.pop(); x.update(doubt=q["doubt"], mark=q["mark"])
                    elif c is not None: x.update(doubt=round(1 - c, 4), mark=c < SURE)
                    else: x.update(doubt=max([q["doubt"] or 0 for q in o], default=0), mark=any(q["mark"] for q in o))
            P.words += new
        P.lines = L; P.text = D.text(L); return P
