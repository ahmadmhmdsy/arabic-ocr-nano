"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_score2.py (R-035). Do not edit here."""
import re
from .score import words as W0, MK, FOLD, SAL


SPL = re.compile(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)")


def words(s):
    s = MK.sub("", s).translate(FOLD).replace("ىء", "يء")
    s = re.sub(r"\d+(?:ر\d+)+", lambda m: "".join(m.group().split("ر")[::-1]), s)
    o, pre = [], ""
    for w in W0(SPL.sub(" ", s)):
        if w == "و": o += [pre] if pre else []; pre = w
        else: o.append(pre + w); pre = ""
    return o + ([pre] if pre else [])
