"""Copied unchanged by release/build_v04.py from the repo file experiments/r035_score.py (R-035). Do not edit here."""
import re, unicodedata


SAL = "\ufdfa"


MK = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640\u200b-\u200f\u061c\ufeff\u202a-\u202e]")


FOLD = str.maketrans({"\u06cc": "\u064a", "\u06a9": "\u0643", "\u0671": "\u0627", **{chr(0x660 + i): str(i) for i in range(10)}, **{chr(0x6f0 + i): str(i) for i in range(10)}})


def words(s):
    """Words without harakat, tatweel or punctuation. Same-looking code points are joined; real spelling is kept."""
    s = MK.sub("", unicodedata.normalize("NFC", s)).translate(FOLD).replace(SAL, f" {SAL} ")
    s = "".join(c if c.isalnum() or c == SAL else " " for c in s)
    return re.sub("صلى الله عليه وسلم", SAL, " ".join(s.split())).split()
