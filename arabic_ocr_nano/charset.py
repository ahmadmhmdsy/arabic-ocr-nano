"""Arabic label space for glyph (Z2) and line (Z3) recognition.

Glyph level: letter x joining form x diacritic class (the 15 Tashkil Nano
classes, see tashkeel_labels.py).
Line level: one CTC token per Arabic letter *cluster* (letter + its 15-class
mark), plus digits, punctuation and space. Lines are scanned on a
horizontally flipped image, so the CTC label is the logical string with
every left-to-right run (digits, Latin) reversed; `to_scan_order` and
`from_scan_order` convert.
"""
import unicodedata
from . import tashkeel_labels as TL

# --- letters ----------------------------------------------------------------
DUAL = list("بتثجحخسشصضطظعغفقكلمنهيئ")        # join both sides: 4 forms
RIGHT = list("آأؤإاةدذرزوى")                   # join to the right only
NONE = ["ء"]                                   # never joins
LAM_ALEF = ["لا", "لأ", "لإ", "لآ"]           # ligatures, right-joining
LETTERS = DUAL + RIGHT + NONE + LAM_ALEF
LETTER_ID = {l: i for i, l in enumerate(LETTERS)}

FORMS = ("isolated", "initial", "medial", "final")
ZWJ = "‍"
TATWEEL = "ـ"
JOINER = TATWEEL   # ZWJ is ignored by 43 of 84 font files in MuPDF (runs/z2/forms_audit.json)


def valid_forms(letter):
    if letter in DUAL:
        return FORMS
    if letter in RIGHT or letter in LAM_ALEF:
        return ("isolated", "final")
    return ("isolated",)


def glyph_string(letter, form, mark_class, joiner=None):
    """Text that renders `letter` in `form` carrying `mark_class`.
    joiner: ZWJ (invisible; ignored by about half the OFL fonts in MuPDF) or
    TATWEEL (a visible joining stroke; honoured by every font)."""
    j = joiner or JOINER
    marks = TL.marks_for_label(mark_class)
    core = letter + marks if len(letter) == 1 else letter + marks  # lam-alef: mark on alef
    pre = j if form in ("medial", "final") else ""
    post = j if form in ("initial", "medial") else ""
    return unicodedata.normalize("NFC", pre + core + post)


N_MARKS = TL.N_CLASSES
MARK_NAMES = TL.CLASS_NAMES

# --- line tokens (CTC) --------------------------------------------------------
ARABIC_BASE = set("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")
DIGITS = "0123456789٠١٢٣٤٥٦٧٨٩"
PUNCT = " .,:;!?()-«»\"'،؛؟/%"
LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"   # Z6: appended after the Z3 vocab
PUNCT2 = "+=&@*#[]_$"                                             # Z6
LTR = set(DIGITS) | set("0123456789")


def clusters(text):
    """Split NFC text into units: (base, mark_class) for Arabic letters,
    (char, None) for others. Raises ValueError on unknown/invalid marks."""
    text = unicodedata.normalize("NFC", text)
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c in ARABIC_BASE:
            j = i + 1
            while j < len(text) and text[j] in TL._CONSUMABLE:
                j += 1
            out.append((c, TL.label_for_marks(tuple(text[i + 1:j]))))
            i = j
        elif c in DIGITS or c in PUNCT or c in LATIN or c in PUNCT2:
            out.append((c, None)); i += 1
        else:
            raise ValueError("char outside charset %r" % c)
    return out


def build_vocab():
    toks = ["<blank>"]
    for b in sorted(ARABIC_BASE):
        for m in range(N_MARKS):
            toks.append((b, m))
    for c in DIGITS + PUNCT + LATIN + PUNCT2:   # new symbols only at the end: old ids keep their meaning
        toks.append((c, None))
    return toks


N_VOCAB_Z3 = 1 + len(ARABIC_BASE) * N_MARKS + len(DIGITS + PUNCT)


VOCAB = build_vocab()
TOK_ID = {t: i for i, t in enumerate(VOCAB)}


def _ltr_runs(chars):
    """Level-2 (left-to-right) positions of one line in an RTL paragraph, by the
    Unicode bidi rules W2-W7, N1-N2, I2 (no explicit embeddings). chars: the
    base character of each unit (marks are inside clusters, so W1 is moot)."""
    t = [unicodedata.bidirectional(c) or "ON" for c in chars]
    n = len(t)
    last = "R"                                   # sos of an RTL paragraph
    for i in range(n):                           # W2, W3
        if t[i] in ("L", "R", "AL"):
            last = t[i]
        if t[i] == "EN" and last == "AL":
            t[i] = "AN"
        if t[i] == "AL":
            t[i] = "R"
    for i in range(1, n - 1):                    # W4
        if t[i] == "ES" and t[i - 1] == t[i + 1] == "EN":
            t[i] = "EN"
        elif t[i] == "CS" and t[i - 1] == t[i + 1] and t[i - 1] in ("EN", "AN"):
            t[i] = t[i - 1]
    for i in range(n):                           # W5: ET next to EN
        if t[i] == "ET":
            j = i
            while j < n and t[j] == "ET":
                j += 1
            if (i > 0 and t[i - 1] == "EN") or (j < n and t[j] == "EN"):
                for k in range(i, j):
                    t[k] = "EN"
    t = ["ON" if x in ("ES", "ET", "CS") else x for x in t]   # W6
    last = "R"
    for i in range(n):                           # W7
        if t[i] in ("L", "R"):
            last = t[i]
        if t[i] == "EN" and last == "L":
            t[i] = "L"
    strong = lambda x: "L" if x == "L" else ("R" if x in ("R", "EN", "AN") else None)
    i = 0
    while i < n:                                 # N1, N2
        if strong(t[i]) is None:
            j = i
            while j < n and strong(t[j]) is None:
                j += 1
            a = strong(t[i - 1]) if i > 0 else "R"
            b = strong(t[j]) if j < n else "R"
            for k in range(i, j):
                t[k] = a if a == b else "R"
            i = j
        else:
            i += 1
    return [x in ("L", "EN", "AN") for x in t]   # I2: odd level 1 -> L/EN/AN at level 2


def to_scan_order(units):
    """Logical order -> order met when reading the flipped image left to right
    (= original image right to left): every left-to-right run is reversed."""
    ltr = _ltr_runs([u[0][0] for u in units])
    out, run = [], []
    for u, l in zip(units, ltr):
        if l:
            run.append(u)
        else:
            out.extend(reversed(run)); run = []; out.append(u)
    out.extend(reversed(run))
    return out


def _rev_spans(units, spans):
    out = list(units)
    for i, j in spans:
        out[i:j + 1] = out[i:j + 1][::-1]
    return out


def from_scan_order(units):
    """Exact inverse of to_scan_order (up to ambiguity). Left-to-right runs never
    cross an Arabic letter, so each stretch between Arabic letters is solved on
    its own: its runs are groups of consecutive L/EN/AN atoms, and we try the
    groupings until the forward map reproduces the scanned stretch."""
    fast = to_scan_order(units)
    if to_scan_order(fast) == list(units):
        return fast
    y = list(units)
    t = [unicodedata.bidirectional(u[0][0]) or "ON" for u in y]
    strong = [x in ("L", "EN", "AN") for x in t]
    atoms, k = [], 0
    while k < len(y):                       # atoms: maximal L/EN/AN blocks
        if strong[k]:
            j = k
            while j + 1 < len(y) and strong[j + 1]:
                j += 1
            atoms.append((k, j)); k = j + 1
        else:
            k += 1
    segs, cur = [], []                      # split atoms at Arabic letters
    for at in atoms:
        if cur and any(t[q] in ("R", "AL") for q in range(cur[-1][1] + 1, at[0])):
            segs.append(cur); cur = []
        cur.append(at)
    if cur:
        segs.append(cur)
    x = list(y)
    for seg in segs:
        lo = seg[0][0]; hi = seg[-1][1]
        m = len(seg)
        if m > 12:
            continue
        for mask in range((1 << (m - 1)) - 1, -1, -1):    # bit g set: break between atom g and g+1; most breaks first
            spans, start = [], 0
            for g in range(m - 1):
                if mask >> g & 1:
                    spans.append((seg[start][0], seg[g][1])); start = g + 1
            spans.append((seg[start][0], seg[-1][1]))
            cand = x[:lo] + _rev_spans(y, spans)[lo:hi + 1] + x[hi + 1:]
            if to_scan_order(cand)[lo:hi + 1] == y[lo:hi + 1]:
                x = cand
                break
    return x


def units_to_text(units, bare=False):
    s = []
    for b, m in units:
        s.append(b if (m is None or bare) else b + TL.marks_for_label(m))
    return unicodedata.normalize("NFC", "".join(s))


def encode_line(text):
    return [TOK_ID[u] for u in to_scan_order(clusters(text))]


def decode_ids(ids):
    return from_scan_order([VOCAB[i] for i in ids if i != 0])
MARKS_SET = set(chr(c) for c in range(0x64B, 0x653)) | {"ٰ"}
