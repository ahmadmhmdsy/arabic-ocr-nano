"""End-to-end Arabic printed page OCR: line finder -> crop -> line recogniser.

Reusable and extendable: line finders and recognisers are registered by name, so
a new one needs a factory plus one register call; the config is one dataclass,
saved next to the results that used it.

    from arabic_ocr.pipeline import Pipeline, Config
    ocr = Pipeline(Config())                  # frozen R-028 Z4 defaults
    res = ocr.page(gray)                      # gray: HxW uint8
    res.text, res.lines                       # [(row, box, text), ...]

    python -m arabic_ocr.pipeline page.png [more.png ...] --json out.jsonl

Defaults = the R-028 choice made on E1 dev (E1b sealed: strict bare CER 20.15
vs full PP-OCRv5 22.08). Change one field at a time and choose on dev only.
"""
from __future__ import annotations

import argparse, json, sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent / "weights"


def _has_torch():
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def _auto_device():
    """cuda if torch (or onnxruntime) can use it, else cpu."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        try:
            import onnxruntime as ort
            return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        except ImportError:
            return "cpu"


ONNX = {"det_ckpt": "det.onnx", "rec_ckpt": "rec.onnx", "lm_ckpt": ""}            # Config(**ONNX): no torch needed, greedy
ONNX_INT8 = {"det_ckpt": "det.int8.onnx", "rec_ckpt": "rec.int8.onnx", "lm_ckpt": ""}  # smaller, CPU, greedy


@dataclass
class Config:
    finder: str = "ourdet"                    # ourdet | ppdet | classic
    recogniser: str = "ours"                  # ours | ppocr | tesseract
    det_ckpt: str = field(default_factory=lambda: "det.safetensors" if _has_torch() else "det.onnx")
    rec_ckpt: str = field(default_factory=lambda: "rec.safetensors" if _has_torch() else "rec.onnx")
    device: str = field(default_factory=lambda: _auto_device())
    # v0.3: CTC beam search fused with a small char GRU LM (R-028 gap study, frozen on dev3); "" = greedy (v0.2)
    lm_ckpt: str = field(default_factory=lambda: "lm.safetensors" if _has_torch() else "")
    lm_alpha: float = 0.7
    lm_beta: float = 0.5
    beam: int = 16
    lm_impl: str = "auto"                     # beam search code: torch | numpy | auto (numpy on CPU; 2026-12-19: 1.61x v0.2 CPU vs 2.23x torch)
    lm_squeeze: float = -0.01                 # <0: collapse runs of top-1-confident (p>=0.99) equal frames before the beam; 0 = off (dev3 +0.009, E1 dev +0.003)
    # ourdet post-processing (frozen on dev)
    thr: float = 0.5
    thr_full: float = 0.5
    conf: float = 0.8                         # drop cores with mean prob below this
    min_h: float = 0.5                        # drop cores shorter than min_h x median line
    assign: str = "nearest"                   # text-mask pixel -> nearest core (2026-12-11; "max" = old dilation, grew boxes over the line above)
    reach: float = 0.75                       # nearest: box at most reach x core height above/below its core (dev + ext regular, 2026-12-11)
    norm_h: float = 7.0                       # >0: rerun the detector at a scale where the median core is norm_h output px...
    norm_tol: float = 2.0                     # ...when it is more than norm_tol x off (large-script pages; dev + ext regular 2026-12-11)
    det_max_up: float = 0.0                   # >0: the detector's first pass enlarges small images at most this much (v0.3 study P8)
    tight: bool = True                        # trim ink-free rows off each box (dev 30.99 -> 30.57)
    gv: float = 0.0                           # vertical growth: hurts on dev at every value tried
    # single-line strips: images with width/height >= strip_aspect skip the finder and go whole
    # (row-trimmed) to the recogniser; 0 = off
    strip_aspect: float = 4.0                 # chosen on ext regular line sets 2026-12-10
    table_w: float = 8.0                      # >0: a gutter between short (<= table_w x line height) row-paired cells is read row by row
    table_pair: float = 0.7                   # table test: share of the smaller side's cells with a same-height partner
    verse_ratio: float = 0.0                  # verse test: min width ratio of the two sides
    verse_gap: float = 3.5                    # verse test: max gap, x line height
    verse_w: float = 11.0                     # a gutter between short equal paired lines (<= verse_w x line height) is a verse gap: read across
    columns: float = 1.0                      # >0: column-aware reading order, gutter >= columns x median line height
    order: str = "rules"                      # rules (columns/verse/table above) | z7 (learned order over boxes, rules off)
    order_ckpt: str = "runs/z7/order_v1.pt"
    auto_invert: bool = True                  # light text on a dark background: invert (median < 128)
    strip_tight: bool = True                  # row-trim the strip (else the whole image)
    # short single lines (aspect >= short_aspect but < strip_aspect, e.g. 1-3 word slide lines): the finder often
    # fragments them into tiny boxes or finds nothing. Read the image whole when it finds nothing, every box it
    # finds overlaps one line vertically, or its boxes cover < 10% of the image;
    # only when the ink fills >= half the image height, so a lone line on a big page is not read whole,
    # and not when the finder found a real line (>= 10 px) under 30% of the image height (a page) (v0.3 gap study 2026-12-17; 0 = off)
    short_aspect: float = 1.0
    # crop margins, fraction of box height (0 = what the recogniser was trained on)
    my: float = 0.0
    mx: float = 0.0
    # classic finder
    sm: float = 1.5
    C: int = 15
    # running header / page-number tagging (layout study 2026-12-17): "" = off; "tag" = PageResult.roles only;
    # "drop" = also leave header/footer rows out of PageResult.text (body text, the Wikisource convention)
    hf: str = ""
    hf_ckpt: str = "runs/hf/tagger_v3.pkl"
    extra: dict = field(default_factory=dict)  # free slot for new components


@dataclass
class PageResult:
    text: str
    lines: list                               # [(row_index, (l, t, r, b), text)]
    confidences: list = field(default_factory=list)   # per line, same order as lines (see Ours.__call__)
    roles: list = field(default_factory=list) # per row: body | header | footer (Config.hf on), else empty


FINDERS: dict[str, Callable[[Config], Callable[[np.ndarray], list]]] = {}
RECOGNISERS: dict[str, Callable[[Config], Callable[[list], list]]] = {}


def register_finder(name):
    """Decorate f(cfg) -> (gray -> rows of boxes, top-down, right-to-left)."""
    def d(f):
        FINDERS[name] = f
        return f
    return d


def register_recogniser(name):
    """Decorate f(cfg) -> (list of gray crops -> list of strings)."""
    def d(f):
        RECOGNISERS[name] = f
        return f
    return d


def _p(s):
    p = Path(s)
    return str(p if p.is_absolute() else ROOT / p)


@register_finder("ourdet")
def _ourdet(cfg):
    from .detector import OurDet
    det = OurDet(_p(cfg.det_ckpt), cfg.device, thr=cfg.thr, thr_full=cfg.thr_full, conf=cfg.conf, min_h=cfg.min_h,
                 assign=cfg.assign, reach=cfg.reach, norm_h=cfg.norm_h, norm_tol=cfg.norm_tol, max_up=cfg.det_max_up)
    return det.boxes


@register_recogniser("ours")
def _ours(cfg):
    from .recognizer import Ours
    meta = None
    if cfg.lm_ckpt:
        import json
        meta = json.loads(Path(_p(cfg.lm_ckpt)).with_suffix(".json").read_text(encoding="utf-8"))
    return Ours(_p(cfg.rec_ckpt), dev=cfg.device, lm=_p(cfg.lm_ckpt) if cfg.lm_ckpt else None, lm_meta=meta,
                alpha=cfg.lm_alpha, beta=cfg.lm_beta, beam=cfg.beam, squeeze=cfg.lm_squeeze, impl=cfg.lm_impl)


# ---- box post-processing (pure functions, shared with experiments/e1_score.py)

def grow_v(rows, f):
    """Extend each box up/down by f x its height, never past the midpoint of the
    gap to a horizontally overlapping neighbour."""
    if f <= 0:
        return rows
    allb = [b for row in rows for b in row]
    out = []
    for row in rows:
        nr = []
        for (l, t, r, b) in row:
            h = b - t
            nt, nb = t - f * h, b + f * h
            for (l2, t2, r2, b2) in allb:
                if min(r, r2) - max(l, l2) <= 0 or (l2, t2, r2, b2) == (l, t, r, b):
                    continue
                if b2 <= t:
                    nt = max(nt, (b2 + t) / 2)
                elif t2 >= b:
                    nb = min(nb, (b + t2) / 2)
            nr.append((l, min(t, nt), r, max(b, nb)))
        out.append(nr)
    return out


def ink_span(gray):
    """Rows from the first to the last inked row (a cropped line fills most of its height; a sparse page does not)."""
    import cv2
    _, m = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys = np.flatnonzero(m.mean(1) > 0.01)
    return int(ys[-1] - ys[0] + 1) if len(ys) else 0


def n_text_bands(gray):
    """Number of text lines in an image by its horizontal ink profile: rows with
    ink, small gaps merged (marks, dots), bands under 40% of the tallest dropped."""
    import cv2
    _, m = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    prof = m.mean(1) > 0.01
    bands, y = [], 0
    while y < len(prof):
        if prof[y]:
            z = y
            while z < len(prof) and prof[z]:
                z += 1
            bands.append([y, z]); y = z
        else:
            y += 1
    if not bands:
        return 0
    hmax = max(b - a for a, b in bands)
    merged = [bands[0]]
    for a, b in bands[1:]:
        if a - merged[-1][1] < 0.25 * hmax:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    hmax = max(b - a for a, b in merged)
    return sum(1 for a, b in merged if b - a >= 0.4 * hmax)


def _gutter(boxes, min_gap):
    """x of the widest vertical gap no box covers (inside the boxes' x-extent), or None."""
    iv = sorted((b[0], b[2]) for b in boxes)
    best, end = None, iv[0][1]
    for l, r in iv[1:]:
        if l - end >= min_gap and (best is None or l - end > best[1] - best[0]):
            best = (end, l)
        end = max(end, r)
    return None if best is None else (best[0] + best[1]) / 2


def _hchunks(boxes):
    """Split into top-to-bottom chunks at y gaps that no box spans."""
    bs = sorted(boxes, key=lambda b: b[1])
    out, cur, bottom = [], [bs[0]], bs[0][3]
    for b in bs[1:]:
        if b[1] >= bottom:
            out.append(cur); cur = [b]
        else:
            cur.append(b)
        bottom = max(bottom, b[3])
    out.append(cur)
    return out


def _leaf_rows(boxes):
    """Boxes of one column stretch -> rows (vertical overlap), each right to left."""
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        if rows:
            r = rows[-1]; t, bt = min(x[1] for x in r), max(x[3] for x in r)
            if min(bt, b[3]) - max(t, b[1]) > 0.5 * min(bt - t, b[3] - b[1]):
                r.append(b); continue
        rows.append([b])
    return [sorted(r, key=lambda b: -(b[0] + b[2])) for r in rows]


def _is_verse(right, left, max_w, ratio=0.8, max_gap=3.5, min_pair=0.5):
    """A gap between two half-lines of verse, not a column gutter: both sides
    hold several short lines (median width <= max_w x line height) of about
    equal width, the gap is narrow, and most lines pair up at the same height."""
    if min(len(right), len(left)) < 3:
        return False
    h = float(np.median([b[3] - b[1] for b in right + left]))
    rw = float(np.median([b[2] - b[0] for b in right])); lw = float(np.median([b[2] - b[0] for b in left]))
    gap = min(b[0] for b in right) - max(b[2] for b in left)
    if max(rw, lw) > max_w * h or min(rw, lw) < ratio * max(rw, lw) or gap > max_gap * h:
        return False
    a, o = (right, left) if len(right) <= len(left) else (left, right)
    hit = sum(any(abs((y[1] + y[3]) / 2 - (x[1] + x[3]) / 2) < 0.25 * (x[3] - x[1]) for y in o) for x in a)
    return hit / len(a) >= min_pair


def _is_table(right, left, max_w, min_pair=0.7):
    """Table cells, read row by row: short lines (median <= max_w x line
    height) on both sides, any gap, and the smaller side's lines nearly all
    have a partner at the same height on the other side."""
    h = float(np.median([b[3] - b[1] for b in right + left]))
    if max(float(np.median([b[2] - b[0] for b in s])) for s in (right, left)) > max_w * h:
        return False
    a, o = (right, left) if len(right) <= len(left) else (left, right)
    hit = sum(any(min(x[3], y[3]) - max(x[1], y[1]) > 0.3 * min(x[3] - x[1], y[3] - y[1]) for y in o) for x in a)
    return hit / len(a) >= min_pair


def reading_order(rows, min_gap, verse_w=9.0, verse_ratio=0.8, verse_gap=3.5, table_w=0.0, table_pair=0.7):
    """Column-aware order (recursive XY-cut, right column first): a band is
    split at a column gutter before it is split at line gaps, and consecutive
    line chunks that share a gutter are kept together, so two aligned columns
    are not read line-interleaved."""
    boxes = [tuple(b) for r in rows for b in r]
    if not boxes:
        return []
    rid = {}
    for i, r in enumerate(rows):
        for j, b in enumerate(r):
            rid.setdefault(tuple(b), (i, j))

    def det_rows(bx):
        """The detector's own rows and box order, restricted to these boxes."""
        g = {}
        for b in sorted(bx, key=lambda b: rid[b]):
            g.setdefault(rid[b][0], []).append(b)
        return [g[k] for k in sorted(g)]

    def order(bx, depth=0):
        if len(bx) <= 1 or depth > 40:
            return det_rows(bx)
        g = _gutter(bx, min_gap)
        if g is not None:
            right = [b for b in bx if (b[0] + b[2]) / 2 >= g]; left = [b for b in bx if (b[0] + b[2]) / 2 < g]
            if right and left:
                if (table_w and _is_table(right, left, table_w, table_pair)) or                         (verse_w and _is_verse(right, left, verse_w, verse_ratio, verse_gap)):
                    return _leaf_rows(bx)
                return order(right, depth + 1) + order(left, depth + 1)
        ch = _hchunks(bx)
        if len(ch) == 1:
            return det_rows(bx)
        out, grp = [], []
        for c in ch:
            if grp and _gutter(grp, min_gap) is not None and _gutter(grp + c, min_gap) is not None:
                grp = grp + c
            else:
                if grp:
                    out += order(grp, depth + 1) if _gutter(grp, min_gap) is not None else det_rows(grp)
                grp = list(c)
        out += order(grp, depth + 1) if _gutter(grp, min_gap) is not None else det_rows(grp)
        return out

    return order(boxes)


def tighten(gray, rows, on=True):
    """Trim each box's top/bottom rows that hold no ink (Otsu inside the box)."""
    if not on:
        return rows
    import cv2
    H, W = gray.shape
    out = []
    for row in rows:
        nr = []
        for (l, t, r, b) in row:
            y0, y1, x0, x1 = max(0, int(t)), min(H, int(b)), max(0, int(l)), min(W, int(r))
            c = gray[y0:y1, x0:x1]
            if c.size == 0 or y1 - y0 < 6:
                nr.append((l, t, r, b)); continue
            _, m = cv2.threshold(c, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ys = np.nonzero(m.sum(1) >= max(2, 0.004 * (x1 - x0)))[0]
            nr.append((l, y0 + ys[0], r, y0 + ys[-1] + 1) if len(ys) else (l, t, r, b))
        out.append(nr)
    return out


def crop_boxes(gray, boxes, my, mx):
    """[(box, crop)] for boxes at least 6x6 after margins."""
    H, W = gray.shape
    out = []
    for bx in boxes:
        l, t, r, b = bx
        h = b - t
        y0, y1 = max(0, int(t - my * h)), min(H, int(b + my * h))
        x0, x1 = max(0, int(l - mx * h)), min(W, int(r + mx * h))
        if y1 - y0 >= 6 and x1 - x0 >= 6:
            out.append((bx, np.ascontiguousarray(gray[y0:y1, x0:x1])))
    return out


def crops(gray, boxes, my, mx):
    return [c for _, c in crop_boxes(gray, boxes, my, mx)]


class Pipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        if self.cfg.finder not in FINDERS or self.cfg.recogniser not in RECOGNISERS:
            raise KeyError(f"unknown component; finders {list(FINDERS)}, recognisers {list(RECOGNISERS)}")
        self.find = FINDERS[self.cfg.finder](self.cfg)
        self.rec = RECOGNISERS[self.cfg.recogniser](self.cfg)
        self.orderer = None
        if self.cfg.order == "z7":
            raise ValueError("order='z7' is not part of this release; use order='rules'")
            self.orderer = Orderer(_p(self.cfg.order_ckpt), self.cfg.device)
        self.tagger = None
        if self.cfg.hf:
            assert self.cfg.hf in ("tag", "drop"), "hf: '' | tag | drop"
            raise ValueError("Config.hf (header/footer tagging) is not part of this release")
            self.tagger = Tagger(_p(self.cfg.hf_ckpt))

    def prep(self, gray):
        gray = np.asarray(gray, dtype=np.uint8)
        if self.cfg.auto_invert and np.median(gray) < 128:
            gray = 255 - gray
        return gray

    def rows(self, gray):
        gray = self.prep(gray)
        H, W = gray.shape
        if self.cfg.strip_aspect and W >= self.cfg.strip_aspect * H and n_text_bands(gray) <= 1:
            return tighten(gray, [[(0, 0, W, H)]], self.cfg.tight and self.cfg.strip_tight)
        rows = self.find(gray)
        if self.cfg.finder == "ourdet":
            rows = tighten(gray, grow_v(rows, self.cfg.gv), self.cfg.tight)
        if self.cfg.short_aspect and W >= self.cfg.short_aspect * H and n_text_bands(gray) <= 1 \
                and ink_span(gray) >= 0.5 * H:
            bs = [b for r in rows for b in r]
            area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in bs)
            page_like = any(10 <= b[3] - b[1] < 0.3 * H for b in bs)   # a real text line far smaller than the image
            if not page_like and (not bs or max(b[1] for b in bs) < min(b[3] for b in bs) or area < 0.1 * W * H):
                return tighten(gray, [[(0, 0, W, H)]], self.cfg.tight and self.cfg.strip_tight)
        if self.orderer is not None and rows:
            return [[b] for b in self.orderer.order([tuple(b) for r in rows for b in r], W, H)]
        if self.cfg.columns and rows:
            hs = [b[3] - b[1] for r in rows for b in r]
            rows = reading_order(rows, self.cfg.columns * float(np.median(hs)), self.cfg.verse_w,
                                 self.cfg.verse_ratio, self.cfg.verse_gap, self.cfg.table_w, self.cfg.table_pair)
        return rows

    def page(self, gray) -> PageResult:
        gray = self.prep(gray)
        lines, out, confs = [], [], []
        rows = self.rows(gray)
        roles = self.tagger.roles(rows, *gray.shape) if self.tagger else []
        bcs = [crop_boxes(gray, row, self.cfg.my, self.cfg.mx) for row in rows]
        flat = [c for bc in bcs for _, c in bc]
        allt = self.rec(flat, with_conf=True) if flat else []     # one call per page: the LM beam steps all lines together (v0.3)
        k = 0
        for i, bc in enumerate(bcs):
            res = allt[k:k + len(bc)]; k += len(bc)
            texts = [t for t, _ in res]
            confs += [c for _, c in res]
            lines += [(i, tuple(int(v) for v in bx), t) for (bx, _), t in zip(bc, texts)]
            if not (self.cfg.hf == "drop" and roles and roles[i] != "body"):
                out.append(" ".join(texts))
        return PageResult("\n".join(out), lines, confs, roles)


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser(description="Arabic printed page OCR")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--json", help="write one JSON line per page here")
    for k, v in asdict(Config()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        elif not isinstance(v, dict):
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = vars(ap.parse_args(argv))
    imgs, jpath = a.pop("images"), a.pop("json")
    ocr = Pipeline(Config(**a))
    fo = open(jpath, "w", encoding="utf-8") if jpath else None
    for p in imgs:
        r = ocr.page(np.asarray(Image.open(p).convert("L")))
        if fo:
            fo.write(json.dumps({"image": p, "text": r.text, "lines": r.lines, "confidences": r.confidences, "config": asdict(ocr.cfg)}, ensure_ascii=False) + "\n")
        else:
            sys.stdout.write(f"== {p}\n{r.text}\n")
    if fo:
        fo.close()


if __name__ == "__main__":
    main()
