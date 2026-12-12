"""Z4 Step Zero: classical (no learning) text-line finder for printed pages.

  1. adaptive threshold -> ink mask; drop specks
  2. typical glyph height h = median height of mid-size components
  3. smear ink horizontally by sm*h -> word/line blobs (column gutters stay open)
  4. keep blobs of text height; attach dots and harakat (small components
     above/below a blob) to the nearest blob that overlaps them horizontally
  5. group blobs into rows (top to bottom), right to left inside a row

Returns rows of [x0, y0, x1, y1], the same shape as PPOCRPage.boxes.
"""
import cv2
import numpy as np


def rows_of(boxes):
    boxes = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2)
    rows = []
    for b in boxes:
        if rows and (b[1] + b[3]) / 2 < rows[-1][0]:
            rows[-1][1].append(b); rows[-1][0] = max(rows[-1][0], b[3] - 0.3 * (b[3] - b[1]))
        else:
            rows.append([b[3] - 0.3 * (b[3] - b[1]), [b]])
    return [sorted(r[1], key=lambda b: -b[2]) for r in rows]


def find_lines(gray, sm=1.5, block=0.0, C=15, max_h=4.0):
    H, W = gray.shape
    bs = int(block * H) | 1 if block else max(31, (W // 40) | 1)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, bs, C)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    st = st[1:]
    keep = st[:, 4] >= 4
    mid = st[keep & (st[:, 4] >= 30) & (st[:, 3] < H / 20)]
    if len(mid) < 10:
        return []
    h = float(np.median(mid[:, 3]))
    big = keep & (st[:, 3] >= 0.5 * h) & (st[:, 3] <= max_h * 2 * h)
    m = np.isin(lab, np.flatnonzero(big) + 1).astype(np.uint8)
    k = max(3, int(round(sm * h)))
    sme = cv2.dilate(m, np.ones((1, k), np.uint8))
    n2, _, st2, _ = cv2.connectedComponentsWithStats(sme, connectivity=8)
    blobs = []
    for x, y, w, hh, a in st2[1:]:
        if 0.5 * h <= hh <= max_h * h and w >= h:
            # undo the dilation's horizontal growth
            blobs.append([x + k // 2, y, x + w - k // 2, y + hh])
    if not blobs:
        return []
    B = np.array(blobs, np.float64)
    small = st[keep & ~big]
    for x, y, w, hh, a in small:
        cx0, cx1, cy0, cy1 = x, x + w, y, y + hh
        ov = (np.minimum(B[:, 2], cx1) - np.maximum(B[:, 0], cx0)) > 0
        gap = np.maximum(B[:, 1] - cy1, cy0 - B[:, 3])
        ok = ov & (gap < 0.8 * h)
        if ok.any():
            j = np.flatnonzero(ok)[np.argmin(gap[ok])]
            B[j] = [min(B[j, 0], cx0), min(B[j, 1], cy0), max(B[j, 2], cx1), max(B[j, 3], cy1)]
    out = [[int(max(0, a)), int(max(0, b)), int(min(W, c)), int(min(H, d))] for a, b, c, d in B]
    return rows_of(out)
