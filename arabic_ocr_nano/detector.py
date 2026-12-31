"""Z4 line detector: small U-Net at half the input resolution.

Channel 0 marks the CORE of each text line (central CORE of the line height,
ends pulled in by END x height). Channel 1 (2-channel models) marks the whole
tight line box. Boxes:
  1-channel  core components grown back by the fixed ratios (fails on real
             scans: cores come out fatter, boxes span two lines)
  2-channel  each core grows only inside the text mask, nearest core first
             (PSENet-style), box = bounding box of the grown region

Input: page resized to height IN_H (gray, ink = 1), padded to a multiple of 16.
"""
import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as Fn
except ImportError:                       # ONNX backend only: torch not installed
    torch = Fn = None
    class nn:                             # noqa: N801  (stub so the class bodies still define)
        Module = object

def _load(ckpt, dev):
    """Weights: safetensors (release) or a torch state dict (repo)."""
    if str(ckpt).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(ckpt), device=str(dev))
    return torch.load(ckpt, map_location=dev, weights_only=True)

def _ort_session(path, dev):
    """ONNX Runtime session; CUDA provider when dev is cuda and available, else CPU."""
    import onnxruntime as ort
    prov = ["CPUExecutionProvider"]
    if str(dev).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        prov.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(path), providers=prov)

CORE, END, IN_H = 0.4, 0.2, 1024


def cb(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class LineDet(nn.Module):
    def __init__(self, c=16, out=1):
        super().__init__()
        self.s1 = cb(1, c)
        self.s2 = nn.Sequential(cb(c, 2 * c, 2), cb(2 * c, 2 * c))
        self.s3 = nn.Sequential(cb(2 * c, 4 * c, 2), cb(4 * c, 4 * c))
        self.s4 = nn.Sequential(cb(4 * c, 6 * c, 2), cb(6 * c, 6 * c))
        self.s5 = nn.Sequential(cb(6 * c, 8 * c, 2), cb(8 * c, 8 * c, d=2), cb(8 * c, 8 * c, d=4))
        self.u4, self.u3, self.u2 = cb(14 * c, 6 * c), cb(10 * c, 4 * c), cb(6 * c, 2 * c)
        self.head = nn.Conv2d(2 * c, out, 1)

    def forward(self, x):
        x2 = self.s2(self.s1(x)); x3 = self.s3(x2); x4 = self.s4(x3); x5 = self.s5(x4)
        up = lambda a, b: torch.cat([Fn.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.u4(up(x5, x4)); y = self.u3(up(y, x3)); y = self.u2(up(y, x2))
        return self.head(y)            # logits at 1/2 resolution


def core_box(b):
    x0, y0, x1, y1 = b
    h = y1 - y0; cy = (y0 + y1) / 2
    e = min(END * h, max(0, (x1 - x0) / 2 - 1))
    return x0 + e, cy - CORE * h / 2, x1 - e, cy + CORE * h / 2


class OurDet:
    def __init__(self, ckpt, dev="cuda", thr=0.5, grow=1.0, split=True, thr_full=0.5, min_w=1.0, conf=0.0, min_h=0.0, assign="max", reach=1.0, norm_h=0.0, norm_tol=1.25, max_up=0.0):
        if str(ckpt).endswith(".onnx"):           # ONNX backend (no torch needed)
            self.sess, self.m = _ort_session(ckpt, dev), None
            o = self.sess.get_outputs()[0].shape[1]
        else:
            self.sess = None
            sd = _load(ckpt, dev)
            c, o = sd["s1.0.weight"].shape[0], sd["head.weight"].shape[0]
            self.m = LineDet(c, o).to(dev).eval(); self.m.load_state_dict(sd)
        self.out = o
        self.dev, self.thr, self.grow, self.split, self.thr_full, self.min_w = dev, thr, grow, split, thr_full, min_w
        self.conf, self.min_h = conf, min_h
        self.max_up = max_up   # >0: the first pass enlarges the image at most this much (P8)
        self.assign, self.reach, self.norm_h, self.norm_tol = assign, reach, norm_h, norm_tol

    def prob(self, gray, in_h=IN_H):
        import cv2
        H, W = gray.shape
        if W > 1.4 * H:  # wide strips (single lines): pad below to a page-like aspect so the scale stays page-like
            gray = np.pad(gray, ((0, int(np.ceil(W / 1.4)) - H), (0, 0)), constant_values=int(np.median(gray)))
            H = gray.shape[0]
        r = in_h / H
        h, w = in_h, max(16, int(round(W * r)))
        x = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        x = np.pad(x, ((0, (-h) % 16), (0, (-w) % 16)), constant_values=255)
        if self.sess is not None:
            lg = self.sess.run(None, {"image": ((255 - x).astype(np.float32) / 255)[None, None]})[0]
            return (1 / (1 + np.exp(-lg[0]))).astype(np.float32), r
        t = torch.from_numpy(255 - x).to(self.dev).float().div_(255)[None, None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=str(self.dev).startswith("cuda")):
            return torch.sigmoid(self.m(t).float())[0].cpu().numpy(), r

    def boxes(self, gray):
        in_h = IN_H
        if self.max_up:
            # v0.3 study P8: small crops (1-3 lines from a page or screen) were enlarged 6-11x to IN_H; their
            # line cores broke into word-sized pieces of normal height, so norm_h could not see it. Cap the
            # first-pass enlargement of the (aspect-padded) image; pages (enlarged < 3x) are unchanged.
            H, W = gray.shape
            Hp = max(H, int(np.ceil(W / 1.4))) if W > 1.4 * H else H
            in_h = int(min(IN_H, self.max_up * Hp))
        P, r = self.prob(gray, in_h)
        if self.norm_h and self.out == 2:
            # scale normalisation: rerun so the median core height matches what training saw
            # (synthetic pages: median core 5 output px). Large-script pages were far outside it.
            import cv2
            _, _, st, _ = cv2.connectedComponentsWithStats((P[0] > self.thr).astype(np.uint8), connectivity=8)
            wide = st[1:][st[1:, 2] > 4 * st[1:, 3]]
            if len(wide) >= 3:
                f = self.norm_h / float(np.median(wide[:, 3]))
                if abs(np.log(f)) > np.log(self.norm_tol):
                    P, r = self.prob(gray, int(np.clip(IN_H * f, 384, 2048)))
        return self._grown(gray, P, r) if self.out == 2 else self._ratio(gray, P[0], r)

    def _grown(self, gray, P, r):
        import cv2
        from .lineseg import rows_of
        H, W = gray.shape
        s = 2 / r
        n, lab, st, _ = cv2.connectedComponentsWithStats((P[0] > self.thr).astype(np.uint8), connectivity=8)
        # drop weak or tiny cores (paper texture, page edges): mean core prob
        # below conf, or core height under min_h x the median height of wide cores
        if n > 1 and (self.conf or self.min_h):
            mean = np.bincount(lab.ravel(), weights=P[0].ravel(), minlength=n) / np.maximum(1, st[:, 4])
            wide = st[1:][st[1:, 2] > 4 * st[1:, 3]]
            med = float(np.median(wide[:, 3])) if len(wide) else 0.0
            bad = (mean < self.conf) | (st[:, 3] < self.min_h * med)
            bad[0] = False
            lab[bad[lab]] = 0
        full = (P[1] > self.thr_full) | (lab > 0)
        if self.assign == "nearest":
            # each text-mask pixel joins its nearest core (fair split of the gap between lines).
            # The old max-label dilation gave every tie to the higher label, i.e. the lower line,
            # so where the mask bridges two lines each box grew up over the line above it.
            _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(lab > 0)
            pix2lab = np.zeros(int(near.max()) + 1, np.int32)
            pix2lab[near[ys, xs]] = lab[ys, xs]
            grown = pix2lab[near]
            dist = cv2.distanceTransform((lab == 0).astype(np.uint8), cv2.DIST_L2, 5)
            lab = np.where(full & (dist <= 64), grown, 0).astype(np.int32)
        else:
            lab = lab.astype(np.float32)
            k = np.ones((3, 3), np.uint8)
            for _ in range(64):                       # grow cores into the text mask, one pixel per pass
                grown = cv2.dilate(lab, k)
                add = (lab == 0) & full & (grown > 0)
                if not add.any():
                    break
                lab[add] = grown[add]
            lab = lab.astype(np.int32)
        out = []
        for i in range(1, n):
            ys, xs = np.nonzero(lab == i)
            if len(xs) < 3:
                continue
            if self.assign == "nearest":
                # a core is the middle 40% of its line (z4 labels): the line can reach at most
                # 0.75 core heights above and below it, plus a margin for marks
                cx, cy, cw, ch = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
                m = self.reach * ch
                keep = (ys >= cy - m) & (ys < cy + ch + m) & (xs >= cx - 2 * ch) & (xs < cx + cw + 2 * ch)
                ys, xs = ys[keep], xs[keep]
                if len(xs) < 3:
                    continue
            x0, x1, y0, y1 = xs.min() * s, (xs.max() + 1) * s, ys.min() * s, (ys.max() + 1) * s
            if x1 - x0 < self.min_w * (y1 - y0) and (y1 - y0) * (x1 - x0) < 4 * s * s * 9:
                continue
            out.append([max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))])
        return rows_of(out)

    def _ratio(self, gray, p, r):
        import cv2
        from .lineseg import rows_of
        H, W = gray.shape
        n, lab, st, _ = cv2.connectedComponentsWithStats((p > self.thr).astype(np.uint8), connectivity=8)
        s = 2 / r       # output px -> original px
        comps = [tuple(v) for v in st[1:] if v[4] >= 3]
        if self.split and comps:
            # cores of adjacent lines can touch: cut components much taller than
            # the median core at the weakest rows of the probability profile
            med = float(np.median([c[3] for c in comps if c[2] > 4 * c[3]] or [c[3] for c in comps]))
            new = []
            for bx, by, bw, bh, a in comps:
                k = int(round(bh / max(1.0, med)))
                if k < 2 or bh < 1.6 * med:
                    new.append((bx, by, bw, bh, a)); continue
                prof = p[by:by + bh, bx:bx + bw].mean(1)
                cuts = [0]
                for j in range(1, k):
                    c = int(j * bh / k); lo, hi = max(cuts[-1] + 1, c - int(med / 2)), min(bh - 1, c + int(med / 2))
                    cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else c)
                cuts.append(bh)
                for y0, y1 in zip(cuts, cuts[1:]):
                    if y1 - y0 >= 1:
                        new.append((bx, by + y0, bw, y1 - y0, a))
            comps = new
        out = []
        for bx, by, bw, bh, a in comps:
            ch = bh * s
            fh = ch / CORE * self.grow
            cy = (by + bh / 2) * s
            e = END * fh
            out.append([max(0, int(bx * s - e)), max(0, int(cy - fh / 2)), min(W, int((bx + bw) * s + e)), min(H, int(cy + fh / 2))])
        return rows_of(out)
