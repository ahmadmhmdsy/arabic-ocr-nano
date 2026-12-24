"""Train or fine-tune the line detector on your own page images (same recipe as training).

The detector marks text lines on a page. It learns from page images where every text line has a
box. Two data layouts are accepted:

  1. a JSONL file, one page per line (image paths are relative to the JSONL file):
         {"image": "pages/0001.png", "boxes": [[x0, y0, x1, y1], ...]}
  2. a folder of pairs: 0001.png + 0001.json, where the JSON is the list of boxes.

Boxes are in pixels of that image, one box per text line, tight around the ink. Box EVERY text
line on the page (titles, footnotes, page numbers too): unboxed text is learnt as "not text".
Mark lines in each column separately.

    python -m arabic_ocr_nano.det_train --train train.jsonl --val val.jsonl --out my_det.safetensors
    python -m arabic_ocr_nano.det_train --train pages/ --val val_pages/ --out my_det.safetensors --onnx
    python -m arabic_ocr_nano.det_train ... --scratch --steps 15000 --lr 2e-3   # v2 from scratch

Then use it:  Pipeline(Config(det_ckpt="/abs/path/my_det.safetensors"))   (or the .onnx)

What it does, as for the shipped detector: each sample is a page scaled so its height is about
1024 px (x 0.6 to 1.4), a random 512 x 512 crop, scan-like noise, and two targets at half
resolution: the line core (the middle 40% of each box, ends trimmed) and the full box.
Loss: binary cross-entropy + dice. Validation: pixel F1 of the core mask on your val pages; the
weights from the step with the best F1 are saved. Pixel F1 is a training signal only: check the
final model on real pages of your own with the full pipeline before you rely on it.
Needs torch and safetensors (pip install "arabic-ocr-nano[torch]"). A CUDA GPU is strongly
advised; the shipped detector was trained from scratch for 15000 steps of batch 12.
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch, torch.nn.functional as Fn
from PIL import Image

from .detector import LineDet, core_box, IN_H, _load
from .augment import degrade

CROP = 512


def load_pages(src):
    """[(image path, [[x0, y0, x1, y1], ...]), ...] from a JSONL file or a folder of png/json pairs."""
    src = Path(src)
    pages = []
    if src.is_dir():
        for js in sorted(src.glob("*.json")):
            img = next((js.with_suffix(e) for e in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
                        if js.with_suffix(e).exists()), None)
            if img is not None:
                pages.append((img, json.loads(js.read_text(encoding="utf-8"))))
    else:
        for row in src.read_text(encoding="utf-8").splitlines():
            if row.strip():
                d = json.loads(row)
                pages.append((src.parent / d["image"], d["boxes"]))
    return [(p, [[float(v) for v in b[:4]] for b in bx]) for p, bx in pages]


class Pages(torch.utils.data.Dataset):
    """Random scaled 512 x 512 crops with core + full-box masks at half resolution."""
    def __init__(self, pages, seed, n, out=2):
        self.pages, self.seed, self.n, self.out = pages, seed, n, out

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import cv2
        rng = random.Random(self.seed * 1_000_003 + i)
        path, boxes = self.pages[rng.randrange(len(self.pages))]
        img = np.asarray(Image.open(path).convert("L"))
        H, W = img.shape
        r = IN_H / H * rng.uniform(0.6, 1.4)
        img = cv2.resize(img, (max(1, int(W * r)), max(1, int(H * r))), interpolation=cv2.INTER_AREA)
        h, w = img.shape
        y0 = rng.randint(min(0, h - CROP), max(0, h - CROP)); x0 = rng.randint(min(0, w - CROP), max(0, w - CROP))
        out = np.full((CROP, CROP), 255, np.uint8)
        sy0, sx0 = max(0, y0), max(0, x0)
        sy1, sx1 = min(h, y0 + CROP), min(w, x0 + CROP)
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        m = np.zeros((2, CROP // 2, CROP // 2), np.uint8)
        for ch, f in ((0, core_box), (1, lambda b: b)):
            for b in boxes:
                a, bb, c, d = f([v * r for v in b])
                a, bb, c, d = (a - x0) / 2, (bb - y0) / 2, (c - x0) / 2, (d - y0) / 2
                cv2.rectangle(m[ch], (int(round(a)), int(round(bb))),
                              (max(int(round(a)), int(round(c)) - 1), max(int(round(bb)), int(round(d)) - 1)), 1, -1)
        return torch.from_numpy(255 - out)[None], torch.from_numpy(np.ascontiguousarray(m[:self.out]))


def page_noise(x, g):
    """Dark scanner edges (from training)."""
    B = x.shape[0]
    for k in range(B):
        if torch.rand(1, generator=g).item() < 0.5:
            side = int(torch.randint(4, (1,), generator=g)); wd = int(torch.randint(4, 40, (1,), generator=g))
            v = torch.tensor(float(torch.empty(1).uniform_(0.4, 1.0)), device=x.device)
            if side == 0: x[k, :, :, :wd] = torch.maximum(x[k, :, :, :wd], v)
            elif side == 1: x[k, :, :, -wd:] = torch.maximum(x[k, :, :, -wd:], v)
            elif side == 2: x[k, :, :wd] = torch.maximum(x[k, :, :wd], v)
            else: x[k, :, -wd:] = torch.maximum(x[k, :, -wd:], v)
    return x


def margin_noise(x, g):
    """Text-free noise (from training): bleed-through of a mirrored page, stains, speckle."""
    B, _, H, W = x.shape
    dev = x.device
    def p(q): return (torch.rand(B, 1, 1, 1, device=dev, generator=g) < q).float()
    def u(a, b): return torch.empty(B, 1, 1, 1, device=dev).uniform_(a, b)
    bleed = torch.flip(torch.roll(x, 1, 0), dims=[3])
    x = torch.maximum(x, p(0.3) * bleed * u(0.08, 0.3))
    lo = Fn.interpolate(torch.rand(B, 1, H // 32, W // 32, device=dev), size=(H, W), mode="bicubic", align_corners=False)
    x = torch.maximum(x, p(0.3) * (lo > u(0.75, 0.95)).float() * u(0.15, 0.5))
    sp = Fn.interpolate(torch.rand(B, 1, H // 4, W // 4, device=dev), size=(H, W), mode="nearest")
    x = torch.maximum(x, p(0.3) * ((torch.rand_like(x) < 0.03) & (sp > 0.85)).float() * u(0.4, 1.0))
    return x.clamp(0, 1)


def f1(logit, m):
    p = (logit > 0).float()
    tp = (p * m).sum()
    return float(2 * tp / (p.sum() + m.sum() + 1e-6))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="JSONL file or folder of png/json pairs")
    ap.add_argument("--val", required=True, help="pages never trained on (JSONL or folder)")
    ap.add_argument("--out", required=True, help="output .safetensors")
    ap.add_argument("--init", default=None, help="start weights (default: the shipped det.safetensors)")
    ap.add_argument("--scratch", action="store_true", help="random init instead of the shipped weights")
    ap.add_argument("--c", type=int, default=16, help="width (with --scratch; the shipped model is 16)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4, help="training from scratch used 2e-3")
    ap.add_argument("--aug", choices=["noisy", "clean"], default="noisy", help="scan-like noise, as in training")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--val_crops", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onnx", action="store_true", help="also export <out>.onnx")
    a = ap.parse_args(argv)
    dev = a.device
    if dev.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.85)
    torch.manual_seed(a.seed)

    tr, va = load_pages(a.train), load_pages(a.val)
    print(f"train {len(tr)} pages, val {len(va)} pages", flush=True)
    if not tr or not va:
        sys.exit("no pages found")
    model = LineDet(a.c if a.scratch else 16, 2).to(dev)
    if not a.scratch:
        model.load_state_dict(_load(a.init or str(Path(__file__).absolute().parent / "weights" / "det.safetensors"), dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    warm = min(200, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    use_amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    gc = torch.Generator(); gc.manual_seed(a.seed)

    vb = [Pages(va, 7, a.val_crops)[i] for i in range(a.val_crops)]
    vx = torch.stack([v[0] for v in vb]).float().div(255); vm = torch.stack([v[1] for v in vb]).float()

    def val_f1():
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            vl = torch.cat([model(vx[i:i + 16].to(dev)).float().cpu() for i in range(0, len(vx), 16)])
        model.train()
        return f1(vl[:, :1], vm[:, :1])

    best = val_f1()
    print(f"val core F1 before: {best:.4f}", flush=True)
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dl = torch.utils.data.DataLoader(Pages(tr, a.seed + 1, a.steps * a.batch), batch_size=a.batch,
                                     num_workers=a.workers, persistent_workers=a.workers > 0)
    t0, run = time.time(), None
    model.train()
    for step, (x, y) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True).float().div_(255); y = y.to(dev).float()
        if a.aug == "noisy":
            x = margin_noise(page_noise(degrade(x, g), gc), g)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x)
        lg = lg.float()
        p = torch.sigmoid(lg)
        dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
        loss = Fn.binary_cross_entropy_with_logits(lg, y) + dice.mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % a.eval_every == 0 or step == a.steps:
            v = val_f1()
            mark = ""
            if v > best:
                best, mark = v, "  (best)"
                best_sd = {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"step {step} loss {run:.4f} val core F1 {v:.4f}{mark} {time.time() - t0:.0f}s", flush=True)

    from safetensors.torch import save_file
    out = Path(a.out)
    save_file({k: v.contiguous().cpu() for k, v in best_sd.items()}, str(out))
    print(f"saved {out} (best val core F1 {best:.4f})")
    if a.onnx:
        model.load_state_dict(best_sd); model.eval().cpu()
        torch.onnx.export(model, torch.rand(1, 1, 640, 480), str(out.with_suffix(".onnx")), dynamo=False, opset_version=17,
                          input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {2: "h", 3: "w"}, "logits": {2: "h2", 3: "w2"}})
        print("saved", out.with_suffix(".onnx"))


if __name__ == "__main__":
    main()
