"""Fine-tune the line recogniser on your own line images (CTC, same recipe as training).

Data: a JSONL file, one line per text line image:
    {"image": "lines/0001.png", "text": "النص كما يظهر في الصورة"}
Image paths are relative to the JSONL file. Each image is ONE text line, cropped to the line,
dark text on light paper. The text must use the model's character set (Arabic letters with
optional diacritics, Arabic and Western digits, Latin letters, common punctuation); lines with
other characters are skipped and counted.

    python -m arabic_ocr_nano.finetune --train train.jsonl --val val.jsonl --out my_rec.safetensors
    python -m arabic_ocr_nano.finetune ... --onnx      # also write my_rec.onnx

Then use it:  Pipeline(Config(rec_ckpt="/abs/path/my_rec.safetensors"))

Keep a validation set that is never trained on; the script reports its CER before and after, and
saves the weights from the step with the lowest validation CER.
Needs torch and safetensors (pip install "arabic-ocr-nano[torch]"). A CUDA GPU is used if present.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image

from . import charset as C
from .recognizer import LineNet, _load, _resize_h
from .augment import degrade

H, STRIDE = 32, 2


def encode(text):
    """Text -> CTC target ids, in the order the model emits them (see charset.to_scan_order)."""
    return [C.TOK_ID[u] for u in reversed(C.to_scan_order(C.clusters(text)))]


def load_set(path):
    path = Path(path)
    ims, ys, texts, skipped = [], [], [], {"charset": 0, "too_short": 0, "unreadable": 0}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        try:
            y = encode(r["text"].strip())
        except (ValueError, KeyError):
            skipped["charset"] += 1; continue
        try:
            im = np.asarray(Image.open(path.parent / r["image"]).convert("L"))
        except OSError:
            skipped["unreadable"] += 1; continue
        im = _resize_h(im, H)
        reps = sum(a == b for a, b in zip(y, y[1:]))
        if im.shape[1] // STRIDE < len(y) + reps or not y:
            skipped["too_short"] += 1; continue
        ims.append(im); ys.append(y); texts.append(r["text"].strip())
    return ims, ys, texts, skipped


def batch(ims, ys, idx, dev):
    ws = [ims[i].shape[1] for i in idx]
    W = max(ws) + (-max(ws)) % 4
    x = np.zeros((len(idx), 1, H, W), np.uint8)
    for k, i in enumerate(idx):
        x[k, 0, :, :ws[k]] = 255 - ims[i]
    x = torch.from_numpy(x).to(dev).float().div_(255)
    tgt = torch.tensor([t for i in idx for t in ys[i]], dtype=torch.long)
    return x, tgt, torch.tensor([len(ys[i]) for i in idx]), torch.tensor([w // STRIDE for w in ws])


def decode(row, w):
    seq, last = [], 0
    for t in row[:w // STRIDE]:
        if t != last and t != 0:
            seq.append(int(t))
        last = t
    return C.units_to_text(C.from_scan_order([C.VOCAB[t] for t in reversed(seq)]))


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


@torch.no_grad()
def cer(model, ims, texts, dev, bs=64):
    model.eval()
    e = n = 0
    for s in range(0, len(ims), bs):
        idx = list(range(s, min(len(ims), s + bs)))
        x, _, _, il = batch(ims, [[0]] * len(ims), idx, dev)
        p = model(x).argmax(-1).cpu().numpy()
        for k, i in enumerate(idx):
            e += edit(decode(p[k], int(il[k]) * STRIDE), texts[i]); n += len(texts[i])
    model.train()
    return 100.0 * e / max(1, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True, help="output .safetensors")
    ap.add_argument("--init", default=None, help="start weights (default: the shipped rec.safetensors)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="lower than training (1e-3): we start from trained weights")
    ap.add_argument("--aug", choices=["noisy", "clean"], default="noisy", help="scan-like augmentation, as in training")
    ap.add_argument("--freeze_trunk", action="store_true", help="train only the sequence head (small data sets)")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onnx", action="store_true", help="also export <out>.onnx")
    a = ap.parse_args(argv)
    dev = a.device
    if dev.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.85)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

    tr = load_set(a.train); va = load_set(a.val)
    print(f"train {len(tr[0])} lines (skipped {tr[3]}), val {len(va[0])} lines (skipped {va[3]})", flush=True)
    if not tr[0] or not va[0]:
        sys.exit("no usable lines")
    init = a.init or str(Path(__file__).absolute().parent / "weights" / "rec.safetensors")
    model = LineNet(vocab=len(C.VOCAB)).to(dev)
    model.load_state_dict(_load(init, dev))
    if a.freeze_trunk:
        for p in model.f.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    warm = min(200, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best = cer(model, va[0], va[2], dev)
    print(f"val CER before: {best:.2f}%", flush=True)
    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    if a.freeze_trunk:
        model.f.eval()
    t0, run = time.time(), None
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, len(tr[0]), a.batch)
        x, tgt, tl, il = batch(tr[0], tr[1], idx, dev)
        if a.aug == "noisy":
            x = degrade(x, None)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x)
        loss = ctc(Fn.log_softmax(lg.float(), -1).transpose(0, 1), tgt, il, tl)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(opt); scaler.update(); sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % a.eval_every == 0 or step == a.steps:
            v = cer(model, va[0], va[2], dev)
            if a.freeze_trunk:
                model.f.eval()
            mark = ""
            if v < best:
                best, mark = v, "  (best)"
                best_sd = {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"step {step} loss {run:.3f} val CER {v:.2f}%{mark} {time.time() - t0:.0f}s", flush=True)

    from safetensors.torch import save_file
    out = Path(a.out)
    save_file({k: v.contiguous().cpu() for k, v in best_sd.items()}, str(out))
    print(f"saved {out} (best val CER {best:.2f}%)")
    if a.onnx:
        model.load_state_dict(best_sd); model.eval().cpu()
        torch.onnx.export(model, torch.rand(2, 1, H, 256), str(out.with_suffix(".onnx")), dynamo=False, opset_version=17,
                          input_names=["lines"], output_names=["logits"],
                          dynamic_axes={"lines": {0: "batch", 3: "w"}, "logits": {0: "batch", 1: "t"}})
        print("saved", out.with_suffix(".onnx"))


if __name__ == "__main__":
    main()
