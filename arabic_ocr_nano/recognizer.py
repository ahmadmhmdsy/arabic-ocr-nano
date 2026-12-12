"""Line recogniser: CRNN-CTC (LineNet), about 0.92M parameters."""
import numpy as np
from PIL import Image
from . import charset as C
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


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class LineNet(nn.Module):
    # trunk indices match GlyphNet.f so its state dict loads directly
    def __init__(self, vocab=len(C.VOCAB)):
        super().__init__()
        self.f = nn.Sequential(block(1, 32), block(32, 32), nn.MaxPool2d((2, 2)),
                               block(32, 64), block(64, 64), nn.MaxPool2d((2, 1)),
                               block(64, 128), block(128, 128), nn.MaxPool2d((2, 1), ceil_mode=True),
                               block(128, 160))
        self.rnn = nn.LSTM(160, 128, batch_first=True, bidirectional=True)
        self.out = nn.Linear(256, vocab)

    def forward(self, x):                      # x (B,1,H,W) ink=1
        h = self.f(x).mean(2).transpose(1, 2)  # (B, W/2, 160)
        h, _ = self.rnn(h)
        return self.out(h)                     # (B, T, V)


def _resize_h(im, H):
    w = max(8, int(round(im.shape[1] * H / im.shape[0])))
    return np.asarray(Image.fromarray(im).resize((w, H), Image.LANCZOS))


def _stretch(im):
    """Contrast stretch: 2nd percentile -> ink 0, 90th (paper) -> 255."""
    lo, hi = np.percentile(im, (2, 90))
    if hi - lo < 10:
        return im
    return np.clip((im.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


class Ours:
    def __init__(self, ckpt, H=32, dev="cuda", stretch=False):
        from . import charset as C
        self.torch, self.C, self.H, self.dev, self.stretch = torch, C, H, dev, stretch
        self.sess = _ort_session(ckpt, dev) if str(ckpt).endswith(".onnx") else None   # ONNX backend
        if self.sess is None:
            sd = _load(ckpt, dev)
            self.m = LineNet(vocab=sd["out.weight"].shape[0]).to(dev)
            self.m.load_state_dict(sd)
            self.m.eval()

    def __call__(self, ims, bs=64, with_conf=False):
        """Texts of line images; with_conf=True gives (text, confidence) pairs. The confidence is
        the lowest model probability among the line's characters (0 for an empty line): a low value
        marks a line worth checking. It ranks errors well but is not a calibrated probability."""
        torch, C = self.torch, self.C
        out = []
        for s in range(0, len(ims), bs):
            rs = [_resize_h(_stretch(im) if self.stretch else im, self.H) for im in ims[s:s + bs]]
            ws = [r.shape[1] for r in rs]
            W = max(ws) + (-max(ws)) % 4
            x = np.zeros((len(rs), 1, self.H, W), np.uint8)
            for k, r in enumerate(rs):
                x[k, 0, :, :ws[k]] = 255 - r
            if self.sess is not None:
                lg = self.sess.run(None, {"lines": x.astype(np.float32) / 255})[0]
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=str(self.dev).startswith("cuda")):
                    lg = self.m(torch.from_numpy(x).to(self.dev).float().div_(255)).float().cpu().numpy()
            p = lg.argmax(-1)
            pm = 1.0 / np.exp(lg - lg.max(-1, keepdims=True)).sum(-1) if with_conf else None   # top softmax prob per frame
            for k, (row, w) in enumerate(zip(p, ws)):
                seq, cp, last = [], [], 0
                for f, t in enumerate(row[:w // 2]):
                    if t != 0 and t != last:
                        seq.append(int(t))
                        if with_conf:
                            cp.append(pm[k, f])
                    elif t != 0 and with_conf:
                        cp[-1] = max(cp[-1], pm[k, f])
                    last = t
                units = C.from_scan_order([C.VOCAB[t] for t in reversed(seq)])
                text = C.units_to_text(units)
                out.append((text, round(float(min(cp)), 4) if cp else 0.0) if with_conf else text)
        return out


