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
    def __init__(self, vocab=len(C.VOCAB), w=1.0, head="mean"):
        # w: width factor (R-028 v3 Step Zero); w=1 is the original 0.92M net, state dicts unchanged
        # head (v0.3 study P5): "mean" = average the 4 feature rows (original); "vflat" = learned collapse of the
        # 4 rows (keeps marks above/below apart), initialised to the mean; "attn" = one pre-norm self-attention layer
        # after the LSTM with zero-initialised residual branches. Both new heads start equal to the mean model.
        super().__init__()
        self.head = head
        c = [int(round(k * w)) for k in (32, 64, 128, 160)]; hdim = int(round(128 * w))
        self.f = nn.Sequential(block(1, c[0]), block(c[0], c[0]), nn.MaxPool2d((2, 2)),
                               block(c[0], c[1]), block(c[1], c[1]), nn.MaxPool2d((2, 1)),
                               block(c[1], c[2]), block(c[2], c[2]), nn.MaxPool2d((2, 1), ceil_mode=True),
                               block(c[2], c[3]))
        self.rnn = nn.LSTM(c[3], hdim, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hdim, vocab)
        if head == "vflat":
            self.vproj = nn.Linear(4 * c[3], c[3])
            with torch.no_grad():
                self.vproj.weight.copy_(torch.cat([torch.eye(c[3]) / 4] * 4, 1)); self.vproj.bias.zero_()
        if head == "attn":
            self.attn = nn.TransformerEncoderLayer(2 * hdim, 4, 4 * hdim, dropout=0.1, batch_first=True, norm_first=True)
            with torch.no_grad():
                for t in (self.attn.self_attn.out_proj.weight, self.attn.self_attn.out_proj.bias,
                          self.attn.linear2.weight, self.attn.linear2.bias):
                    t.zero_()

    @staticmethod
    def width_of(sd):
        return sd["f.0.0.weight"].shape[0] / 32

    @staticmethod
    def head_of(sd):
        return "vflat" if "vproj.weight" in sd else "attn" if any(k.startswith("attn.") for k in sd) else "mean"

    def forward(self, x):                      # x (B,1,H,W) ink=1
        f = self.f(x)
        if self.head == "vflat":
            B, Ch, R, T = f.shape                  # R = 4 rows at H 32
            h = self.vproj(f.permute(0, 3, 2, 1).reshape(B, T, R * Ch))
        else:
            h = f.mean(2).transpose(1, 2)      # (B, W/2, 160)
        h, _ = self.rnn(h)
        if self.head == "attn":
            h = self.attn(h)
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
    def __init__(self, ckpt, H=32, dev="cuda", stretch=False, lm=None, lm_meta=None, alpha=0.7, beta=0.5, beam=16, topk=8, squeeze=0.0, impl="torch"):
        from . import charset as C
        self.torch, self.C, self.H, self.dev, self.stretch = torch, C, H, dev, stretch
        self.sess = _ort_session(ckpt, dev) if str(ckpt).endswith(".onnx") else None   # ONNX backend
        if self.sess is None:
            sd = _load(ckpt, dev)
            self.m = LineNet(vocab=sd["out.weight"].shape[0], w=LineNet.width_of(sd), head=LineNet.head_of(sd)).to(dev)
            self.m.load_state_dict(sd)
            self.m.eval()
        self.lm = None                    # v0.3: CTC beam fused with a char GRU LM (lmbeam.py); None = greedy
        if lm:
            from . import lmbeam
            self.lmbeam, self.alpha, self.beta, self.beam, self.topk, self.squeeze = lmbeam, alpha, beta, beam, topk, squeeze
            self.lm = lmbeam.TorchGru(_load(lm, dev), dev, lm_meta)
            self.np_lm = None
            if impl == "numpy" or (impl == "auto" and str(dev) == "cpu"):   # same search in NumPy: far less per-op overhead on CPU
                from . import lmbeam_np
                self.lmbeam_np, self.np_lm = lmbeam_np, lmbeam_np.NpGru(self.lm)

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
            if self.lm is not None:               # v0.3: replace the greedy texts with the LM-fused beam
                bt = self._beam(lg, ws)   # confidence stays the recogniser's own (greedy path)
                out[-len(ws):] = [(t, o[1]) for t, o in zip(bt, out[-len(ws):])] if with_conf else bt
        return out

    def _beam(self, lg, ws):
        """Texts of one batch by CTC prefix beam search fused with the char LM (lg: [N, T, V] logits)."""
        torch = self.torch
        v, i = torch.log_softmax(torch.as_tensor(lg).float(), -1).topk(self.topk, -1)
        lines = [(i[n, :w // 2].cpu().numpy(), v[n, :w // 2].cpu().numpy()) for n, w in enumerate(ws)]
        if self.squeeze < 0:                      # drop frames that cannot change the beam (fewer LM steps)
            lines = [self.lmbeam.squeeze(a, b, self.squeeze) for a, b in lines]
        if self.np_lm is not None:
            seqs = self.lmbeam_np.decode_batch(lines, self.beam, self.np_lm, self.alpha, self.beta)
        else:
            with torch.no_grad():
                seqs = self.lmbeam.decode_batch(lines, self.beam, self.lm, self.alpha, self.beta, self.dev)
        return [self.lmbeam.text(q) for q in seqs]


