"""Scan-like augmentation used to train the recogniser (copied from training)."""
import math
import torch
import torch.nn.functional as Fn


def degrade(x, g, y=None):
    """Scan-like degradation on GPU, x (B,1,H,W) ink=1 in [0,1]. 20% stay clean.
    Stroke width (min/max pool), resolution loss, blur, ink fading and paper
    tone, low-frequency background, gaussian + salt-pepper noise, small
    rotation, occasional binarisation.
    y (B,C,h,w) label mask, optional: rotated with the image (nearest) and returned as (x, y).
    Before 2026-12-13 the mask was NOT rotated: ~24% of samples had labels up to ~7 px
    (input frame) off at crop edges (v1 detector and all v2 arms were trained that way)."""
    B, _, H, W = x.shape
    dev = x.device
    def p(q): return (torch.rand(B, 1, 1, 1, device=dev, generator=g) < q).float()
    def u(a, b): return torch.empty(B, 1, 1, 1, device=dev).uniform_(a, b)
    clean = p(0.2); x0 = x; y0 = y
    thick = Fn.max_pool2d(x, 3, 1, 1); thin = -Fn.max_pool2d(-x, 3, 1, 1)
    r = torch.rand(B, 1, 1, 1, device=dev)
    x = torch.where(r < 0.15, thick, torch.where(r < 0.30, thin, x))
    if True:   # resolution loss: down by 1.3-2.2x and back up (per batch factor)
        f = float(torch.empty(1).uniform_(1.3, 2.2))
        lo = Fn.interpolate(x, scale_factor=1 / f, mode="bilinear", align_corners=False, antialias=True)
        xr = Fn.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
        m = p(0.5); x = m * xr + (1 - m) * x
    k = torch.tensor([1., 4., 6., 4., 1.], device=dev); k = (k[:, None] * k[None]) / 256
    xb = Fn.conv2d(Fn.pad(x, (2, 2, 2, 2), mode="replicate"), k[None, None])
    m = p(0.4); x = m * xb + (1 - m) * x
    th = torch.empty(B, device=dev).uniform_(-1.5, 1.5) * math.pi / 180
    A = torch.zeros(B, 2, 3, device=dev); A[:, 0, 0] = th.cos(); A[:, 0, 1] = -th.sin() * H / W
    A[:, 1, 0] = th.sin() * W / H; A[:, 1, 1] = th.cos()
    xrot = Fn.grid_sample(x, Fn.affine_grid(A, x.shape, align_corners=False), align_corners=False)
    m = p(0.3); x = m * xrot + (1 - m) * x
    if y is not None:
        yrot = Fn.grid_sample(y, Fn.affine_grid(A, y.shape, align_corners=False), mode="nearest", align_corners=False)
        y = m * yrot + (1 - m) * y
    x = x * u(0.55, 1.0)                                         # ink fading
    bg = Fn.interpolate(torch.rand(B, 1, max(1, H // 8), max(1, W // 16), device=dev), size=(H, W), mode="bilinear", align_corners=False)
    x = x + p(0.5) * bg * u(0.0, 0.25) + u(0.0, 0.12)             # paper tone / texture
    x = x + torch.randn_like(x) * u(0.0, 0.08)
    sp = torch.rand_like(x); x = torch.where(sp < 0.002, torch.ones_like(x), torch.where(sp > 0.998, torch.zeros_like(x), x))
    xbin = (x > u(0.35, 0.6)).float(); m = p(0.1); x = m * xbin + (1 - m) * x
    x = x.clamp(0, 1)
    x = clean * x0 + (1 - clean) * x
    if y is None:
        return x
    return x, clean * y0 + (1 - clean) * y


