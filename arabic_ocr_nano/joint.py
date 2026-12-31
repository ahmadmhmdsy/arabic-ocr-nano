"""Two or more readers on every line (R-035 two-readers plan). Each reader answers alone; their answers and the word- and
letter-level mixes of them are scored by the mean of all readers' whole-line CTC score plus the language model, and the best
one is the text. Readers may use different line heights. Averaging letters frame by frame does not work: every reader marks
a letter at its own position.

  j = Joint([ours_a, ours_b]);  j(line_images, with_conf=True)      # Ours objects with a language model, each with its own .H"""
import copy
import difflib
import itertools

import numpy as np
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from . import lmbeam as LB, lmbeam_np as LN

SURE = float(np.log(0.99))                   # runs of frames a reader is this sure of count once in the search and in fix; the scoring uses every frame
SPOTS = 5                                    # at most this many places of difference are mixed (2^5 texts)


def mixes(a, b):
    ops = difflib.SequenceMatcher(None, a, b, False).get_opcodes(); d = [k for k, o in enumerate(ops) if o[0] != "equal"][:SPOTS]
    if not d: return [a]
    out = [sum(([*b[o[3]:o[4]]] if dict(zip(d, pick)).get(k) else [*a[o[1]:o[2]]] for k, o in enumerate(ops)), []) for pick in itertools.product((0, 1), repeat=len(d))]
    return out + [b]


def quick(m):
    """the same net for the processor, about a third faster: each normalisation merged into its convolution, channels last"""
    m = copy.deepcopy(m).eval()
    for b in m.f:
        if isinstance(b, torch.nn.Sequential): b[0] = fuse_conv_bn_eval(b[0], b[1]); b[1] = torch.nn.Identity()
    return m.to(memory_format=torch.channels_last)


class Joint:
    def __init__(s, recs, resize, fix=None):
        """recs: readers (.m .H .lm .alpha .beta .beam .topk .dev); resize(im, H); fix: (tokens, [log-probs per reader, in scan order]) -> tokens, a last step on the chosen text"""
        s.recs, s.resize, s.fix = list(recs), resize, fix; s.lm = recs[0].lm; s.nets = [r.m if str(r.dev).startswith("cuda") else quick(r.m) for r in s.recs]; s.np = LN.NpGru(s.lm); s.sure = SURE; s.beam = 8                      # per reader; the working base alone uses 16

    def __getattr__(s, k): return getattr(s.recs[0], k)

    def logp(s, r, net, ims):
        """[line, frame, letter] log-probs and frames per line. Do not regroup the lines by width to save padding: the blank paper beside a line changes what is read"""
        rs = [s.resize(im, r.H) for im in ims]; ws = [x.shape[1] for x in rs]; W = max(ws) + (-max(ws)) % 4
        x = np.zeros((len(rs), 1, r.H, W), np.uint8)
        for k, q in enumerate(rs): x[k, 0, :, :ws[k]] = 255 - q
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=str(r.dev).startswith("cuda")):
            x = torch.from_numpy(x).to(r.dev).float().div_(255); lg = net(x if net is r.m else x.to(memory_format=torch.channels_last))
        return torch.log_softmax(lg.float(), -1), [w // 2 for w in ws]

    def alone(s, L):
        """every reader's own answers, searched in one go: [reader][line] -> tokens"""
        r = s.recs[0]; x = []
        for lp, n in L: v, i = lp.topk(r.topk, -1); v, i = v.cpu().numpy(), i.cpu().numpy(); x += [(i[k, :t], v[k, :t]) for k, t in enumerate(n)]
        x = [LB.squeeze(a, b, s.sure) for a, b in x] if s.sure else x
        o = sorted(range(len(x)), key=lambda k: len(x[k][0])); q = [None] * len(x)          # lines of like length together
        for a in range(0, len(o), 32):
            for k, y in zip(o[a:a + 32], LN.decode_batch([x[k] for k in o[a:a + 32]], s.beam, s.np, r.alpha, r.beta)): q[k] = y
        return [q[a:a + len(L[0][1])] for a in range(0, len(q), len(L[0][1]))]

    def few(s, lp):
        t = lp.argmax(-1); on = lp.max(-1) >= (s.sure or 1); keep = np.ones(len(t), bool); keep[1:] = ~(on[1:] & on[:-1] & (t[1:] == t[:-1])); return keep

    def lmscore(s, C, dev):
        n = torch.tensor([len(c) for c in C], device=dev); T = int(n.max()) + 1; tok = np.zeros((len(C), T), np.int64)
        for k, c in enumerate(C): tok[k, :len(c)] = LB.TOKB[c] if c else 0
        tok = torch.from_numpy(tok).to(dev); h = torch.zeros(len(C), s.lm.L, s.lm.H, device=dev); prev = tok[:, 0] * 0; out = torch.zeros(len(C), device=dev)
        for t in range(T):
            h, d = s.lm.step(h, prev); out += d.gather(1, tok[:, t:t + 1])[:, 0] * (t <= n); prev = tok[:, t]
        return out

    @torch.no_grad()
    def tokens(s, ims):
        """-> best token list and confidence per line"""
        dev = s.recs[0].dev; L = [s.logp(r, m, ims) for r, m in zip(s.recs, s.nets)]; Q = s.alone(L); C, I = [], []
        for k in range(len(ims)):
            u = dict.fromkeys(tuple(x) for a, b in itertools.combinations(Q, 2) for x in mixes(a[k], b[k])); C += [list(x) for x in u]; I += [k] * len(u)
        many = torch.bincount(torch.tensor(I)).tolist(); best = [None] * len(ims); ask = [j for j, k in enumerate(I) if many[k] > 1]       # lines where all agree need no scoring
        for j, k in enumerate(I):
            if many[k] == 1: best[k] = C[j]
        if ask:
            c = [C[j] for j in ask]; i = torch.tensor([I[j] for j in ask]); n = torch.tensor([len(x) for x in c]); tg = torch.zeros(len(c), max(1, int(n.max())), dtype=torch.long)
            for k, x in enumerate(c): tg[k, :len(x)] = torch.tensor(x[::-1])
            tot = s.recs[0].alpha * s.lmscore(c, dev) + s.recs[0].beta * n.to(dev)
            for lp, w in L:
                w = torch.tensor(w)[i]
                for a in range(0, len(c), 256):
                    z = slice(a, a + 256); tot[z] -= torch.nn.functional.ctc_loss(lp[i[z].to(dev)].transpose(0, 1), tg[z].to(dev), w[z].to(dev), n[z].to(dev), reduction="none") / len(L)
            tot = tot.cpu().numpy(); i = i.numpy()
            for k in np.unique(i): j = np.flatnonzero(i == k); best[k] = c[j[tot[j].argmax()]]
        conf = []
        for k in range(len(ims)):            # the lowest certainty of any reader on any of its letters
            m = 1.0
            for lp, w in L:
                p, t = lp[k, :w[k]].max(-1); p, t = p.exp().cpu().numpy(), t.cpu().numpy(); on = 0.0
                for f in range(len(t)):
                    if t[f]: on = max(on, p[f]) if f and t[f] == t[f - 1] else p[f]
                    if t[f] and (f + 1 == len(t) or t[f + 1] != t[f]): m = min(m, on)
            conf.append(round(float(m), 4))
            if s.fix: best[k] = s.fix(list(best[k]), [q[s.few(q)] for lp, w in L for q in [lp[k, :w[k]].cpu().numpy()[::-1]]])
        return best, conf

    def __call__(s, ims, bs=64, with_conf=False):
        out = []
        for a in range(0, len(ims), bs):
            b, c = s.tokens(ims[a:a + bs]); t = [LB.text(q) for q in b]; out += list(zip(t, c)) if with_conf else t
        return out
