"""CTC prefix beam search fused with a small character GRU language model (R-028 v0.3).

Ported from experiments/v4_gpu_beam.py (the path the v0.3 numbers were scored with). All lines of a batch and
their beams step through the frames together; equal prefixes are merged by a 64-bit hash; the LM adds
alpha * log p(base letter) when a character is appended, plus beta per character, and an end-of-line term.
Works on CPU or CUDA torch. Input per line: top-k (ids, log-probs) of the CTC frames, in model time order.
"""
import numpy as np
import torch

from . import charset as C

BASES = sorted({u[0] for u in C.VOCAB[1:]})
B = len(BASES) + 1                       # 0 = line boundary
BID = {b: i + 1 for i, b in enumerate(BASES)}
TOKB = np.array([0] + [BID[u[0]] for u in C.VOCAB[1:]], np.int64)   # token -> base id (blank -> 0, unused)


def text(tokens):
    return C.units_to_text(C.from_scan_order([C.VOCAB[t] for t in tokens]))


NEG = -1e30
MUL = 1000003


class TorchGru:
    def __init__(self, pt, dev, meta):
        sd = pt if isinstance(pt, dict) else torch.load(pt, map_location=dev, weights_only=True)
        sd = {k: v.to(dev).float() for k, v in sd.items()}
        self.L = meta["layers"]; self.H = meta["H"]
        self.W = [(sd[f"rnn.weight_ih_l{k}"], sd[f"rnn.weight_hh_l{k}"], sd[f"rnn.bias_ih_l{k}"], sd[f"rnn.bias_hh_l{k}"]) for k in range(self.L)]
        self.X0 = sd["emb.weight"] @ self.W[0][0].T + self.W[0][2]
        self.Wo, self.bo = sd["out.weight"], sd["out.bias"]

    def step(self, h, c):
        """h [M, L, H], c [M] -> new h, logp [M, B]"""
        H, new = self.H, []
        for k in range(self.L):
            Wih, Whh, bih, bhh = self.W[k]
            gi = self.X0[c] if k == 0 else new[-1] @ Wih.T + bih
            gh = h[:, k] @ Whh.T + bhh
            r = torch.sigmoid(gi[:, :H] + gh[:, :H]); z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            new.append((1 - z) * n + z * h[:, k])
        hn = torch.stack(new, 1)
        return hn, torch.log_softmax(new[-1] @ self.Wo.T + self.bo, -1)


def squeeze(i, v, thr):
    """Drop frames that cannot change the beam (R-028 v0.3 cheaper LM step): a confident blank right after a confident
    blank, or a confident repeat of the previous confident token. Runs of these collapse to their first frame, which
    keeps CTC's blank-separates-repeats meaning. thr: log-prob of the top-1 to count as confident (e.g. log 0.99)."""
    t1, conf = i[:, 0], v[:, 0] >= thr
    drop = np.zeros(len(t1), bool)
    drop[1:] = conf[1:] & conf[:-1] & (t1[1:] == t1[:-1])
    return i[~drop], v[~drop]


def decode_batch(lines, K, lm, alpha, beta, dev, prune=-10.0, neutral=None):
    """lines: list of (ids [T,k] int16, lp [T,k] fp16). Returns best token lists (scan order)."""
    N = len(lines); kk = lines[0][0].shape[1]
    T = max(len(i) for i, _ in lines)
    if T == 0:
        return [[] for _ in lines]
    ids = np.zeros((T, N, kk), np.int64); lps = np.full((T, N, kk), NEG, np.float32); lps[:, :, 0] = 0.0   # pad = certain blank
    for n, (i, l) in enumerate(lines):
        t = len(i)
        ids[:t, n] = i[::-1]; lps[:t, n] = l[::-1].astype(np.float32)      # reverse time -> scan order
    ids = torch.from_numpy(ids).to(dev); lps = torch.from_numpy(lps).to(dev)
    tokb = torch.from_numpy(TOKB).to(dev)
    pb = torch.full((N, K), NEG, device=dev); pb[:, 0] = 0.0
    pnb = torch.full((N, K), NEG, device=dev)
    ls = torch.zeros((N, K), device=dev)
    last = torch.zeros((N, K), dtype=torch.long, device=dev)
    hsh = torch.arange(K, device=dev).repeat(N, 1) * 0
    hsh[:, 1:] = -torch.arange(1, K, device=dev)          # distinct dummies for the empty (invalid) beams
    if lm is not None:
        h0, d0 = lm.step(torch.zeros(1, lm.L, lm.H, device=dev), torch.zeros(1, dtype=torch.long, device=dev))
        hid = h0.expand(N * K, -1, -1).clone().view(N, K, lm.L, lm.H); dist = d0.expand(N * K, -1).clone().view(N, K, B)
    bp_par, bp_tok = [], []
    ar = torch.arange(N, device=dev)[:, None]
    for t in range(T):
        ti, tl = ids[t], lps[t]                                  # [N, kk]
        blank_lp = torch.where(ti == 0, tl, torch.full_like(tl, NEG)).max(1).values      # [N]
        tot = torch.logaddexp(pb, pnb)
        # stay candidates (same prefix): blank, or repeat of last token
        rep_lp = torch.where((ti[:, None, :] == last[:, :, None]) & (last[:, :, None] != 0), tl[:, None, :], torch.full((N, K, kk), NEG, device=dev)).max(2).values
        s_pb = tot + blank_lp[:, None]
        s_pnb = pnb + rep_lp
        # extension candidates: beam j + token c (c != blank)
        c = ti[:, None, :].expand(N, K, kk)
        l = tl[:, None, :].expand(N, K, kk)
        valid = (c != 0) & (l >= prune)
        src = torch.where(c == last[:, :, None], pb[:, :, None], tot[:, :, None])
        e_pnb = torch.where(valid, src + l, torch.full_like(l, NEG))
        add = torch.full_like(l, beta)
        if lm is not None:
            lmt = torch.gather(dist, 2, tokb[c])
            if neutral is not None:              # non-Arabic-letter chars: the LM's expected log-prob (-entropy), so it
                ent = (dist.exp() * dist).sum(2, keepdim=True)          # neither rewards nor penalises them
                lmt = torch.where(neutral[c], ent.expand_as(lmt), lmt)
            add = add + alpha * lmt
        e_ls = ls[:, :, None] + add
        e_h = hsh[:, :, None] * MUL + c + 1
        # all candidates: [N, K + K*kk]
        C_pb = torch.cat([s_pb, torch.full((N, K * kk), NEG, device=dev)], 1)
        C_pnb = torch.cat([s_pnb, e_pnb.reshape(N, -1)], 1)
        C_ls = torch.cat([ls, e_ls.reshape(N, -1)], 1)
        C_h = torch.cat([hsh, e_h.reshape(N, -1)], 1)
        C_par = torch.cat([torch.arange(K, device=dev).repeat(N, 1), torch.arange(K, device=dev).repeat_interleave(kk).repeat(N, 1)], 1)
        C_tok = torch.cat([torch.zeros((N, K), dtype=torch.long, device=dev), c.reshape(N, -1)], 1)
        # merge equal prefixes per line: sort by hash, logsumexp pb/pnb within a group, keep the first member
        C_h, o = torch.sort(C_h, 1)
        C_pb, C_pnb, C_ls, C_par, C_tok = (torch.gather(x, 1, o) for x in (C_pb, C_pnb, C_ls, C_par, C_tok))
        first = torch.ones_like(C_h, dtype=torch.bool); first[:, 1:] = C_h[:, 1:] != C_h[:, :-1]
        gid = torch.cumsum(first.long(), 1) - 1 + ar * C_h.shape[1]
        def seg_lse(x):
            m = torch.full((N * C_h.shape[1],), NEG, device=dev).scatter_reduce(0, gid.reshape(-1), x.reshape(-1), "amax")
            s = torch.zeros_like(m).scatter_add(0, gid.reshape(-1), torch.exp(x.reshape(-1) - m[gid.reshape(-1)]))
            return (m + torch.log(s.clamp_min(1e-38))).masked_fill(m <= NEG / 2, NEG)
        g_pb, g_pnb = seg_lse(C_pb), seg_lse(C_pnb)
        M_pb = g_pb[gid]; M_pnb = g_pnb[gid]
        score = torch.logaddexp(M_pb, M_pnb) + C_ls
        score = torch.where(first, score, torch.full_like(score, NEG))
        sel = score.topk(K, 1).indices                                     # [N, K]
        pb, pnb, ls = torch.gather(M_pb, 1, sel), torch.gather(M_pnb, 1, sel), torch.gather(C_ls, 1, sel)
        hsh = torch.gather(C_h, 1, sel)
        par, tok = torch.gather(C_par, 1, sel), torch.gather(C_tok, 1, sel)
        last = torch.where(tok != 0, tok, torch.gather(last, 1, par))
        if lm is not None:
            hid = hid[ar, par]; dist = dist[ar, par]
            ext = tok != 0
            if ext.any():
                hn, dn = lm.step(hid[ext], tokb[tok[ext]])
                hid[ext] = hn; dist[ext] = dn
        bp_par.append(par); bp_tok.append(tok)
    fin = torch.logaddexp(pb, pnb) + ls
    if lm is not None:
        fin = fin + alpha * torch.where(hsh != 0, dist[:, :, 0], torch.zeros_like(fin))
    best = fin.argmax(1)
    par_all = torch.stack(bp_par).cpu().numpy(); tok_all = torch.stack(bp_tok).cpu().numpy()
    out = []
    for n in range(N):
        j, seq = int(best[n]), []
        for t in range(T - 1, -1, -1):
            if tok_all[t, n, j]: seq.append(int(tok_all[t, n, j]))
            j = int(par_all[t, n, j])
        out.append(seq[::-1])
    return out
