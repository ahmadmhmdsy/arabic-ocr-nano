"""NumPy port of lmbeam.decode_batch (R-028 v0.3 cheaper LM step, CPU).

Same search and the same scores as lmbeam.py; only the array library differs. On CPU the torch loop is bound by
per-op dispatch on tiny tensors ([lines, beam, top-k]), which NumPy does with far less overhead. Equal-prefix merging
uses reduceat on the hash-sorted rows instead of scatter.
"""
import numpy as np

from .lmbeam import TOKB, NEG, MUL, B


class NpGru:
    def __init__(self, torch_gru):
        g = torch_gru
        self.L, self.H = g.L, g.H
        self.W = [tuple(w.detach().cpu().numpy() for w in ws) for ws in g.W]
        self.WihT = [w[0].T.copy() for w in self.W]
        self.WhhT = [w[1].T.copy() for w in self.W]
        self.X0 = g.X0.detach().cpu().numpy()
        self.WoT, self.bo = g.Wo.detach().cpu().numpy().T.copy(), g.bo.detach().cpu().numpy()

    def step(self, h, c):
        """h [M, L, H], c [M] -> new h, logp [M, B]"""
        H, new = self.H, []
        for k in range(self.L):
            _, _, bih, bhh = self.W[k]
            gi = self.X0[c] if k == 0 else new[-1] @ self.WihT[k] + bih
            gh = h[:, k] @ self.WhhT[k] + bhh
            r = 1.0 / (1.0 + np.exp(-(gi[:, :H] + gh[:, :H])))
            z = 1.0 / (1.0 + np.exp(-(gi[:, H:2 * H] + gh[:, H:2 * H])))
            n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            new.append((1 - z) * n + z * h[:, k])
        o = new[-1] @ self.WoT + self.bo
        o = o - o.max(1, keepdims=True)
        return np.stack(new, 1), o - np.log(np.exp(o).sum(1, keepdims=True))


def _lae(a, b):
    m = np.maximum(a, b)
    out = m + np.log1p(np.exp(-np.abs(a - b)))
    return np.where(m <= NEG / 2, NEG, out)


def decode_batch(lines, K, lm, alpha, beta, prune=-10.0):
    """lines: list of (ids [T,k], lp [T,k]) in model time order; lm: NpGru or None. Returns best token lists."""
    N = len(lines); kk = lines[0][0].shape[1]
    T = max(len(i) for i, _ in lines)
    if T == 0:
        return [[] for _ in lines]
    f32 = np.float32
    ids = np.zeros((T, N, kk), np.int64); lps = np.full((T, N, kk), NEG, f32); lps[:, :, 0] = 0.0
    for n, (i, l) in enumerate(lines):
        t = len(i)
        ids[:t, n] = i[::-1]; lps[:t, n] = l[::-1].astype(f32)
    pb = np.full((N, K), NEG, f32); pb[:, 0] = 0.0
    pnb = np.full((N, K), NEG, f32)
    ls = np.zeros((N, K), f32)
    last = np.zeros((N, K), np.int64)
    hsh = np.zeros((N, K), np.int64); hsh[:, 1:] = -np.arange(1, K)
    bh = np.zeros((N, K), np.int64)                      # hash of the base-letter prefix: the LM state depends only on it
    if lm is not None:
        h0, d0 = lm.step(np.zeros((1, lm.L, lm.H), f32), np.zeros(1, np.int64))
        hid = np.broadcast_to(h0, (N, K, lm.L, lm.H)).astype(f32).copy()
        dist = np.broadcast_to(d0, (N, K, B)).astype(f32).copy()
    C = K + K * kk
    ar = np.arange(N)[:, None]
    stay_par = np.tile(np.arange(K), (N, 1)); ext_par = np.tile(np.repeat(np.arange(K), kk), (N, 1))
    C_par0 = np.concatenate([stay_par, ext_par], 1)
    negK = np.full((N, K * kk), NEG, f32); zK = np.zeros((N, K), np.int64)
    rowoff = (np.arange(N) * C)[:, None]
    bp_par, bp_tok = [], []
    for t in range(T):
        ti, tl = ids[t], lps[t]
        blank_lp = np.where(ti == 0, tl, NEG).max(1)
        tot = _lae(pb, pnb)
        rep_lp = np.where((ti[:, None, :] == last[:, :, None]) & (last[:, :, None] != 0), tl[:, None, :], NEG).max(2)
        s_pb = tot + blank_lp[:, None]
        s_pnb = pnb + rep_lp
        c = np.broadcast_to(ti[:, None, :], (N, K, kk))
        l = np.broadcast_to(tl[:, None, :], (N, K, kk))
        valid = (c != 0) & (l >= prune)
        src = np.where(c == last[:, :, None], pb[:, :, None], tot[:, :, None])
        e_pnb = np.where(valid, src + l, NEG).astype(f32)
        add = np.full((N, K, kk), beta, f32)
        if lm is not None:
            add = add + alpha * np.take_along_axis(dist, TOKB[c], 2)
        e_ls = ls[:, :, None] + add
        e_h = hsh[:, :, None] * MUL + c + 1
        C_pb = np.concatenate([s_pb, negK], 1)
        C_pnb = np.concatenate([s_pnb, e_pnb.reshape(N, -1)], 1)
        C_ls = np.concatenate([ls, e_ls.reshape(N, -1)], 1)
        C_h = np.concatenate([hsh, e_h.reshape(N, -1)], 1)
        C_tok = np.concatenate([zK, c.reshape(N, -1)], 1)
        o = np.argsort(C_h, 1, kind="stable")
        C_h = np.take_along_axis(C_h, o, 1)
        C_pb, C_pnb, C_ls, C_par, C_tok = (np.take_along_axis(x, o, 1) for x in (C_pb, C_pnb, C_ls, C_par0, C_tok))
        first = np.ones((N, C), bool); first[:, 1:] = C_h[:, 1:] != C_h[:, :-1]
        ff = first.reshape(-1); starts = np.flatnonzero(ff); gid = np.cumsum(ff) - 1

        def seg_lse(x):
            x = x.reshape(-1)
            m = np.maximum.reduceat(x, starts)
            s = np.add.reduceat(np.exp(x - m[gid]), starts)
            return np.where(m <= NEG / 2, NEG, m + np.log(np.maximum(s, 1e-38))).astype(f32)
        g_pb, g_pnb = seg_lse(C_pb), seg_lse(C_pnb)
        M_pb = g_pb[gid].reshape(N, C); M_pnb = g_pnb[gid].reshape(N, C)
        score = np.where(first, _lae(M_pb, M_pnb) + C_ls, NEG)
        sel = np.argsort(-score, 1, kind="stable")[:, :K]
        pb, pnb, ls = (np.take_along_axis(x, sel, 1) for x in (M_pb, M_pnb, C_ls))
        hsh = np.take_along_axis(C_h, sel, 1)
        par, tok = np.take_along_axis(C_par, sel, 1), np.take_along_axis(C_tok, sel, 1)
        last = np.where(tok != 0, tok, np.take_along_axis(last, par, 1))
        if lm is not None:
            hid = hid[ar, par]; dist = dist[ar, par]
            ext = tok != 0
            bh = np.take_along_axis(bh, par, 1)
            bh = np.where(ext, bh * MUL + TOKB[tok] + 1, bh)
            if ext.any():                                # one LM step per distinct new base prefix (beams that differ
                keys = bh[ext]                           # only in marks or letter forms share it)
                uk, first_i, inv = np.unique(keys, return_index=True, return_inverse=True)
                hn, dn = lm.step(hid[ext][first_i], TOKB[tok[ext]][first_i])
                hid[ext] = hn[inv]; dist[ext] = dn[inv]
        bp_par.append(par); bp_tok.append(tok)
    fin = _lae(pb, pnb) + ls
    if lm is not None:
        fin = fin + alpha * np.where(hsh != 0, dist[:, :, 0], 0.0)
    best = fin.argmax(1)
    par_all = np.stack(bp_par); tok_all = np.stack(bp_tok)
    out = []
    for n in range(N):
        j, seq = int(best[n]), []
        for t in range(T - 1, -1, -1):
            if tok_all[t, n, j]: seq.append(int(tok_all[t, n, j]))
            j = int(par_all[t, n, j])
        out.append(seq[::-1])
    return out
