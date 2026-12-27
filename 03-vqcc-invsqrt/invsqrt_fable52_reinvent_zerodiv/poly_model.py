"""Exact integer model of zero-division piecewise-polynomial evaluation (Paradigm 1).

x = 2^L (1+f/2^21);  s = L&1, e = L>>1;  1/sqrt(x) = 2^-e * g,  g = (2^s (1+f'))^(-1/2).
Segment index j = (s, top p-1 bits of f) [p address bits], delta = low D = 22-p bits of f.
tau = delta/2^D in [0,1).  g ~ b0 + b1*tau + b2*(tauc)^2 + b3*(tauc)^3, tauc = tau-1/2.
Every quantity below is the integer the circuit would hold, so the all-x check is exact.
"""
import numpy as np
import common


def fit_segments(p, deg):
    """Near-minimax coefficients (b0, b1, b2, b3) per segment in the basis
    {1, tau, (tau-1/2)^2, (tau-1/2)^3}, via Chebyshev-node interpolation (float64)."""
    nseg = 1 << p
    j = np.arange(nseg)
    s = j >> (p - 1)
    jf = j & ((1 << (p - 1)) - 1)
    k = np.arange(deg + 1)
    nodes = 0.5 + 0.5 * np.cos((2 * k + 1) * np.pi / (2 * deg + 2))      # in (0,1)
    fp = (jf[:, None] + nodes[None, :]) / (1 << (p - 1))
    g = (np.exp2(s)[:, None] * (1.0 + fp)) ** -0.5
    V = np.stack([np.ones_like(nodes), nodes, (nodes - .5) ** 2, (nodes - .5) ** 3], 1)[:, :deg + 1]
    b = np.linalg.solve(V, g.T).T                                         # (nseg, deg+1)
    out = np.zeros((nseg, 4))
    out[:, :deg + 1] = b
    return out


class PolyConfig:
    def __init__(self, p, deg, W1, W2=0, h2=0, W3=0, h3=0, G=2, Br=25, B=27):
        self.p, self.deg, self.W1, self.W2, self.h2, self.W3, self.h3 = p, deg, W1, W2, h2, W3, h3
        self.G, self.Br, self.B = G, Br, B
        self.D = 22 - p


def evaluate(cfg, ctx=None, return_word=False):
    """Exact all-x evaluation.  Returns dict(margin, worst_x, ratio, n_rot, c_rot, tables)."""
    if ctx is None:
        xs = common.all_x()
        L, f = common.normalise(xs)
        tgt, tol = common.reference()
        ctx = dict(L=L, f=f, tgt=tgt, tol=tol)
    L, f, tgt, tol = ctx["L"], ctx["f"], ctx["tgt"], ctx["tol"]
    p, D, U = cfg.p, cfg.D, cfg.B + cfg.G
    b = fit_segments(p, cfg.deg)
    n = len(f)
    # ---- integer tables ---------------------------------------------------
    q1 = int(np.floor(np.log2(((1 << cfg.W1) - 1) / np.abs(b[:, 1]).max())))
    A1 = np.rint(-b[:, 1] * 2.0 ** q1).astype(np.int64)            # magnitudes (b1 < 0)
    sh1 = q1 + D - U
    assert sh1 >= 0
    tabs = dict(A1=A1, q1=q1, sh1=sh1)
    if cfg.deg >= 2:
        q2 = int(np.floor(np.log2(((1 << cfg.W2) - 1) / np.abs(b[:, 2]).max())))
        A2 = np.rint(b[:, 2] * 2.0 ** q2).astype(np.int64)
        sh2 = q2 + 2 * cfg.h2 + 2 - U
        assert sh2 >= 0
        tabs.update(A2=A2, q2=q2, sh2=sh2)
    if cfg.deg >= 3:
        q3 = int(np.floor(np.log2(((1 << cfg.W3) - 1) / np.abs(b[:, 3]).max())))
        A3 = np.rint(b[:, 3] * 2.0 ** q3).astype(np.int64)
        sh3 = q3 + 3 * cfg.h3 + 3 - U
        assert sh3 >= 0
        tabs.update(A3=A3, q3=q3, sh3=sh3)
    A0r = np.rint(b[:, 0] * 2.0 ** U).astype(np.int64)
    Yall = np.empty(n, dtype=np.int64)
    resid = np.empty(n, dtype=np.float32)
    for a in range(0, n, common.CHUNK):
        Lc = L[a:a + common.CHUNK].astype(np.int64)
        fc = f[a:a + common.CHUNK].astype(np.int64)
        j = ((Lc & 1) << (p - 1)) | (fc >> D)
        delta = fc & ((1 << D) - 1)
        a1 = A1[j]
        Y = np.zeros(len(fc), dtype=np.int64)
        for bit in range(D):                                       # row-truncated product
            Y -= np.where((delta >> bit) & 1 == 1, (a1 << bit) >> sh1, 0)
        if cfg.deg >= 2:
            c = 2 * (delta >> (D - cfg.h2)) + 1 - (1 << cfg.h2)     # odd, centred
            Y += (A2[j] * (c * c)) >> sh2
        if cfg.deg >= 3:
            c = 2 * (delta >> (D - cfg.h3)) + 1 - (1 << cfg.h3)
            Y += (A3[j] * (c * c * c)) >> sh3
        Y += A0r[j]
        Yall[a:a + common.CHUNK] = Y
        resid[a:a + common.CHUNK] = common.mantissa(Lc, fc) * 2.0 ** U - Y
    # ---- c0 table bias centres the truncation errors -------------------------
    drop = U - cfg.Br
    beta = int(np.rint(np.median(resid))) + ((1 << (drop - 1)) if drop > 0 else 0)
    del resid
    Yall += beta
    if drop > 0:
        Yall >>= drop
    e = L >> 1
    margin, wx, ratio = common.word_margin(Yall, e, cfg.Br, tgt, tol)
    n_rot = 10 + cfg.Br - 3
    A0 = A0r + beta
    tabs.update(A0=A0, beta=beta)
    res = dict(margin=margin, worst_x=wx, ratio=ratio, n_rot=n_rot,
               c_rot=common.rot_toffoli_eq(n_rot, margin, 1), tabs=tabs,
               A0_bits=int(A0.max()).bit_length())
    if return_word:
        res["R"] = Yall
    return res
