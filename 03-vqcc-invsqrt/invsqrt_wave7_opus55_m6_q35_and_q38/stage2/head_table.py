# SPDX-License-Identifier: Apache-2.0
"""m=6, W=24: structure of the implicit control sign(R_16) as a function of (v, top b bits of R_16 mod 2^24)."""
import numpy as np, m6
C = m6.chain(); n, d, v = C['n'], C['d'], C['v']
N = np.minimum(m6.ideal_N(n, d), (1 << 27) + (1 << 20) - 1)
W = 24
for t, b in ((16, 5), (16, 4), (17, 1), (18, 1)):
    R = (N % (d << (t + 1))) - (d << t); s = (R < 0).astype(np.int64)
    top = (R & ((1 << W) - 1)) >> (W - b)
    tab = {}
    for vv in range(64):
        m = v == vv
        if not m.any(): continue
        pats = {}
        for tt in np.unique(top[m]):
            sel = m & (top == tt); vals = np.unique(s[sel])
            pats[int(tt)] = int(vals[0]) if len(vals) == 1 else -1
        tab[vv] = pats
    amb = sum(1 for vv in tab for tt in tab[vv] if tab[vv][tt] < 0)
    # threshold structure: for each v, is sign monotone in top (as a two's-complement-ish wrap)?
    nseg = []
    for vv, pats in tab.items():
        ks = sorted(pats); seq = [pats[k] for k in ks]
        nseg.append(sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1]))
    print(f't={t} b={b}: ambiguous cells {amb}; occupied cells {sum(len(p) for p in tab.values())}; '
          f'sign changes per v along top: max {max(nseg)}, histogram {np.bincount(nseg).tolist()}')
