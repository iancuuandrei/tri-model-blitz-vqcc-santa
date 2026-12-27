# SPDX-License-Identifier: Apache-2.0
"""Analyze exact Boolean complexity of exact floor carries c_1..c_7 in BM_TAIL!"""
import numpy as np
from prefix import anf

# For j = 1..7, r_j depends ONLY on d mod 2^j (i.e. v[0..j-2]) and signs s_2..s_j (wait: s_1 doesn't affect r_1 = 1!)
# Let's verify exact dependence of c_j on (v[0..j-2], s_2..s_j)!
for j in range(1, 8):
    # Variables: v[0..j-2] (max(0, j-1) bits), s_2..s_j (max(0, j-1) bits), plus s_1 for j=1
    if j == 1:
        print('j=1: c_1 = 1 ^ s_1  (0 T, 0 vars of v!)')
        continue
    nv = j - 1 # v_0 .. v_{j-2}
    ns = j - 1 # s_2 .. s_j
    N = 1 << (nv + ns)
    idx = np.arange(N, dtype=np.int64)
    # v bits in low nv bits, s_2..s_j in high ns bits
    v_val = idx & ((1 << nv) - 1)
    d_mod = 2 * v_val + 1
    r = np.ones(N, dtype=np.int64) # r_1 = 1 always!
    for step in range(2, j + 1):
        s_step = (idx >> (nv + step - 2)) & 1
        mask = (1 << step) - 1
        dm = d_mod & mask
        r2 = 2 * r
        if step == j:
            c_plus = (r2 + dm) >> step
            c_minus = (r2 < dm).astype(np.int64)
            c_j = np.where(s_step == 1, c_plus, c_minus)
        r = (r2 + (2 * s_step - 1) * d_mod) & mask
    # Compute exact ANF of c_j in terms of [v_0..v_{j-2}, s_2..s_j]:
    cols = [(idx >> b) & 1 for b in range(nv + ns)]
    names = [f'v{b}' for b in range(nv)] + [f's{b+2}' for b in range(ns)]
    # Check ANF degree!
    if nv + ns <= 12:
        # fast Mobius transform over GF(2)^(nv+ns)
        a = c_j.copy().astype(np.uint8)
        for b in range(nv + ns):
            step = 1 << b
            a_view = a.reshape(-1, 2, step)
            a_view[:, 1, :] ^= a_view[:, 0, :]
        terms = [i for i in range(N) if a[i]]
        max_deg = max((i.bit_count() for i in terms), default=0)
        # Check which variables actually appear:
        used_mask = 0
        for t in terms: used_mask |= t
        used_names = [names[b] for b in range(nv + ns) if used_mask >> b & 1]
        print(f'j={j}: n_vars={nv+ns:2d} (used={len(used_names):2d}), ANF terms={len(terms):4d}, max_deg={max_deg}, used={used_names}')
        if j <= 4:
            # Print exact ANF for j=2, 3, 4!
            poly = []
            for t in terms:
                if t == 0: poly.append('1')
                else: poly.append('*'.join(names[b] for b in range(nv + ns) if t >> b & 1))
            print(f'   c_{j} = ' + ' ^ '.join(poly[:24]) + (' ...' if len(poly) > 24 else ''))
    else:
        print(f'j={j}: n_vars={nv+ns}')
