import time, numpy as np
from ref import reference, word_lp, charge
from chain import norm, root, word_bits, MAX_X
from divmodel import nr_rows, signs_to_value
target, tol = reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
for lo2, p2 in ((-20, -13), (-19, -13)):
    S2 = nr_rows(q1f, d, -1, lo2, p2); _, q2f = signs_to_value(S2)
    Pf = -q2f.astype(np.float64) * 2.0 ** (20 + lo2 - 1)
    C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
    Nr = np.round(Pf + C).astype(np.int64)
    N = (1 << 27) + Nr
    for tail in (5, 6):
        S = nr_rows(N, d, 19, -tail, 0)
        q_, qf = signs_to_value(S)                  # odd, units 2^(-tail-1)
        Y2 = qf << (7 - tail - 1) if tail < 7 else qf   # units 2^-7 (half word LSB)
        W2 = (Y2 << k) & ((1 << 37) - 1)            # 37-bit word incl. half-LSB
        B = word_bits(W2, 37)                       # B[0] = half bit
        const = np.zeros(MAX_X, np.uint64)
        for j in (34, 35, 36):
            const[B[j]] += np.uint64(1 << (64 - 37 + j))
        nvar = 33 if tail == 6 else 32
        lo = 37 - 3 - nvar
        sel = list(range(lo, 34))
        # bits below lo are dropped (no rotation)
        ang, marg, wr, wx = word_lp(B[sel], const, target, tol, [1 << (27 + j) for j in sel])
        c, eps = charge(nvar, marg)
        print(f'DIV2 lo={lo2} MAIN tail {tail}: {nvar} rotations, margin {marg:,} charge {c:.3f} worst {wr:.4f}', flush=True)
