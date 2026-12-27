# Size DIV1/DIV2: truncated non-restoring divisions, exact HO (rounded C), exact MAIN floor; LP margin.
import math, time, sys
import numpy as np
from ref import reference, word_lp, charge
from chain import norm, root, word_bits, MAX_X
from divmodel import nr_rows, signs_to_value

target, tol = reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x)
q, d, delta = root(n)
print('delta range', delta.min(), delta.max())

def isqrt_arr(v):  # exact floor sqrt for int64 v < 2^62
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > v, r - 1, r); r = np.where((r + 1) * (r + 1) <= v, r + 1, r)
    return r

def run(p1, lo1, p2, lo2, ho='round', main='exact', lp=True, verbose=False):
    # DIV1: delta / d, rows 7..lo1, register bottom p1
    S1 = nr_rows(delta << (-p1), d, 7, lo1, p1)
    _, q1f = signs_to_value(S1)          # units 2^(lo1-1)
    # DIV2: q1 / d, rows -1..lo2, register bottom p2 ; dividend units 2^(lo1-1) -> 2^p2
    sh = (lo1 - 1) - p2
    assert sh >= 0, (lo1, p2)
    S2 = nr_rows(q1f << sh, d, -1, lo2, p2)
    _, q2f = signs_to_value(S2)          # units 2^(lo2-1) ; q2 ~ delta/d^2
    # P = -2^20 delta/d^2 ; in units 2^(lo2-1): P_u = -q2f * 2^(20)  -> P = -q2f * 2^(20+lo2-1)
    Pexp = 20 + lo2 - 1
    Pf = -q2f.astype(np.float64) * 2.0 ** Pexp
    eps_ex = delta / (64.0 * d * d)
    P_ex = -(2.0 ** 26) * eps_ex
    eP = Pf - P_ex
    C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
    Nreg = Pf + C
    Nreg_ex = (2.0**27) * (8.0 * d / np.sqrt(n.astype(np.float64)) - 1)
    if ho == 'round':
        Nr = np.round(Nreg).astype(np.int64)      # integer N_reg
    elif ho == 'exactP':
        Nr = np.round(Nreg_ex).astype(np.int64)
    N = (1 << 27) + Nr
    # MAIN exact floor: Y = floor(N * 2^6 / d)
    Y = (N << 6) // d
    W = (Y << k) & ((1 << 36) - 1)
    out = dict(eP_max=float(np.abs(eP).max()), eN=float(np.abs(Nr - Nreg_ex).max()))
    if lp:
        B = word_bits(W)
        const = np.zeros(MAX_X, np.uint64)
        for j in (33, 34, 35):
            const[B[j]] += np.uint64(1 << (64 - 36 + j))
        ang0 = [1 << (28 + j) for j in range(33)]
        ang, marg, wr, wx = word_lp(B[:33], const, target, tol, ang0)
        c, eps = charge(33, marg)
        out.update(margin=marg, charge=c, worst=wr, wx=wx)
    return out

t0 = time.time()
print('exactP:', run(-4, -12, -14, -20, ho='exactP'), time.time() - t0)
for (p1, lo1, p2, lo2) in [(-4, -12, -14, -20), (-5, -12, -14, -20), (-6, -12, -14, -20), (-7, -12, -14, -20),
                           (-7, -13, -15, -21), (-12, -12, -20, -20), (-13, -13, -21, -21), (-6, -12, -16, -20), (-6, -12, -18, -20)]:
    t1 = time.time()
    r = run(p1, lo1, p2, lo2)
    print((p1, lo1, p2, lo2), {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in r.items()}, f'{time.time()-t1:.0f}s', flush=True)
