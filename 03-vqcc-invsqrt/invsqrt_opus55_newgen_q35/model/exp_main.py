# MAIN with tail truncation (rows t=-1..-6 truncated at position 0), exact rounded HO; LP margin.
import time, numpy as np
from ref import reference, word_lp, charge
from chain import norm, root, word_bits, MAX_X
from divmodel import nr_rows, signs_to_value
target, tol = reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2 = nr_rows(q1f, d, -1, -20, -13); _, q2f = signs_to_value(S2)
Pf = -q2f.astype(np.float64) / 2.0
C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
Nr = np.round(Pf + C).astype(np.int64)
N = (1 << 27) + Nr

def word_from_signs(S, k):
    # S = [s19..s_-6, s_f]; Y_w = floor-convention: Yodd*2 + (1-2sf) -> in units 2^-7 ... use bits
    q_, qf = signs_to_value(S)            # qf: units 2^(t_lo-1) = 2^-7, odd
    Yw = (qf - 1) >> 1                      # floor(qf/2): units 2^-6  -> integer Y_w scale (Y = N 2^6 / d)
    return Yw

def lp(Yw, label):
    W = (Yw << k) & ((1 << 36) - 1)
    B = word_bits(W)
    const = np.zeros(MAX_X, np.uint64)
    for j in (33, 34, 35):
        const[B[j]] += np.uint64(1 << (64 - 36 + j))
    ang, marg, wr, wx = word_lp(B[:33], const, target, tol, [1 << (28 + j) for j in range(33)])
    c, eps = charge(33, marg)
    print(f'{label}: margin {marg:,} charge {c:.3f} worst {wr:.4f} x={wx}', flush=True)
    return marg

Yex = (N << 6) // d
lp(Yex, 'exact floor')
# exact rows t=19..0 in units 2^0 (p_min=0), tail rows -1..-6
for tail in range(4, 8):
    S = nr_rows(N, d, 19, -tail, 0)
    q_, qf = signs_to_value(S)   # units 2^(-tail-1)
    Yw = qf >> (tail - 6 + 1) if tail >= 6 else qf << (6 - tail - 1)
    # compare with floor
    print('tail', tail, 'Yw - Yexact range', (Yw - Yex).min(), (Yw - Yex).max())
    lp(Yw, f'tail rows {tail} (round carries)')
