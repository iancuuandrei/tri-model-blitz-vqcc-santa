"""Diagnose exact D_new - D_old for early FOLD_K at j=5, j=6, j=7, ..., j=17 in DIV1!"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main
from norm_root import SMALL_N
from folded import correction
from router import observable
from screen import Chart

F1 = 5
x255 = np.arange(1, 256, dtype=np.int64)
k_orig, _, q, dr = M.norm_root(x255)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q_in = q.copy(); dr_in = dr.copy(); k_route = k_orig.copy()
for j in range(1, 4):
    m = x255 == j
    k_route[m] = 8; q_in[m] = q3[j-1]; dr_in[m] = dr3[j-1]

s_base, _ = M.div1(q_in, dr_in)
D_base = M.div2_dividend(s_base, np.zeros_like(k_route))

def div1_inject(Q, delta, fold_j, mask_bits):
    """XOR mask_bits (array of shape len(Q), in raw U units) right BEFORE step(fold_j)."""
    U = M._wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j: return 1
        i = pos - 6 + j
        if 0 <= i <= 6: return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return 0
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = digit(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= 16: cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else: cin = digit(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext
        if j == fold_j:
            w = 15 - j + 1 + F1
            U = M._wrap((U & ((1 << w) - 1)) ^ mask_bits, w)
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = M._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U

for fold_j, bit_name, bit_pos in [
    (5, "r[-2]", 3),
    (5, "r[-1]", 4),
    (6, "r[-3]", 2),
    (7, "r[-5]", 0),
    (7, "r[-4]", 1),
    (7, "r[-3]", 2),
    (10, "r[-5]", 0),
    (12, "r[-5]", 0),
    (14, "r[-5]", 0),
    (15, "r[-5]", 0),
    (16, "r[-5]", 0),
    (17, "r[-5]", 0),
    (17, "r[-4]", 1),
    (17, "r[-3]", 2),
]:
    inj = np.where(k_route >= 8, 1 << bit_pos, 0)
    s, _ = div1_inject(q_in, dr_in, fold_j, inj)
    D_new = M.div2_dividend(s, np.zeros_like(k_route))
    diff = np.abs(D_new - D_base)[k_route >= 8]
    n_chg = int(np.sum(diff > 0))
    print(f"  j={fold_j:2d} flip {bit_name} (bit {bit_pos}): |dD| min={diff.min():4d} med={int(np.median(diff)):4d} max={diff.max():5d} changed={n_chg}/63", flush=True)
