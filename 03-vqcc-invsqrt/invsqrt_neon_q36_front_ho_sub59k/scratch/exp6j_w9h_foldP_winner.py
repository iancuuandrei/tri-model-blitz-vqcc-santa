"""Scratch Exp 6j: Test ALL 6 CODE permutations + small constant shift on W9H (NO-SLOT W9!)
with `fold = P` (k_live=3, C=5 in HO!!) on ALL 3,133,452 inputs!
Also test `r1 = 7, r2 = 3` and `r1 = 6, r2 = 3`!
"""
import sys, time, math
from pathlib import Path
from itertools import permutations
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452; BS = 65536
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s12, s13, s14, s15 = sum(p_l), sum(q_l), sum(r_l), sum(t15)
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))
t0 = T & 1

def make_w9_half(tail_real, kbits=(1,2,3,4,5), shift=0.0):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + shift - 6*w11 - 2*tail_real)[idx == k])) for k in range(1 << len(kbits))])
    f_int_C = np.rint(lut[idx]).astype(np.int64)
    V = 3*w11 + (f_int_C >> 1) + np.rint(tail_real + 0.5*(f_int_C & 1) - 0.5*t0).astype(np.int64)
    return 2 * V + t0

# Precompute DD7 P for r1=0 and r1=7 (r2=3)!
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16)
p_r0 = np.empty(N, np.int32); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a0, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0); p0, _ = a38.div(d, 7, ~a0, 8, 18, 2, 0, 3)
    a7, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7); p7, _ = a38.div(d, 7, ~a7, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r0[sl] = p0; p_r7[sl] = p7
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

def eval_cfg(nm, CC, r1, p_all, perm, sh):
    cd = np.array([0, perm[0], perm[1], perm[2]], np.int64)
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
        p = p_all[sl].astype(np.int64) ^ cd[np.maximum(0, k - 7)]
        u = 2 * p + CC[(p >> 7) + 2048]
        ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
        u = np.clip(u, -524288, 524287)
        y, _ = num44.main(q, u)
        w = observable(y, np.where(x <= 3, 8, k))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    err[:3] = 0
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    cname = f"0{perm[0]}{perm[1]}{perm[2]}"
    if m > 0 or perm in ((1,2,3),(2,1,3),(2,3,1)):
        print(f"{nm:20s} r1={r1} c={cname} sh={sh:+.1f} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
    return m, ov

# Test W9H_f5_15b1_z6, W9H_f5_15_z6, W9H_f6_15 across perms & shifts!
specs = [
    ("W9H_f5_15b1_z6", -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*(s15 >= 3) + 0.5*z6_edge), (1,2,3,4,5)),
    ("W9H_f5_15_z6",   -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge),     (1,2,3,4,5)),
    ("W9H_f6_15",      -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15),                   (1,2,3,4,5,6)),
    ("W9H_f5_no15_z6", -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge),                  (1,2,3,4,5)),
]
for nm, treal, kb in specs:
    for sh in (0.0, +0.6, -0.5):
        CC = make_w9_half(treal, kb, sh)
        for perm in [(2,1,3), (1,2,3), (2,3,1), (3,1,2)]:
            m, ov = eval_cfg(nm, CC, 0, p_r0, perm, sh)
            if m > 0 and ov == 0:
                eval_cfg(nm, CC, 7, p_r7, perm, sh)
