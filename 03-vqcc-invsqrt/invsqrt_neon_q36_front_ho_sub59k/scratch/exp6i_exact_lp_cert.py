"""5-second script: Check C_w9id_cap & W9H_f5_s12_13_14_15_z6 under fold=U vs fold=P,
and find the EXACT single x (probably in x=4..63!) that made fold=P infeasible!"""
import sys
from pathlib import Path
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

def make_w9_half(tail_real, kbits=(1,2,3,4,5)):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C - 6*w11 - 2*tail_real)[idx == k])) for k in range(1 << len(kbits))])
    f_int_C = np.rint(lut[idx]).astype(np.int64)
    V = 3*w11 + (f_int_C >> 1) + np.rint(tail_real + 0.5*(f_int_C & 1) - 0.5*t0).astype(np.int64)
    return 2 * V + t0

C_w9id = 2 * np.rint((ideal_C - t0) / 2.0).astype(np.int64) + t0
C_w9h5 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge), (1,2,3,4,5))
C_w9h6 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6))
C_w9h5_no15 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge), (1,2,3,4,5))
C_w9h5_15b1 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*(s15 >= 3) + 0.5*z6_edge), (1,2,3,4,5))

N = 3133452; BS = 65536
CODE_0123 = np.array([0, 1, 2, 3], np.int64)
CODE_0132 = np.array([0, 1, 3, 2], np.int64)

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0)
    p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_all[sl] = p
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

# Check BOTH fold=U (0132) and fold=P (0123) and ALSO check `x=1..63` zeroed out!
for nm, CC in [("C_w9id", C_w9id), ("W9H_f5_15_z6", C_w9h5), ("W9H_f6_15", C_w9h6),
               ("W9H_f5_no15_z6", C_w9h5_no15), ("W9H_f5_15b1_z6", C_w9h5_15b1)]:
    for fw, cd in [("U", CODE_0132), ("P", CODE_0123)]:
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64); p = p_all[sl].astype(np.int64)
            c = cd[np.maximum(0, k - 7)]
            if fw == "P":
                p = p ^ c; u = 2 * p + CC[(p >> 7) + 2048]
            else:
                u = (2 * p + CC[(p >> 7) + 2048]) ^ c
            ov += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        print(f"{nm:16s} fold={fw} | ov={ov} bad={fitres['fit']['bad']:7d} margin={int(fitres['fit']['margin']):13d} worst_x={fitres['fit']['worst_x']}", flush=True)
        # If fold=P failed while fold=U passed, check which x in 4..63 failed under fold=U's adjust!!
        if fw == "U" and fitres['fit']['margin'] > 0:
            adj_u = np.array(fitres['adjust'], dtype=np.int64)
        if fw == "P" and fitres['fit']['margin'] <= 0:
            from fit import scatter
            ee = err + scatter(mask, adj_u)
            bad_ix = np.flatnonzero(np.abs(ee) >= tr_tol)
            print(f"    -> Under fold=U's angles, fold=P fails on {len(bad_ix)} inputs: x={[int(i+1) for i in bad_ix[:15]]} (k={[int(k_all[i]) for i in bad_ix[:15]]})")
