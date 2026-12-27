"""15-second check: Does `r1=0, f2=1, r2=3, o2=1` (POST_Front = 673.75 T, -95.00 T vs #44!!)
PASS the 3.13M LP at optimal `sh` (testing sh in +1.5..+5.0 and -3.0..0.0)?
Also check `r1=7, f2=2, r2=9` and `r1=0, f2=2, r2=9` and `r1=0, f2=1, r2=3, o2=1` with `fold=U` vs `fold=P`!
"""
import sys, math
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

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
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
t0 = T & 1
treal = -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15)

def make_c(sh):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in (1,2,3,4,5,6): idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*treal)[idx == k])) for k in range(64)])
    fc = np.rint(lut).astype(np.int64)
    def build(fc_):
        v = 3*w11 + (fc_[idx] >> 1) + np.rint(treal + 0.5*(fc_[idx] & 1) - 0.5*t0).astype(np.int64)
        return 2 * v + t0
    C = build(fc)
    while C[2036 + 2048] >= 3058:
        fc[0] -= 2
        C = build(fc)
    return C

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); dr_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    k_all[sl] = k; q_all[sl] = q; dr_all[sl] = dr
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

def test(label, r1, f2, r2, o2, sh_list):
    p_all = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, r1)
        p, _ = a38.div(d, 7, ~a, 8, 18, f2, o2, r2)
        p_all[sl] = p
    for sh in sh_list:
        C_tab = make_c(sh)
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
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
        print(f"{label:24s} sh={sh:+4.1f} | ov={ov:2d} bad={fitres['fit']['bad']:6d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)

test("r1=0 f2=1 r2=3 o2=1", 0, 1, 3, 1, [2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
test("r1=0 f2=1 r2=7 o2=0", 0, 1, 7, 0, [1.2, 1.6, 2.0, 2.4])
test("r1=0 f2=1 r2=6 o2=0", 0, 1, 6, 0, [1.8, 2.2, 2.6, 3.0])
test("r1=0 f2=2 r2=9 o2=0", 0, 2, 9, 0, [0.6, 1.2])
test("r1=7 f2=2 r2=9 o2=0", 7, 2, 9, 0, [0.6, 1.2])
