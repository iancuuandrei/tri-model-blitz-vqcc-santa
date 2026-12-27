#!/usr/bin/env python3
"""10-second test:
1. Check exact chi(Tf_top, s, L_top, c0) conflicts (in, out, both) for m=6 F1=4 ex (K=7 and K=6) and m=7 F1=4 r56 (K=8)!
2. Fix the 1-line pcut typo in m6_ex_K7_alg and verify exact 3.13M LP margin (> +100M!) with algebraic h_half(T)!
"""
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
if len(sys.argv) < 2:
    sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC

t0 = time.time()
x = np.arange(1, 3133452 + 1, dtype=np.int64)
tgt, tol = G.target_tol(x)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0:
        return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire = fire[1:]
        ang = ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 999, dtype=np.int64)
    np.maximum.at(mx, inv, vals)
    np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def eval_h1_algebraic(m, y, d, k_arr, K_bits, nb, pcut_u, cbits, par=1, bt=5, run_lp=True):
    """Exact algebraic h_half(T) computed in HALF-UNITS of U (matching invsqrt_fc2_patch_h1c!)
    then shifted >> 2 (or computed in units of U = half-units of y, keeping pair weights >= 1/2 unit of U!)."""
    Lbits = K_bits + 1
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True
    t_t = (Tt & 1) ^ par

    # Compute A in UNITS of U (= half-units of y):
    # Exact quadratic in units of U = 3 * 2^{2*Lbits - 28} * (Tf + 0.5)^2
    # Wait: in HALF-units of U (2x finer, then >> 2 to get units of y!):
    #   lin_hu = 3 * 2^{nb + 2*Lbits - 27} * Tf
    #   w_ij_hu = 3 * 2^{i + j + 2*Lbits - 27}
    # Let sh_hu = 27 - 2*Lbits (L=9->9, L=8->11, L=7->13)
    # Using units of U (1 bit coarser = half-units of y, then >> 1 to get units of y!):
    #   sh_u = 28 - 2*Lbits (L=9->10, L=8->12, L=7->14)
    #   For i+j >= sh_u: w_u = 3 << (i+j - sh_u) (exact!)
    #   For i+j == sh_u - 1: w_u = 1.5 -> approximate by 2 if i+j == sh_u-1 and odd/even, OR keep 1.5 in half-units!
    # Let's compute in HALF-units of U (exact same as invsqrt_fc2_patch_h1c!), then h_half = (A_hu - 2*t_t + 2) >> 2!
    sh_hu = 27 - 2 * Lbits
    lin_hu_sh = nb - sh_hu  # L=9 m=7: 10-9=1 (6*Tf); L=8 m=6: 12-11=1 (6*Tf); L=7 m=6: 13-13=0 (3*Tf)
    A_hu = (3 << lin_hu_sh) * Tf_t
    npairs = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_hu:
                w = 3 << (i + j - sh_hu)
                A_hu = A_hu - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif i + j >= pcut_u:
                A_hu = A_hu - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
    # Note: A_hu is in half-units of U = QUARTER-units of y!
    # Wait: if we instead do R in half-units of y (= units of U), we ONLY need 1 guard bit Gd (NOT 2!),
    # because A_u = A_hu >> 1 is exact for all i+j >= sh_hu + 1 and only has 0.5 at i+j == sh_hu!
    # Test BOTH: A_hu >> 2 (2 guard bits) AND A_u >> 1 (1 guard bit, rounding 1.5 -> 2 on top half / 1 on bottom)!
    h_q = (A_hu - 2 * t_t + 2) >> 2
    res = (h_id - t_t) / 2.0 - h_q
    idx_p = (1 << nb) + Tf_t
    idx_n = (1 << nb) - 1 - Tf_t
    odd_f = 0.5 * (res[idx_p] - res[idx_n])
    even_f = 0.5 * (res[idx_p] + res[idx_n])
    nc = 1 << cbits
    tc = Tf_t >> (nb - cbits)
    tq = Tf_t >> (nb - 5)
    cub_tab = np.zeros(nc, dtype=np.int64)
    for ci in range(nc):
        mk = seen & (tc == ci)
        if mk.any():
            cub_tab[ci] = int(round(odd_f[mk].mean()))
    q_tab = np.zeros(32, dtype=np.int64)
    for qi in range(32):
        mk = seen & (tq == qi)
        if mk.any():
            q_tab[qi] = int(round(even_f[mk].mean()))
    h_half_tab = np.maximum(h_q + np.where(s_t == 1, -1, 1) * cub_tab[tc] + q_tab[tq], 0)
    maxe = float(np.abs((2 * h_half_tab + t_t - h_id)[seen]).max())

    hh = h_half_tab[T + (1 << nb)]
    slot = (T & 1) ^ par
    Ls = L_K + hh
    C = Ls >> K_bits
    Lpp = Ls & ((1 << K_bits) - 1)
    c0 = C & 1
    Tp = T + C
    U = 2 * (y + hh) + slot
    c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
    inj = len(np.unique(U)) == len(np.unique(y))

    # Check chi(Tf_top, s, Lpp_top, c0) conflicts!
    s_in = (T < 0).astype(np.int64)
    Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
    s_out = (Tp < 0).astype(np.int64)
    Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
    ch_tgt = C >> 1

    print(f"m={m} K={K_bits} (L={Lbits}, nb={nb}) pcut={pcut_u} cb={cbits} np={npairs} par={par}: maxe={maxe:.2f} C=[{C.min()},{C.max()}] c0_bad={c0_bad} inj={inj}", flush=True)
    for ltop_b in (2, 3):
        lt = Lpp >> (K_bits - ltop_b)
        found = None
        for ktop in range(4, min(nb, 10) + 1):
            kin = ((Tf_in >> (nb - ktop)) << (ltop_b + 2)) | (s_in << (ltop_b + 1)) | (lt << 1) | c0
            kout = ((Tf_out >> (nb - ktop)) << (ltop_b + 2)) | (s_out << (ltop_b + 1)) | (lt << 1) | c0
            ci = conf_count(kin, ch_tgt)
            co = conf_count(kout, ch_tgt)
            cb = conf_count(np.concatenate([kin, kout]), np.concatenate([ch_tgt, ch_tgt]))
            if ci == 0 and co == 0:
                found = f"ktop={ktop} (in={ktop+ltop_b+2}b): ci=0 co=0 cb={cb}"
                break
        print(f"  chi (Ltop={ltop_b}b + s + c0): {found or 'needs >10 top bits'}", flush=True)

    if run_lp:
        Y = DC.main_trace(U, d)[0] if m == 7 else RM.main_rows(U, d, 6, bt, 1, "zero")
        mg33, _, r33 = lp_eval(Y, k_arr, 26, False)
        mg32, _, r32 = lp_eval(Y, k_arr, 26, True)
        s33 = f"{r33:.2f}" if r33 else "FAIL"
        s32 = f"{r32:.2f}" if r32 else "FAIL"
        print(f"  LP: 33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32})", flush=True)

# 1. m=7 F1=4 r56 K=8 (L=9, nb=10)
n7, k7, Q7, d7, delta7 = F8.ref_chain(x, 7)
_, q1_7, _ = DC.div_trace(delta7 << 4, d7, 9, [0, 0, 0, 0, 1, 2, 4, 5])
_, P7, _ = DC.div_trace(q1_7, d7, 9, [0, 0, 0, 0, 1, 3, 4, 5])
y7 = -((P7 + 1) >> 1)
eval_h1_algebraic(7, y7, d7, k7, K_bits=8, nb=10, pcut_u=8, cbits=5, par=1)

# 2. m=6 F1=4 ex K=7 (L=8, nb=12) and K=6 (L=7, nb=13)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
_, q1_6, _ = DC.div_trace(delta6 << 4, d6, 11, [0, 0, 0, 0, 1, 2, 3])
_, P6, _ = DC.div_trace(q1_6, d6, 11, [0, 0, 0, 0, 1, 2, 3])
y6 = -((P6 + 1) >> 1)
eval_h1_algebraic(6, y6, d6, k6, K_bits=7, nb=12, pcut_u=10, cbits=7, par=1)
eval_h1_algebraic(6, y6, d6, k6, K_bits=6, nb=13, pcut_u=12, cbits=7, par=1)

# 3. Also test m=6 F1=4 std ([0,0,0,1,2,3,4]) K=6 (L=7, nb=13)!
_, q1_6s, _ = DC.div_trace(delta6 << 4, d6, 11, [0, 0, 0, 1, 2, 3, 4])
_, P6s, _ = DC.div_trace(q1_6s, d6, 11, [0, 0, 0, 1, 2, 3, 4])
y6s = -((P6s + 1) >> 1)
eval_h1_algebraic(6, y6s, d6, k6, K_bits=6, nb=13, pcut_u=12, cbits=7, par=1)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
