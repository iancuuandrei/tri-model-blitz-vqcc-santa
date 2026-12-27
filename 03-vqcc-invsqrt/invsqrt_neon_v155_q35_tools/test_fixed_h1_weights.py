#!/usr/bin/env python3
"""30-second test of the 1-line weight fix (i+j == sh_hu-1 -> w=2, i+j == sh_hu-2 -> w=1) on:
  (1) m=7 F1=4 r56 K=8 (L=9, nb=10) -> ZERO u(T), ZERO c0, 8-input chi (cb=0!)
  (2) m=6 F1=4 ex  K=7 (L=8, nb=12) -> ZERO u(T), ZERO c0, C=[0,48] (5 bits!)
  (3) m=6 F1=4 ex  K=6 (L=7, nb=13) -> ZERO u(T), ZERO c0, C=[0,95] (6 bits!)
  (4) m=6 F1=4 std K=6 (L=7, nb=13) -> ZERO u(T), ZERO c0, C=[0,95] (6 bits!)
Also checks exact 33r and 32r LP margins (WITH free global offset c0 via complementary-angle theorem!).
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
    # Include free global offset column (realized at 0 Tof via ANGLE_PROOF.md complementary X;Z_POW;X!)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

def conf_count(keys, vals):
    u, inv = np.unique(keys, return_inverse=True)
    mx = np.full(len(u), -1, dtype=np.int64)
    mn = np.full(len(u), 999, dtype=np.int64)
    np.maximum.at(mx, inv, vals)
    np.minimum.at(mn, inv, vals)
    return int((mx != mn).sum())

def test_fixed_weights(name, m, y, d, k_arr, K_bits, nb, cbits, par=1, bt=5, keep_m2=True):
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

    # Exact A_hu in HALF-units of U (= QUARTER-units of y) with PROPERLY ROUNDED sub-integer weights!
    # True weight of pair (i,j) in half-units of U is 3 * 2^{i+j - sh_hu}:
    #   i+j >= sh_hu   : 3 << (i+j - sh_hu)  (exact!)
    #   i+j == sh_hu-1 : 1.5 -> round to 2 (or alternate 1,2 -> exact mean!)
    #   i+j == sh_hu-2 : 0.75 -> round to 1!
    sh_hu = 27 - 2 * Lbits
    lin_hu_sh = nb - sh_hu
    A_hu = (3 << lin_hu_sh) * Tf_t
    # Also note: exact quadratic has constant + 3 * Tf * 2^{2*Lbits - 27} from (Tf + 0.5)^2 = Tf^2 + Tf + 0.25!
    # WAIT A SECOND!! CHECK THAT LINEAR TERM!
    # (Tf + 0.5)^2 = sum 2^{2i} Tf_i + 2 sum_{i<j} 2^{i+j} Tf_i Tf_j + Tf + 0.25
    # Using 2 Tf_i Tf_j = Tf_i + Tf_j - (Tf_i ^ Tf_j):
    #   sum 2^{2i} Tf_i + sum_{i<j} 2^{i+j} (Tf_i + Tf_j) = sum_i (2^{nb} - 1) * 2^i Tf_i = (2^{nb} - 1) * Tf!
    #   PLUS the "+ Tf" from +0.5^2 cross-term: (2^{nb} - 1) * Tf + Tf = 2^{nb} * Tf EXACTLY!!
    # So A_hu = 3 * 2^{nb - sh_hu} * Tf - sum_{i<j} (3 * 2^{i+j - sh_hu}) * (Tf_i ^ Tf_j) IS EXACT!
    npairs = 0
    alt = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_hu:
                w = 3 << (i + j - sh_hu)
                A_hu = A_hu - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif i + j == sh_hu - 1:
                w = 2 if (alt % 2 == 0) else 1  # alternates 2,1 -> average 1.5!
                alt += 1
                A_hu = A_hu - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif keep_m2 and i + j == sh_hu - 2:
                A_hu = A_hu - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
    # Check pure quadratic residual BEFORE cubic!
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
    err_u = (2 * h_half_tab + t_t - h_id)[seen]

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

    Y = DC.main_trace(U, d)[0] if m == 7 else RM.main_rows(U, d, 6, bt, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k_arr, 26, False)
    mg32, _, r32 = lp_eval(Y, k_arr, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"

    # Also check chi determinism
    s_in = (T < 0).astype(np.int64)
    Tf_in = np.where(s_in == 1, ~T, T) & ((1 << nb) - 1)
    s_out = (Tp < 0).astype(np.int64)
    Tf_out = np.where(s_out == 1, ~Tp, Tp) & ((1 << nb) - 1)
    ch_tgt = C >> 1
    lt = Lpp >> (K_bits - 2)
    chi_s = "none"
    for ktop in range(4, min(nb, 10) + 1):
        kin = ((Tf_in >> (nb - ktop)) << 4) | (s_in << 3) | (lt << 1) | c0
        kout = ((Tf_out >> (nb - ktop)) << 4) | (s_out << 3) | (lt << 1) | c0
        if conf_count(kin, ch_tgt) == 0 and conf_count(kout, ch_tgt) == 0:
            cb = conf_count(np.concatenate([kin, kout]), np.concatenate([ch_tgt, ch_tgt]))
            chi_s = f"ktop={ktop}(in={ktop+4}b, cb={cb})"
            break
    print(f"{name:18s} (np={npairs:2d}, m2={int(keep_m2)}): err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] c0b={c0_bad} inj={inj} chi={chi_s}", flush=True)
    print(f"    -> 33r mg={mg33:11.0f} ({s33}) | 32r mg={mg32:11.0f} ({s32})", flush=True)

# (1) m=7 F1=4 r56
n7, k7, Q7, d7, delta7 = F8.ref_chain(x, 7)
_, q1_7, _ = DC.div_trace(delta7 << 4, d7, 9, [0, 0, 0, 0, 1, 2, 4, 5])
_, P7, _ = DC.div_trace(q1_7, d7, 9, [0, 0, 0, 0, 1, 3, 4, 5])
y7 = -((P7 + 1) >> 1)
test_fixed_weights("m7_r56_K8_m2", 7, y7, d7, k7, K_bits=8, nb=10, cbits=5, par=1, keep_m2=True)
test_fixed_weights("m7_r56_K8_m1", 7, y7, d7, k7, K_bits=8, nb=10, cbits=5, par=1, keep_m2=False)

# (2) m=6 F1=4 ex & std
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
_, q1_6, _ = DC.div_trace(delta6 << 4, d6, 11, [0, 0, 0, 0, 1, 2, 3])
_, P6, _ = DC.div_trace(q1_6, d6, 11, [0, 0, 0, 0, 1, 2, 3])
y6 = -((P6 + 1) >> 1)
test_fixed_weights("m6_ex_K7_c7_m2", 6, y6, d6, k6, K_bits=7, nb=12, cbits=7, par=1, keep_m2=True)
test_fixed_weights("m6_ex_K7_c6_m2", 6, y6, d6, k6, K_bits=7, nb=12, cbits=6, par=1, keep_m2=True)
test_fixed_weights("m6_ex_K6_c7_m2", 6, y6, d6, k6, K_bits=6, nb=13, cbits=7, par=1, keep_m2=True)

_, q1_6s, _ = DC.div_trace(delta6 << 4, d6, 11, [0, 0, 0, 1, 2, 3, 4])
_, P6s, _ = DC.div_trace(q1_6s, d6, 11, [0, 0, 0, 1, 2, 3, 4])
y6s = -((P6s + 1) >> 1)
test_fixed_weights("m6_std_K6_c7_m2", 6, y6s, d6, k6, K_bits=6, nb=13, cbits=7, par=1, keep_m2=True)

print(f"\nDone in {time.time()-t0:.1f}s", flush=True)
