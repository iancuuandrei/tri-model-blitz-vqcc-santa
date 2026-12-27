#!/usr/bin/env python3
"""Fast exact test of:
1) stage_peaks & U convention for m=6 DIV1+DIV2 (F1=4 nolev / std / ex, F1=5 std)
2) H1_m6 with fixed (- t_t) + slope bit / 8-bit cubic + exact chi analysis!
"""
import math, os, sys, time
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
sys.path.insert(0, str(SRC))
sys.path.append(str(TOOLS))

import invsqrt_fc_g8 as F8
import invsqrt_fc_gen as G
import invsqrt_fc_kit as K
import invsqrt_fc2_patch_norm as PN
import r37_inv_40_model as RM
import r54_inv_tail_dc as DC

# (skip slow F8.relations preamble — already checked!)

# Now test H1_m6 on all 3,133,452 inputs!
x = np.arange(1, 3133452 + 1, dtype=np.int64)
tgt, tol = G.target_tol(x)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)

def rot_eq(mg, nrot=33):
    if mg is None or mg <= 0: return None
    eps = math.pi * mg / 2.0 ** 64 / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def lp_eval(Y, k_arr, N=26, drop_lsb=False):
    if Y.min() < (1 << 26) or Y.max() >= (1 << 27):
        return -1e30, False, None
    fire, ang, fixed = DC.ring_fast(Y, k_arr, N)
    if drop_lsb:
        fire, ang = fire[1:], ang[1:]
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire):
        tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg, conv, bnd, _ = DC.lp_dv(err, tol, fire_c, rounds=80)
    return mg, conv, rot_eq(mg, fire.shape[0])

def test_h1(label, y, K_bits, nb, cbits, slope_bit=False, qbits=5, par=1, slot_mode=True, keep_m2=True):
    Lbits = K_bits + (1 if slot_mode else 0)
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt  # exact h in units of U!
    seen = np.zeros(len(Tt), dtype=bool)
    seen[T + (1 << nb)] = True
    t_t = ((Tt & 1) ^ par) if slot_mode else np.zeros_like(Tt)

    # Units of Gd: slot_mode -> 1 unit of U (= 1/2 h_half); non-slot -> 1/2 unit of U
    sh_g = (28 if slot_mode else 27) - 2 * Lbits
    lin_sh = nb - sh_g
    A_g = ((3 << lin_sh) * Tf_t) if lin_sh >= 0 else ((3 * Tf_t) >> (-lin_sh))
    npairs = 0; alt = 0
    for j in range(nb):
        for i in range(j):
            if i + j >= sh_g:
                A_g = A_g - (3 << (i + j - sh_g)) * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif i + j == sh_g - 1:
                w = 2 if (alt % 2 == 0) else 1
                alt += 1
                A_g = A_g - w * (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
            elif keep_m2 and i + j == sh_g - 2:
                A_g = A_g - (((Tf_t >> i) ^ (Tf_t >> j)) & 1)
                npairs += 1
    # Residual in units of Gd (NOTE: t_t is subtracted explicitly below!)
    target_g = h_id if slot_mode else (2.0 * h_id)
    res_g = target_g - A_g
    idx_p = (1 << nb) + Tf_t
    idx_n = (1 << nb) - 1 - Tf_t
    odd_g = 0.5 * (res_g[idx_p] - res_g[idx_n])
    even_g = 0.5 * (res_g[idx_p] + res_g[idx_n])

    tc = Tf_t >> (nb - cbits)
    tq = Tf_t >> (nb - qbits)
    cub_tab = np.zeros(1 << cbits, dtype=np.int64)
    for ci in range(1 << cbits):
        mk = seen & (tc == ci)
        if mk.any():
            cub_tab[ci] = int(round(odd_g[mk].mean()))
    q_tab = np.zeros(1 << qbits, dtype=np.int64)
    for qi in range(1 << qbits):
        mk = seen & (tq == qi)
        if mk.any():
            q_tab[qi] = int(round(even_g[mk].mean()))

    # Optional 1-bit linear slope correction on bit (nb - cbits - 1) using top 2 bits of Tf!
    slope = np.zeros_like(Tf_t)
    if slope_bit:
        b_next = (Tf_t >> (nb - cbits - 1)) & 1
        top2 = Tf_t >> (nb - 2)
        # In top quartile (top2==3), cubic slope is ~3.5 -> +2*(b_next - 0.5) = +2*b_next - 1; top2==2 -> +1*(b_next - 0.5)
        slope = np.where(top2 == 3, 2 * b_next - 1, np.where(top2 == 2, b_next, 0))
        # Re-center cub_tab with slope!
        res_odd2 = odd_g - slope
        for ci in range(1 << cbits):
            mk = seen & (tc == ci)
            if mk.any():
                cub_tab[ci] = int(round(res_odd2[mk].mean()))

    # CRITICAL FIX: subtract t_t inside tot_g BEFORE >> 1!
    tot_g = A_g + np.where(s_t == 1, -1, 1) * (cub_tab[tc] + slope) + q_tab[tq] - t_t + 1
    h_step = np.maximum(tot_g >> 1, 0)
    if slot_mode:
        err_u = (2 * h_step + t_t - h_id)[seen]
        hh = h_step[T + (1 << nb)]
        slot = (T & 1) ^ par
        Ls = L_K + hh
        C = Ls >> K_bits
        c0 = C & 1
        Tp = T + C
        U = 2 * (y + hh) + slot
        c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
    else:
        err_u = (h_step - h_id)[seen]
        hu = h_step[T + (1 << nb)]
        Ls = L_K + hu
        C = Ls >> K_bits
        c0 = C & 1
        Tp = T + C
        U = y + hu
        c0_bad = 0
    inj = len(np.unique(U)) == len(np.unique(y))
    in_rng = (int(U.min()) >= -(1 << 20)) and (int(U.max()) < (1 << 20))
    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    mg33, _, r33 = lp_eval(Y, k6, 26, False)
    mg32, _, r32 = lp_eval(Y, k6, 26, True)
    s33 = f"{r33:.2f}" if r33 else "FAIL"
    s32 = f"{r32:.2f}" if r32 else "FAIL"
    # Check Tp bounds and Qh_p!
    Qh = h_step[T + (1 << nb)] >> K_bits
    exact_fwd = int(((Qh + (c0 ^ (Qh & 1))) != C).sum())
    tp_ok = (int(Tp.min()) >= -(1 << nb)) and (int(Tp.max()) < (1 << nb))
    print(f"  {label:24s} np={npairs:2d} err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] "
          f"U_ok={in_rng} tp_ok={tp_ok} c0b={c0_bad} inj={inj} fwdE={exact_fwd}", flush=True)
    print(f"      -> 33r: mg={mg33:11.0f} ({s33}) | 32r: mg={mg32:11.0f} ({s32})", flush=True)

_, q1_nl, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,1,2,3,4,5])
_, P_nl, _ = DC.div_trace(q1_nl, d6, 11, [0,0,1,2,3,4,5])
y_nl = -((P_nl + 1) >> 1)

_, q1_st, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,1,2,3,4])
_, P_st, _ = DC.div_trace(q1_st, d6, 11, [0,0,0,1,2,3,4])
y_st = -((P_st + 1) >> 1)

_, q1_ex, _ = DC.div_trace(delta6 << 4, d6, 11, [0,0,0,0,1,2,3])
_, P_ex, _ = DC.div_trace(q1_ex, d6, 11, [0,0,0,0,1,2,3])
y_ex = -((P_ex + 1) >> 1)

_, q1_5, _ = DC.div_trace(delta6 << 5, d6, 12, [0,0,1,2,3,4,5])
_, P_5, _ = DC.div_trace(q1_5, d6, 12, [0,0,1,2,3,4,5])
y_5 = -((P_5 + 1) >> 1)

print("\n--- Testing H1_m6 configs ---", flush=True)
test_h1("F1=4 nolev K=6 c7+sl", y_nl, 6, 13, 7, slope_bit=True,  slot_mode=True)
test_h1("F1=4 std   K=6 c7+sl", y_st, 6, 13, 7, slope_bit=True,  slot_mode=True)
test_h1("F1=4 std   K=7 c7+sl", y_st, 7, 12, 7, slope_bit=True,  slot_mode=True)
test_h1("F1=4 ex    K=6 c7+sl", y_ex, 6, 13, 7, slope_bit=True,  slot_mode=True)
test_h1("F1=4 ex    K=7 c7+sl", y_ex, 7, 12, 7, slope_bit=True,  slot_mode=True)
test_h1("F1=4 ex    K=6 c6+sl", y_ex, 6, 13, 6, slope_bit=True,  slot_mode=True)
test_h1("F1=5 std   K=7 c7+sl", y_5,  7, 13, 7, slope_bit=True,  slot_mode=False)
test_h1("F1=5 std   K=8 c7+sl", y_5,  8, 12, 7, slope_bit=True,  slot_mode=False)
