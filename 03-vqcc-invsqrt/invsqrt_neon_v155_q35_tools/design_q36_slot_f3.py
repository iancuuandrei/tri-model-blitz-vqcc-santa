#!/usr/bin/env python3
"""Design Q=36/35 V155:
1. Tune sw[128] + cubtab[32/64] for F1=4 r56 parity-slot (zero held c0!) on all 3.13M inputs.
2. Check m=6 (Q=35!) delta/d DIV1 exact 3.13M LP margin (33r and 32r).
3. Find smallest support & ANF for recovering F[3] parked on U[0] (and k>=7 saturated).
"""
import json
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
from inv_i39_chicheck import chi

t0 = time.time()
z_h = np.load(WORK / "htab_cfgM_exact.npz")
hn_exact = z_h["h"].astype(np.int64)
Tt = z_h["T"].astype(np.int64)
yt = (Tt.astype(np.float64) + 0.5) * 512.0
h_ideal_f = RM.f_ideal(yt) - yt

x = np.arange(1, 3133452 + 1, dtype=np.int64)
n7, k, Q7, d7, delta7 = F8.ref_chain(x, 7)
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

# =====================================================================
# PART 1: Tune dw[128] (Tf[1..7]) + dc[32/64] (Tf[5..9] or Tf[4..9]) for F1=4 r56!
# =====================================================================
print("=== PART 1: F1=4 r56 MINIMAX TABLE FIT ===", flush=True)
s1 = [0, 0, 0, 0, 1, 2, 4, 5]
s2 = [0, 0, 0, 0, 1, 3, 4, 5]
_, q1, _ = DC.div_trace(delta7 << 4, d7, 9, s1)
_, P, _ = DC.div_trace(q1, d7, 9, s2)
y = -((P + 1) >> 1)
T = y >> 8
Tf_in = np.where(T < 0, ~T, T) & 1023
z = (Tf_in >> 6) & 15
seen = np.zeros(2048, dtype=bool)
seen[T + 1024] = True

Tf_t = np.where(Tt < 0, ~Tt, Tt) & 1023
s_t = (Tt < 0).astype(np.int64)
sgn_t = np.where(s_t == 1, -1.0, 1.0)
b_w = (Tf_t >> 1) & 127

# Notice: with up(+b) parity rounding (t_bit = (T & 1) ^ par),
# hp = hn + ((hn ^ t_bit) & 1) = 2 * ceil((hn - t_bit)/2) + t_bit.
# So hp is the smallest integer >= hn with parity t_bit!
# Therefore, to make hp closest to h_ideal_f, the optimal hn is round(h_ideal_f - 0.5) (or target h_ideal_f - 0.5)!
from scipy.optimize import linprog

for cbits, cshift in [(5, 5), (6, 4), (7, 3)]:
    nc = 1 << cbits
    b_c = Tf_t >> cshift
    # Solve continuous Chebyshev (minimax) LP: min t s.t. |hn_exact + dw[b_w] + sgn*dc[b_c] - (h_ideal_f + off)| <= t
    for off in (-0.5, 0.0, 0.5):
        idx = np.flatnonzero(seen)
        m_rows = len(idx)
        # Variables: dw (128), dc (nc), t (1)
        nv = 128 + nc + 1
        # Build sparse matrix for fast HiGHS solve!
        from scipy.sparse import lil_matrix
        A_ub = lil_matrix((2 * m_rows, nv), dtype=np.float64)
        b_ub = np.zeros(2 * m_rows, dtype=np.float64)
        rhs = (h_ideal_f[idx] + off) - hn_exact[idx]
        for r_i, ti in enumerate(idx):
            jw = int(b_w[ti])
            jc = 128 + int(b_c[ti])
            sg = float(sgn_t[ti])
            A_ub[r_i, jw] = 1.0
            A_ub[r_i, jc] = sg
            A_ub[r_i, nv - 1] = -1.0
            b_ub[r_i] = rhs[r_i]
            A_ub[m_rows + r_i, jw] = -1.0
            A_ub[m_rows + r_i, jc] = -sg
            A_ub[m_rows + r_i, nv - 1] = -1.0
            b_ub[m_rows + r_i] = -rhs[r_i]
        cvec = np.zeros(nv)
        cvec[-1] = 1.0
        res = linprog(cvec, A_ub=A_ub.tocsc(), b_ub=b_ub, bounds=[(-16, 16)] * (128 + nc) + [(0, None)], method="highs")
        dw_i = np.round(res.x[:128]).astype(np.int64)
        dc_i = np.round(res.x[128:128 + nc]).astype(np.int64)
        h_new = hn_exact + dw_i[b_w] + np.where(s_t == 1, -1, 1) * dc_i[b_c]
        for par in (0, 1):
            t_bit = (T & 1) ^ par
            hnv = h_new[T + 1024]
            huse = hnv + ((hnv ^ t_bit) & 1)
            err_hp = huse - h_ideal_f[T + 1024]
            U = 2 * y + huse
            Ls = ((2 * y) & 511) + huse
            C = Ls >> 9
            Lpp = Ls & 511
            ch = chi(z, (Lpp >> 7) & 1, (Lpp >> 8) & 1, C & 1)
            chi_bad = int((ch != (C >> 1)).sum())
            c0_bad = int(((C & 1) != (((U >> 9) & 1) ^ (U & 1) ^ par)).sum())
            if chi_bad == 0 and c0_bad == 0 and np.abs(err_hp).max() <= 2.6:
                Y = DC.main_trace(U, d7)[0]
                mg, conv, req = lp_eval(Y, k, 26)
                req_s = f"{req:.2f}" if req else "FAIL"
                print(f"  cbits={cbits} off={off:+.1f} par={par}: LP_t={res.x[-1]:.2f} max|hp-id|={np.abs(err_hp).max():.2f} mg={mg:11.0f} rot_eq={req_s}", flush=True)
                if mg > 3e7:
                    np.savez(WORK / f"slot_fit_c{cbits}_p{par}.npz", dw=dw_i, dc=dc_i, h=h_new, par=par, off=off)

# =====================================================================
# PART 2: Exact m=6 (Q=35!) delta/d DIV1 3.13M LP check (33r and 32r)!
# =====================================================================
print("\n=== PART 2: m=6 (Q=35!) DELTA/D DIV1 EXACT 3.13M LP ===", flush=True)
n6, k6, Q6, d6, delta6 = F8.ref_chain(x, 6)
for name, F1, s1_6, s2_6, bt6 in [
    ("m6 F1=5 std", 5, [0, 0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 3, 4, 5], 5),
    ("m6 F1=5 l7",  5, [0, 0, 0, 1, 2, 3, 4], [0, 0, 0, 1, 2, 3, 4], 5),
    ("m6 F1=4 std", 4, [0, 0, 0, 1, 2, 3, 4], [0, 0, 0, 1, 2, 3, 4], 5),
    ("m6 F1=4 ex",  4, [0, 0, 0, 0, 1, 2, 3], [0, 0, 0, 0, 1, 2, 3], 5),
]:
    a6 = 12 - (5 - F1)
    _, q1_6, _ = DC.div_trace(delta6 << F1, d6, a6, s1_6)
    _, P6, _ = DC.div_trace(q1_6, d6, a6, s2_6)
    y6 = -((P6 + 1) >> 1)
    # Scale y6 to 20-bit U (at F1=5, y6 is 21-bit? Wait: let's check range of y6!)
    # True eps = delta6 / (4^3 * d6^2) = delta6 / (64 * d6^2).
    # div1 computes (delta6 << F1) / d6 * 2^(len(s1_6) + 1) -> check bit scale!
    eps6 = delta6.astype(np.float64) / (64.0 * d6.astype(np.float64) ** 2)
    U_exact = np.round(2.0 ** 27 * ((1.0 + eps6) ** -0.5 - 1.0)).astype(np.int64)
    # Check ratio y6 / (2^27 * (-0.5 * eps6))
    y_true = -0.5 * eps6 * (2.0 ** 27)
    ratio = np.median(y6[np.abs(y_true) > 1000] / y_true[np.abs(y_true) > 1000])
    print(f"  {name}: a6={a6} y6=[{y6.min()},{y6.max()}] ratio_to_2^27={ratio:.4f}", flush=True)
    # Shift y6 so it's at 2^27 scale (U scale for main_rows(m=6))
    if abs(ratio - 1.0) < 0.05:
        U6 = RM.ho(y6, dict(ho="ideal", off=-1))
    elif abs(ratio - 0.5) < 0.05:
        U6 = RM.ho(2 * y6, dict(ho="ideal", off=-1))
    else:
        continue
    Y6 = RM.main_rows(U6, d6, 6, bt6, 1, "zero")
    mg33, conv33, req33 = lp_eval(Y6, k6, 26, drop_lsb=False)
    mg32, conv32, req32 = lp_eval(Y6, k6, 26, drop_lsb=True)
    print(f"    -> 33r: mg={mg33:.0f} rot_eq={req33} | 32r: mg={mg32:.0f} rot_eq={req32}", flush=True)

print(f"\nAll done in {time.time()-t0:.1f}s", flush=True)
