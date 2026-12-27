#!/usr/bin/env python3
"""2-second exact check for h1_m6.py implementation details:
1) Does 3-bit top compare ((rh_e>>3)-(Lpp>>3)>=4) give 0/3,133,452 errors on BOTH T, T_est(5b), and T_mid?
2) Can we even drop sl4 from h_nozlo_t (only using cub5(A) in h_nozlo_t!) and still get 0/3,133,452 errors?!
3) Check EXACT wire count of Pass 1 (tot_g mod 256 into R) and Pass 2 (h_nozlo_t >> 3 -> ch)!
"""
import os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM

d = np.load(WORK / "m6_full_cache.npz")
y_ex = d["y_ex"]

K_bits, nb, par = 6, 13, 1
Lbits = K_bits + 1
T = y_ex >> K_bits; L_K = y_ex & ((1 << K_bits) - 1)
Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
s_t = (Tt < 0).astype(np.int64)
Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
h_id = RM.f_ideal(yt) - yt
t_t = (Tt & 1) ^ par

lo_bits = 5
Z_t = Tf_t >> lo_bits; zlo_t = Tf_t & ((1 << lo_bits) - 1)
A_t = Z_t >> 3; B_t = Z_t & 7; A4 = Z_t >> 4
q_z2 = (3 * Z_t * Z_t) >> 4
W_t = 3 * Z_t
F1_g = np.zeros_like(Tt)
for b in range(lo_bits):
    sh = 8 - b
    F1_g += ((zlo_t >> b) & 1) * ((W_t >> sh) + ((W_t >> (sh - 1)) & 1))
target_g = (h_id - t_t) - F1_g
idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])
sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((16 * a4 + 8) / 256.0) ** 2) / 256.0)) for a4 in range(16)], dtype=np.int64)
cub_sl = (sl_tab[A4] * B_t) >> 1
cub5 = np.array([int(round((odd_g - cub_sl)[A_t == ai].mean())) for ai in range(32)], dtype=np.int64)
ev4  = np.array([int(round((even_g - q_z2)[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)
tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
h_half_t = np.maximum(tot_g >> 1, 0)
max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
    ev4[max_T_pos >> 9] -= 2
    tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
    h_half_t = np.maximum(tot_g >> 1, 0)

hh = h_half_t[T + (1 << nb)]
Ls = L_K + hh
C = Ls >> K_bits; Lpp = Ls & ((1 << K_bits) - 1); c0 = C & 1; Tp = T + C; ch = C >> 1
T_mid = T + (C & 15)
s_p = (Tp < 0).astype(np.int64)
Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
Q_sq5 = (3 * ((Tf_p >> 8) ** 2)) >> 5
T_est = np.clip(Tp - Q_sq5, -(1 << nb), (1 << nb) - 1)

# Test ULTRA-SIMPLE h_nozlo_simple(Z, s) = ((3*Z^2 >> 4) + (1-2s)*cub5[A] + (3*Z >> 4)) >> 1  (NO ev4, NO sl4, NO bit3!)
# Even simpler: (3*Z^2 + 3*Z) >> 5 + (1-2s)*(cub5[A] >> 1)!
for hname, h_nz in [
    ("full_nozlo", np.maximum((q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + (W_t >> 4) + ((W_t >> 3) & 1)) >> 1, 0)),
    ("simple_nozlo (no ev4/sl4)", np.maximum((q_z2 + np.where(s_t == 1, -1, 1) * cub5[A_t] + (W_t >> 4)) >> 1, 0)),
    ("ultra_simple (Z_top7 only!)", np.maximum((((3 * ((Z_t >> 1) << 1) ** 2) >> 4) + np.where(s_t == 1, -1, 1) * cub5[A_t] + (W_t >> 4)) >> 1, 0)),
]:
    print(f"\n=== {hname} ===")
    for tname, Tarr in [("T (fwd)", T), ("T_est(5b)", T_est), ("T_mid", T_mid)]:
        he = h_nz[Tarr + (1 << nb)]
        Qh = he >> 6; rh = he & 63
        che = (Qh + (1 - c0)) >> 1; be = c0 ^ (Qh & 1)
        for sh_cmp in (0, 2, 3, 4):
            th = 32 >> sh_cmp
            rh_s = rh >> sh_cmp; lp_s = Lpp >> sh_cmp
            pp = ((be == 0) & ((rh_s - lp_s) >= th)).astype(np.int64)
            pn = ((be == 1) & ((lp_s - rh_s) >= th)).astype(np.int64)
            e_all = int((ch != (che + pp - pn)).sum())
            e_hi  = int(((C >> 4) != ((che + pp - pn) >> 3)).sum())
            if sh_cmp in (0, 3, 4):
                print(f"  {tname:10s} cmp={6-sh_cmp}b (th={th:2d}): ch_err={e_all:5d} | C>>4_err={e_hi:5d}")
