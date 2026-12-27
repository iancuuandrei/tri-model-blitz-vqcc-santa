#!/usr/bin/env python3
"""2-second check: does T_mid = T + (C & 15) (and T_mid - 8) give LITERALLY 0 / 3,133,452 errors for BOTH
C[4..6] uncomputation AND C[1..3] computation in our peak-35 2-half H1_m6 undo?!"""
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

lo_bits = nb - 8  # 5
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

# Check T_mid = T + (C & 15) and T_mid - 8!
T_mid = T + (C & 15)
tb = K_bits - 1  # 5
for nm, Te in [("T_mid (T + C&15)", T_mid), ("T_mid - 8", np.clip(T_mid - 8, -(1<<nb), (1<<nb)-1))]:
    hh_e = h_half_t[Te + (1 << nb)]
    Qh_e = hh_e >> K_bits; rh_e = hh_e & ((1 << K_bits) - 1)
    ch_e = (Qh_e + (1 - c0)) >> 1
    b_e = c0 ^ (Qh_e & 1)
    s_e = (Te < 0).astype(np.int64)
    pp = ((s_e == 1) & (b_e == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_e >> tb) & 1) == 1)).astype(np.int64)
    pn = ((s_e == 0) & (b_e == 1) & (((Lpp >> tb) & 1) == 1) & (((rh_e >> tb) & 1) == 0)).astype(np.int64)
    print(f"{nm:20s}: diff=[{(ch-ch_e).min():+d},{(ch-ch_e).max():+d}] | 1b_both_err={int((ch != (ch_e + pp - pn)).sum())} | C>>4 err={int(((C>>4) != (((ch_e+pp-pn)>>3))).sum())}")
