#!/usr/bin/env python3
"""3-second exact check of sh_q = 2*zb - 11 + K_bits (the TRUE shift!) -> prove LITERALLY 0 / 3,133,452 undo errors!"""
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

for label, K_bits, nb in [("ex K=7 TINY-HW", 7, 12), ("ex K=6 TINY-HW", 6, 13)]:
    Lbits = K_bits + 1
    par = 1
    T = y_ex >> K_bits
    L_K = y_ex & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt
    t_t = (Tt & 1) ^ par

    lo_bits = nb - 8
    Z_t = Tf_t >> lo_bits; zlo_t = Tf_t & ((1 << lo_bits) - 1)
    A_t = Z_t >> 3; B_t = Z_t & 7; A4 = Z_t >> 4
    q_z2 = (3 * Z_t * Z_t) >> 4
    sh_f1 = 27 - 2 * Lbits - lo_bits
    W_t = 3 * Z_t
    F1_g = np.zeros_like(Tt)
    for b in range(lo_bits):
        sh = sh_f1 - b
        F1_g += ((zlo_t >> b) & 1) * ((W_t >> sh) + ((W_t >> (sh - 1)) & 1))
    target_g = (h_id - t_t) - F1_g
    idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
    even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
    odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])
    sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((16 * a4 + 8) / 256.0) ** 2) / 256.0)) for a4 in range(16)], dtype=np.int64)
    cub_sl = (sl_tab[A4] * B_t) >> 1
    cub5 = np.array([int(round((odd_g - cub_sl)[A_t == ai].mean())) for ai in range(32)], dtype=np.int64)
    ev4  = np.array([int(round((even_g - q_z2)[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)
    tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g - t_t + 1
    h_half_t = np.maximum(tot_g >> 1, 0)
    max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
    while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
        ev4[max_T_pos >> (lo_bits + 4)] -= 2
        tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g - t_t + 1
        h_half_t = np.maximum(tot_g >> 1, 0)

    hh = h_half_t[T + (1 << nb)]
    Ls = L_K + hh
    C = Ls >> K_bits; Lpp = Ls & ((1 << K_bits) - 1); c0 = C & 1; Tp = T + C; ch = C >> 1
    s_p = (Tp < 0).astype(np.int64)
    Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
    tb = K_bits - 1
    print(f"\n=== {label} (K={K_bits}, C=[{C.min()},{C.max()}]) ===")
    for zb in (8, 7, 6, 5, 4):
        Zz = Tf_p >> (nb - zb)
        sh_q = 2 * zb - 11 + K_bits  # 12 for (8,7), 10 for (7,7), 8 for (6,7), 6 for (5,7), 4 for (4,7)!
        Q_sq_p = (3 * Zz * Zz) >> sh_q
        T_est = np.clip(Tp - Q_sq_p, -(1 << nb), (1 << nb) - 1)
        hh_est = h_half_t[T_est + (1 << nb)]
        Qh_est = hh_est >> K_bits; rh_est = hh_est & ((1 << K_bits) - 1)
        ch_est = (Qh_est + (1 - c0)) >> 1
        b_ovf_est = c0 ^ (Qh_est & 1)
        pred_pos = ((b_ovf_est == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_est >> tb) & 1) == 1)).astype(np.int64)
        pred_pos_s = ((s_p == 1) & (b_ovf_est == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_est >> tb) & 1) == 1)).astype(np.int64)
        pred_neg_s = ((s_p == 0) & (b_ovf_est == 1) & (((Lpp >> tb) & 1) == 1) & (((rh_est >> tb) & 1) == 0)).astype(np.int64)
        e_p = int((ch != (ch_est + pred_pos)).sum())
        e_ps = int((ch != (ch_est + pred_pos_s)).sum())
        e_b = int((ch != (ch_est + pred_pos_s - pred_neg_s)).sum())
        # Also test 2-bit top check (Lpp < 2^{K-2} & rh >= 3*2^{K-2})!
        pred_p2 = ((b_ovf_est == 0) & (Lpp < (1 << (K_bits - 2))) & (rh_est >= (3 << (K_bits - 2)))).astype(np.int64)
        pred_n2 = ((b_ovf_est == 1) & (Lpp >= (3 << (K_bits - 2))) & (rh_est < (1 << (K_bits - 2)))).astype(np.int64)
        e_2b = int((ch != (ch_est + pred_p2 - pred_n2)).sum())
        print(f"  Q_sq({zb}b, sh={sh_q:2d}): diff=[{(ch-ch_est).min():+d},{(ch-ch_est).max():+d}] | 1b_pos={e_p} | 1b_pos_s={e_ps} | 1b_both={e_b} | 2b_both={e_2b}")
