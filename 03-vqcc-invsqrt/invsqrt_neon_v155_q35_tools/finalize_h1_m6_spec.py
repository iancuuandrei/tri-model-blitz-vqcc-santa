#!/usr/bin/env python3
"""5-second check to lock the FINAL H1_m6 arithmetic spec (no W=3*Z needed! 5b cub5 + sl + 4b ev4):
Checks:
  (A) ex K=6 with plain Z-shifts for F1 (ZERO W=3*Z register!)
  (B) ex K=7 with 5-bit sl5 and plain Z-shifts for F1 (C in [0,48] = only 5 bits c1..c5!)
  (C) Exact Pass-1 carry range b = (2*L + r_tot') >> (K+1) and 0-error analytic undo check!
"""
import math, os, sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"; TOOLS = WORK / "v155_src/tools"
sys.argv.append(str(SRC))
sys.path.insert(0, str(SRC)); sys.path.append(str(TOOLS))
import r37_inv_40_model as RM, r54_inv_tail_dc as DC

d = np.load(WORK / "m6_full_cache.npz")
tgt, tol, d6, k6, y_ex, y_st = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_ex"], d["y_st"]

def check_spec(label, y, K_bits, nb, use_5b_sl=False, plain_z=True):
    Lbits = K_bits + 1
    par = 1
    T = y >> K_bits
    L_K = y & ((1 << K_bits) - 1)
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
    sh_f1 = 27 - 2 * Lbits - lo_bits  # 7 for K=7, 8 for K=6
    F1_g = np.zeros_like(Tt)
    if plain_z:
        # Plain Z shifts (NO W=3*Z register!): 3*Z = 2*Z + Z -> (Z >> (sh-1)) + (Z >> sh)!
        # Include round bit (Z >> (sh-2)) & 1 as free carry-in? Even simpler: just (Z >> (sh-1)) + (Z >> sh)!
        for b in range(lo_bits):
            sh = sh_f1 - b
            term = (Z_t >> (sh - 1)) + (Z_t >> sh)
            F1_g += ((zlo_t >> b) & 1) * term
    else:
        W_t = 3 * Z_t
        for b in range(lo_bits):
            sh = sh_f1 - b
            F1_g += ((zlo_t >> b) & 1) * ((W_t >> sh) + ((W_t >> (sh - 1)) & 1))

    target_g = (h_id - t_t) - F1_g
    idx_p = (1 << nb) + Tf_t; idx_n = (1 << nb) - 1 - Tf_t
    even_g = 0.5 * (target_g[idx_p] + target_g[idx_n])
    odd_g  = 0.5 * (target_g[idx_p] - target_g[idx_n])

    if use_5b_sl:
        # Exact slope per 5-bit A_t bin in half-U units (0..4, 3 bits!)
        sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((8 * ai + 4) / 256.0) ** 2) / 256.0)) for ai in range(32)], dtype=np.int64)
        cub_sl = (sl_tab[A_t] * B_t) >> 1
    else:
        sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((16 * a4 + 8) / 256.0) ** 2) / 256.0)) for a4 in range(16)], dtype=np.int64)
        cub_sl = (sl_tab[A4] * B_t) >> 1

    cub5 = np.array([int(round((odd_g - cub_sl)[A_t == ai].mean())) for ai in range(32)], dtype=np.int64)
    ev4  = np.array([int(round((even_g - q_z2)[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)
    # Note: -t_t + 1 = Tf_t[0] ^ s_t (1 CNOT!)
    tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
    h_half_t = np.maximum(tot_g >> 1, 0)
    max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
    while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
        ev4[max_T_pos >> (lo_bits + 4)] -= 2
        tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cub5[A_t] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
        h_half_t = np.maximum(tot_g >> 1, 0)

    seen = np.zeros(len(Tt), dtype=bool); seen[T + (1 << nb)] = True
    err_u = (2 * h_half_t + t_t - h_id)[seen]
    hh = h_half_t[T + (1 << nb)]
    slot = (T & 1) ^ par
    Ls = L_K + hh
    C = Ls >> K_bits; Lpp = Ls & ((1 << K_bits) - 1); c0 = C & 1; Tp = T + C; ch = C >> 1
    U = 2 * (y + hh) + slot
    c0_bad = int((c0 != ((Tp & 1) ^ slot ^ par)).sum())
    inj = len(np.unique(U)) == len(np.unique(y))

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    fire, ang, fixed = DC.ring_fast(Y, k6, 26)
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire): tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg33, _, _, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
    eps33 = math.pi * max(mg33, 1.0) / 2.0 ** 64 / 33
    r33 = 33 * (0.56 * math.log2(1.0 / eps33) + 5.3) / 4.0 if mg33 > 0 else float("inf")

    # Check 0-error analytic undo with 5-bit Q_sq!
    s_p = (Tp < 0).astype(np.int64)
    Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
    tb = K_bits - 1
    Zz = Tf_p >> (nb - 5)
    sh_q = 2 * 5 - 11 + K_bits
    Q_sq_p = (3 * Zz * Zz) >> sh_q
    T_est = np.clip(Tp - Q_sq_p, -(1 << nb), (1 << nb) - 1)
    hh_est = h_half_t[T_est + (1 << nb)]
    Qh_est = hh_est >> K_bits; rh_est = hh_est & ((1 << K_bits) - 1)
    ch_est = (Qh_est + (1 - c0)) >> 1
    b_ovf_est = c0 ^ (Qh_est & 1)
    pp = ((s_p == 1) & (b_ovf_est == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_est >> tb) & 1) == 1)).astype(np.int64)
    pn = ((s_p == 0) & (b_ovf_est == 1) & (((Lpp >> tb) & 1) == 1) & (((rh_est >> tb) & 1) == 0)).astype(np.int64)
    uerr = int((ch != (ch_est + pp - pn)).sum())
    print(f"{label:26s}: err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] c0b={c0_bad} inj={inj} undo5b_err={uerr} | 33r mg={mg33:11.0f} ({r33:.2f})", flush=True)

check_spec("ex K=6 plainZ 4bsl", y_ex, 6, 13, use_5b_sl=False, plain_z=True)
check_spec("ex K=6 plainZ 5bsl", y_ex, 6, 13, use_5b_sl=True,  plain_z=True)
check_spec("ex K=7 plainZ 5bsl", y_ex, 7, 12, use_5b_sl=True,  plain_z=True)
check_spec("ex K=7 W3Z    5bsl", y_ex, 7, 12, use_5b_sl=True,  plain_z=False)
check_spec("st K=6 plainZ 5bsl", y_st, 6, 13, use_5b_sl=True,  plain_z=True)
