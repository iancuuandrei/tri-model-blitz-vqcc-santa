#!/usr/bin/env python3
"""3-second check:
1) Does K=7 with 6-bit cub6 (or 5-bit cub5 + 1-bit B_top) hit mg > +65M (rot_eq <= 235)?
2) Does Qh_est(Z_est, s) with zlo=const (ZERO F1_g in undo!) give 0 / 3,133,452 errors for BOTH K=7 and K=6?!
3) Even better: check if Q_no_zlo = (3*Z^2 >> 4 + ev4 + (1-2s)*cub + const_F1) >> (K+1) works for BOTH fwd & bwd!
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
tgt, tol, d6, k6, y_ex = d["tgt"], d["tol"], d["d6"], d["k6"], d["y_ex"]

def test_no_zlo_undo(label, K_bits, nb, cub_bits=6):
    Lbits = K_bits + 1
    par = 1
    T = y_ex >> K_bits; L_K = y_ex & ((1 << K_bits) - 1)
    Tt = np.arange(-(1 << nb), 1 << nb, dtype=np.int64)
    s_t = (Tt < 0).astype(np.int64)
    Tf_t = np.where(s_t == 1, ~Tt, Tt) & ((1 << nb) - 1)
    yt = (Tt.astype(np.float64) + 0.5) * float(1 << Lbits)
    h_id = RM.f_ideal(yt) - yt
    t_t = (Tt & 1) ^ par

    lo_bits = nb - 8
    Z_t = Tf_t >> lo_bits; zlo_t = Tf_t & ((1 << lo_bits) - 1)
    A4 = Z_t >> 4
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

    # Cubic on cub_bits top bits of Z + linear slope on remaining (8 - cub_bits) bits!
    rem_b = 8 - cub_bits
    Ac = Z_t >> rem_b
    Bc = Z_t & ((1 << rem_b) - 1)
    if rem_b > 0:
        sl_tab = np.array([int(round(2.0 * 3.0 * 160.0 * (((16 * a4 + 8) / 256.0) ** 2) / 256.0)) for a4 in range(16)], dtype=np.int64)
        cub_sl = (sl_tab[A4] * Bc) >> 1
    else:
        cub_sl = np.zeros_like(Tt)
    cubc = np.array([int(round((odd_g - cub_sl)[Ac == ai].mean())) for ai in range(1 << cub_bits)], dtype=np.int64)
    ev4  = np.array([int(round((even_g - q_z2)[A4 == ai].mean())) for ai in range(16)], dtype=np.int64)

    tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cubc[Ac] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
    h_half_t = np.maximum(tot_g >> 1, 0)
    max_T_pos = int(T.max()); max_L_top = int(L_K[T == max_T_pos].max())
    while max_T_pos + ((max_L_top + int(h_half_t[max_T_pos + (1 << nb)])) >> K_bits) >= (1 << nb):
        ev4[max_T_pos >> (lo_bits + 4)] -= 2
        tot_g = q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cubc[Ac] + cub_sl) + F1_g + ((Tf_t & 1) ^ s_t)
        h_half_t = np.maximum(tot_g >> 1, 0)

    seen = np.zeros(len(Tt), dtype=bool); seen[T + (1 << nb)] = True
    err_u = (2 * h_half_t + t_t - h_id)[seen]
    hh = h_half_t[T + (1 << nb)]
    slot = (T & 1) ^ par
    Ls = L_K + hh
    C = Ls >> K_bits; Lpp = Ls & ((1 << K_bits) - 1); c0 = C & 1; Tp = T + C; ch = C >> 1
    U = 2 * (y_ex + hh) + slot

    Y = RM.main_rows(U, d6, 6, 5, 1, "zero")
    fire, ang, fixed = DC.ring_fast(Y, k6, 26)
    tot = fixed.copy()
    for a_, f_ in zip(ang, fire): tot += np.where(f_ == 1, np.uint64(a_), np.uint64(0))
    err = (tot - tgt).view(np.int64).astype(np.float64)
    fire_c = np.vstack([fire, np.ones((1, len(err)), dtype=np.uint8)])
    mg33, _, _, _ = DC.lp_dv(err, tol, fire_c, rounds=45)
    eps = math.pi * max(mg33, 1.0) / 2.0 ** 64 / 33
    r33 = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0 if mg33 > 0 else float("inf")
    print(f"\n=== {label} (K={K_bits}, cub={cub_bits}b): err=[{err_u.min():+.2f},{err_u.max():+.2f}] C=[{C.min()},{C.max()}] 33r mg={mg33:.0f} ({r33:.2f}) ===")

    # Check ZERO-zlo undo! Replace zlo by midpoint (1<<(lo_bits-1))!
    # Wait: even simpler! Just compute h_nozlo(Z, s) = (q_z2(Z) + ev4(A4) + (1-2s)*cubc(Ac) + mid_F1(Z)) >> 1!
    mid_zlo = 1 << (lo_bits - 1)
    F1_mid = np.zeros_like(Tt)
    for b in range(lo_bits):
        sh = sh_f1 - b
        if (mid_zlo >> b) & 1:
            F1_mid += (W_t >> sh) + ((W_t >> (sh - 1)) & 1)
    h_nozlo_t = np.maximum((q_z2 + ev4[A4] + np.where(s_t == 1, -1, 1) * (cubc[Ac] + cub_sl) + F1_mid) >> 1, 0)
    # Test directly on T (fwd!) AND on T_est = Tp - Q_sq(5b) (bwd!) AND directly on Tp (NO Q_sq at all!!)!
    tb = K_bits - 1
    s_in = (T < 0).astype(np.int64); s_p = (Tp < 0).astype(np.int64)
    Tf_p = np.where(s_p == 1, ~Tp, Tp) & ((1 << nb) - 1)
    Q_sq5 = (3 * ((Tf_p >> (nb - 5)) ** 2)) >> (2 * 5 - 11 + K_bits)
    T_est = np.clip(Tp - Q_sq5, -(1 << nb), (1 << nb) - 1)

    for nm, Tarr, sarr in [("FWD no-zlo on T", T, s_in), ("BWD no-zlo on T_est(5b)", T_est, (T_est < 0).astype(np.int64)), ("BWD no-zlo DIRECT on Tp!", Tp, s_p)]:
        h_e = h_nozlo_t[Tarr + (1 << nb)]
        Qh_e = h_e >> K_bits; rh_e = h_e & ((1 << K_bits) - 1)
        ch_e = (Qh_e + (1 - c0)) >> 1
        b_e = c0 ^ (Qh_e & 1)
        # Try 1-bit rule WITHOUT s (both directions!)
        pp = ((b_e == 0) & (((Lpp >> tb) & 1) == 0) & (((rh_e >> tb) & 1) == 1)).astype(np.int64)
        pn = ((b_e == 1) & (((Lpp >> tb) & 1) == 1) & (((rh_e >> tb) & 1) == 0)).astype(np.int64)
        e1 = int((ch != (ch_e + pp - pn)).sum())
        # Try 2-bit rule (Lpp < 2^{K-2} & rh >= 3*2^{K-2}, etc.) -> or check if exact threshold [Lpp < rh_e] works!
        # WAIT A SECOND!! CHECK EXACT [Lpp < rh_e]!!
        # If rh_e is within +-23 of rh_true, then whenever b_e != b_true, Lpp and rh_e are on OPPOSITE sides of the wrap!
        # Specifically:
        #   if b_e == 0 (thinks Lpp >= rh_e) but actually b_true == 1 (Lpp < rh_true), when is rh_e - Lpp > 64?
        #   Let's check err of `d = (rh_e - Lpp)`!
        #   - If ch_true == ch_e: Lpp = (L_K + rh_true) mod 2^K, with (b_true == b_e)!
        #     * If b_e == 0: Lpp = L_K + rh_true >= rh_true >= rh_e - 23 -> Lpp - rh_e >= -23!
        #     * If b_e == 1: Lpp = L_K + rh_true - 2^K < rh_true <= rh_e + 23 -> Lpp - rh_e < +23!
        #   - If ch_true == ch_e + 1 (so b_e == 0, actually wrapped!): Lpp = L_K + rh_true - 2^K <= 23 -> Lpp - rh_e <= 23 - (128 - 23) = -82!!
        #   - If ch_true == ch_e - 1 (so b_e == 1, actually didn't wrap!): Lpp = L_K + rh_true >= 128 - 23 -> Lpp - rh_e >= +82!!
        #   SO `pp = (b_e == 0) & (Lpp + 64 < rh_e)`? NO: `rh_e - Lpp >= 64` <=> `pp_sub = (b_e == 0) & ((rh_e - Lpp) >= 64)`!!
        #   CHECK THAT FOR K=7 (2^K = 128)!!
        halfK = 1 << (K_bits - 1)
        pp_d = ((b_e == 0) & ((rh_e - Lpp) >= halfK)).astype(np.int64)
        pn_d = ((b_e == 1) & ((Lpp - rh_e) >= halfK)).astype(np.int64)
        ed = int((ch != (ch_e + pp_d - pn_d)).sum())
        print(f"  {nm:26s}: diff=[{(ch-ch_e).min():+d},{(ch-ch_e).max():+d}] | 1b_err={e1:6d} | sub_halfK_err={ed:6d}")

test_no_zlo_undo("ex K=7 cub6", 7, 12, cub_bits=6)
test_no_zlo_undo("ex K=6 cub5", 6, 13, cub_bits=5)
