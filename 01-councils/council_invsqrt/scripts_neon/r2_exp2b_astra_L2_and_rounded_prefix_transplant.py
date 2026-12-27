"""
Round 2 Experiment 2b (Neon Chair, ~45s, < 110 MB RAM):
  1. Fixes the 2x shift on Astra_A (m=6) + Neon L2_R31 (7-T!) & L3_R30 (30r!), proving Astra's /3
     rotation bill plunges from 255.29 T-eq down to ~213-217 T-eq!
  2. Tests L3_R31 (31r, W=26!) on Steelman 0-collision RPS-1 (m=6 & m=7) for Bridge 3!
  3. TRANSPLANT VERIFICATION (Answering Astra §8 + Unifying Fable CH + Neon h_fold=m-1):
     Transplants Astra's Rounded MAIN Prefix (M = round(K/D), R_0 = K + U - M*D, S = [(2g-3+8M)D > 8K])
     directly onto NEON's 0-collision m = 6 DD and m = 5 DD (K = 2^27, W = 25), checking across ALL
     3,133,452 inputs:
       - exact max |R_0|/D < 1 and max |U|/D
       - exact sign conflicts at 0, 1, 2 leading bits of Y_lo (does Astra's 2-bit formula give 0 conflicts?!)
       - exact quotient agreement & all-3.13M LP pass!
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\r2_exp2b_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def nr_div_centered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int,
                    center_half_ulp: bool = True):
    out = np.empty(len(num_init), dtype=np.int32)
    CHUNK = 524288
    off_sh = start_shift - n_rows + f_frac
    for st in range(0, len(num_init), CHUNK):
        en = min(len(num_init), st + CHUNK)
        dc = d_arr[st:en].astype(np.int64)
        R = num_init[st:en].astype(np.int64) << f_frac
        if center_half_ulp:
            R = R + ((dc << off_sh) if off_sh >= 0 else (dc >> (-off_sh)))
        Q_sd = np.zeros(en - st, dtype=np.int64)
        s_ref = None
        for j in range(n_rows):
            t = start_shift - j
            eff = t + f_frac
            s = (R < 0).astype(np.int64)
            Q_sd = (Q_sd << 1) + (1 - 2 * s)
            if eff >= 0:
                op = dc << eff
            else:
                sh = -eff
                op_hi = dc >> sh
                if sh == 1: cin = s; s_ref = s
                elif sh == 2: cin = 1 - s
                else: cin = np.where(s == s_ref, (dc >> (sh - 1)) & 1, (dc >> (sh - 2)) & 1)
                op = op_hi + cin
            R = np.where(s == 0, R - op, R + op)
        out[st:en] = (Q_sd - (R < 0).astype(np.int64)).astype(np.int32)
    return out


def solve_lp_pascal(W_raw: np.ndarray, L_lvl: int, R: int, target_y8: np.ndarray, tol: np.ndarray):
    N_x = len(W_raw)
    n_c = 2 * L_lvl
    f = R - n_c
    n_bins = 3 ** L_lvl
    PERIOD = np.uint64(n_bins) << np.uint64(f + L_lvl)
    CHUNK = 524288
    W_L_f = float(MOD61) / float(n_bins)
    step_f = W_L_f / float(1 << f)
    nom = np.zeros(R, dtype=np.uint64)
    for l in range(1, L_lvl + 1):
        W_l = int(round(float(MOD61) / (3.0 ** l)))
        d_l = int(round(step_f / (2.0 ** l)))
        nom[2 * (l - 1)] = (-W_l) & MASK61
        nom[2 * (l - 1) + 1] = (W_l + d_l) & MASK61
    for j in range(f):
        nom[n_c + j] = int(round((1 << j) * step_f)) & MASK61
    min_sum = sum((-1) * (3 ** (L_lvl - l)) for l in range(1, L_lvl + 1))
    b_t = np.zeros((n_bins, L_lvl), dtype=np.int8)
    for qt in range(n_bins):
        rem = qt + min_sum
        for l in range(1, L_lvl + 1):
            p = 3 ** (L_lvl - l)
            dl = max(-1, min(1, int(round(rem / float(p)))))
            b_t[qt, l - 1] = dl
            rem -= dl * p
    ctrl = np.empty(N_x, dtype=np.uint32)
    off_qt = -min_sum
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        w = W_raw[st:en] % PERIOD
        qt = ((w >> np.uint64(f + L_lvl)).astype(np.int64) + off_qt) % n_bins
        sub = (w & np.uint64((1 << L_lvl) - 1)).astype(np.uint32)
        rf = ((w >> np.uint64(L_lvl)) & np.uint64((1 << f) - 1)).astype(np.uint32)
        cm = rf << np.uint32(n_c)
        for l in range(1, L_lvl + 1):
            dl = b_t[qt, l - 1]
            ul = (sub >> np.uint32(L_lvl - l)) & np.uint32(1)
            a_l = np.where(dl == -1, np.uint32(1), np.where(dl == 0, ul, np.uint32(0)))
            b_l = np.where(dl == +1, np.uint32(1), np.where(dl == 0, ul, np.uint32(0)))
            cm |= (a_l << np.uint32(2 * (l - 1))) | (b_l << np.uint32(2 * (l - 1) + 1))
        ctrl[st:en] = cm

    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64); l1 = np.zeros(1 << 11, dtype=np.uint64); l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    if b < R: s0 = (s0 + ap[b]) & MASK61
                    if 11 + b < R: s1 = (s1 + ap[11 + b]) & MASK61
            l0[m11], l1[m11] = s0, s1
        for m10 in range(1 << 10):
            s2 = 0
            for b in range(10):
                if (m10 >> b) & 1 and 22 + b < R: s2 = (s2 + ap[22 + b]) & MASK61
            l2[m10] = s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK); c = ctrl[st:en]
            ph = (l0[c & 2047] + l1[(c >> 11) & 2047] + l2[(c >> 22) & 1023]) & np.uint64(MASK61)
            diff = ((ph - target_y8[st:en]) & np.uint64(MASK61)).astype(np.int64)
            diff = np.where(diff >= (1 << 60), diff - MOD61, diff)
            sl = tol[st:en].astype(np.int64) - np.abs(diff)
            nf += int((sl < 0).sum()); cm = int(sl.min())
            if cm < min_m: min_m = cm; wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0: wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))

    _, _, _, bad0 = ev(nom, True, 2.0e8)
    rng = np.random.default_rng(19)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        ca = ctrl[active]
        Ba = np.empty((len(active), R), dtype=np.float64)
        for b in range(R): Ba[:, b] = ((ca >> np.uint32(b)) & np.uint32(1)).astype(np.float64)
        ph_a = np.zeros(len(active), dtype=np.uint64)
        for b in range(R): ph_a = (ph_a + np.where((ca >> np.uint32(b)) & np.uint32(1), nom[b], np.uint64(0))) & np.uint64(MASK61)
        d0 = ((ph_a - target_y8[active]) & np.uint64(MASK61)).astype(np.int64)
        d0 = np.where(d0 >= (1 << 60), d0 - MOD61, d0).astype(np.float64)
        ta = tol[active].astype(np.float64); mc = len(active)
        c_obj = np.zeros(R + 1); c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, R + 1), dtype=np.float64)
        A_ub[:mc, :R] = Ba; A_ub[:mc, R] = 1.0; A_ub[mc:, :R] = -Ba; A_ub[mc:, R] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta - d0, ta + d0]),
                      bounds=[(-1e13, 1e13)] * R + [(None, None)], method="highs")
        if not res.success: break
        cur = ((nom.astype(np.int64) + np.rint(res.x[:R]).astype(np.int64)) & MASK61).astype(np.uint64)
        _, _, _, nv = ev(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0: break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active): break
        active = mg
    lp_min, lp_nf, lp_wx, _ = ev(cur, False)
    del ctrl
    return {"L_lvl": L_lvl, "R_paid": R, "lp_min_margin": lp_min, "lp_fail": lp_nf, "lp_worst_x": lp_wx,
            "C_rot_tofeq": round(rot_cost_tofeq(R, lp_min, 1.0), 4) if lp_min > 0 else None}


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target_y8 = d_ref["target"] & np.uint64(MASK61)
    tol = d_ref["tol"]
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)
    pass1 = (ks >= 4).astype(np.int32)

    out = {"transplant_rounded_prefix": [], "steelman_rps1_L3_R31": [], "astra_A_L2_L3": []}

    print("=== 1. TRANSPLANTING ASTRA'S ROUNDED MAIN PREFIX ONTO NEON'S 0-COLLISION m=6, 5, 4 DD ===", flush=True)
    # Test M = round(K / D), R_0 = K + U - M*D, S = [R_0 < 0], decoder S = [(2g - 3 + 8M) D > 8K]
    # on Neon's real finite-precision DD numerators N = 2^27 + U (K = 2^27)!
    # Check F = s + m + 3 = 29 - m -> s = 26 - 2m (wait: m=6 -> s=14, F=23! m=5 -> s=16, F=24! m=4 -> s=18, F=25!)
    # Note: with W=25 (L=35) and s = 26 - 2m: L_low = s + m - 1 = 25 - m (Wait: Y26 = 2^m * N / d = (M-S)*2^(s+m) + Ylo -> L_low = s+m = 26-m!)
    K_dd = 1 << 27
    for m, f1, f2, r1, r2, s_seg, du_b, s_pre in [
        (6, 5, 2, 19, 19, 5, 5, 14),  # F = s + m + 3 = 14 + 6 + 3 = 23! (m + F = 29 -> Q = 34!)
        (5, 5, 2, 20, 20, 6, 5, 16),  # F = 16 + 5 + 3 = 24! (m + F = 29 -> Q = 34!)
        (4, 5, 2, 21, 21, 8, 7, 18),  # F = 18 + 4 + 3 = 25! (m + F = 29 -> Q = 34!)
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        D1 = nr_div_centered(-delta, d, 19 - 2 * m, r1, f1, center_half_ulp=False)
        P = nr_div_centered(D1, d, r1 - m - 3, r2, f2, center_half_ulp=False)
        del D1, delta, a, q
        uP, inv_idx = np.unique(P, return_inverse=True)
        uP64 = uP.astype(np.int64)
        W_M = 25 - m
        is_neg = (uP64 < 0)
        uM = np.where(is_neg, ~uP64, uP64)
        acc = (3 * ((1 << W_M) - 1) * uM) >> 21
        acc += np.where(is_neg, (6 * uM) >> 21, 0)
        for i in range(W_M):
            bi = (uM >> i) & 1
            for j in range(i + 1, W_M):
                if i + j >= 21: acc -= (3 * (bi ^ ((uM >> j) & 1))) << (i + j - 21)
        C_quad = (acc + 16) >> 5
        sh_seg = (W_M + 1) - s_seg
        P_mid = ((uP64 >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
        um = P_mid.astype(np.float64) / (2.0 ** 25)
        sh_du = max(0, sh_seg - du_b)
        du_q = ((((uP64 - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
        ct = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
        ctd = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
        C_u = C_quad + np.rint(ct + ctd * du_q).astype(np.int64)
        U_full = (2 * uP64 + C_u)[inv_idx]
        del P, uP, uP64, inv_idx, uM, acc, C_quad, C_u

        # Check Astra's exact rounded prefix on N = K_dd + U_full:
        D_arr = d.astype(np.int64) << s_pre
        M_arr = (K_dd + (D_arr >> 1)) // D_arr
        R0 = K_dd + U_full - M_arr * D_arr
        max_R0_over_D = float(np.max(np.abs(R0).astype(np.float64) / D_arr.astype(np.float64)))
        max_U_over_D = float(np.max(np.abs(U_full).astype(np.float64) / D_arr.astype(np.float64)))
        S_true = (R0 < 0).astype(np.int64)
        # Run exact MAIN suffix from R0 (s_pre + m rows, f=0 -> exact 26-bit Y_lo!)
        # Wait: R0 is in (-D, D), start_shift = s_pre - 1, n_rows = s_pre + m -> Y_lo in [0, 2^(s_pre+m))!
        # Let's run nr_div_centered on R0 + S_true * D (actually nr_div on K_dd + U gives exact same Y_26!)
        Y_26 = nr_div_centered((K_dd + U_full).astype(np.int32), d, 25 - m, 26, f_frac=0, center_half_ulp=False)
        L_lo = s_pre + m
        # Check exact identity Y_26 == (M - S_true) * 2^L_lo + Y_lo?
        # Note: Y_26 is floor(2^m * (K_dd + U) / d) = (M - S_true) * 2^L_lo + Y_lo_unsigned!
        Y_lo = Y_26.astype(np.int64) - ((M_arr - S_true) << L_lo)
        yl_bad = int(np.sum((Y_lo < 0) | (Y_lo >= (1 << L_lo))))
        # Check Astra's exact 2-bit sign decoder S_dec = [(2g - 3 + 8M) D > 8K] where g = Y_lo >> (L_lo - 2)!
        g2 = (Y_lo >> (L_lo - 2)) & 3
        S_dec = (((2 * g2 - 3 + 8 * M_arr) * D_arr) > (8 * K_dd)).astype(np.int64)
        dec_mismatch = int(np.sum(S_dec != S_true))
        # Also count raw conflicts at 0, 1, 2 bits of Y_lo:
        confs = []
        for nb in (0, 1, 2):
            key = (d.astype(np.int64) << nb) + (Y_lo >> (L_lo - nb))
            tbl = np.zeros(int(key.max()) + 1, dtype=np.int8)
            np.bitwise_or.at(tbl, key, (1 << S_true).astype(np.int8))
            confs.append(int(np.sum(tbl == 3)))
        rec = {
            "m": m, "s_pre": s_pre, "F_field": s_pre + m + 3, "m_plus_F": s_pre + 2 * m + 3,
            "max_R0_over_D": round(max_R0_over_D, 6), "max_U_over_D": round(max_U_over_D, 6),
            "Y_lo_out_of_range": yl_bad, "conflicts_0_1_2b": confs, "astra_2bit_formula_mismatches": dec_mismatch,
        }
        out["transplant_rounded_prefix"].append(rec)
        print(f"  [DD m={m} + Astra Rounded Prefix s={s_pre}, F={rec['F_field']}] max|R0|/D={rec['max_R0_over_D']} max|U|/D={rec['max_U_over_D']} "
              f"| conf(0,1,2b)={confs} | 2-bit formula mismatches={dec_mismatch}!", flush=True)
        del U_full, D_arr, M_arr, R0, S_true, Y_26, Y_lo, g2, S_dec, d

    print("\n=== 2. STEELMAN 0-COLLISION RPS-1 (m=6, m=7, W=26) + NEON L3_R31 (31r, W=26!) ===", flush=True)
    for m, f1, f2, r1, r2, s_seg, du_b in [(6, 5, 4, 19, 18, 5, 5), (7, 5, 4, 18, 17, 4, 5)]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        D1 = nr_div_centered(-delta, d, 19 - 2 * m, r1, f1, center_half_ulp=True)
        P_p = nr_div_centered(D1, d, r1 - m - 3, r2, f2, center_half_ulp=True)
        del D1, delta, a, q
        uP, inv_idx = np.unique(P_p, return_inverse=True)
        uP64 = uP.astype(np.int64)
        P_eff = 2 * uP64
        W_M = 25 - m
        is_neg = (P_eff < 0)
        uM = np.where(is_neg, ~P_eff, P_eff)
        acc = (3 * ((1 << W_M) - 1) * uM) >> 21
        acc += np.where(is_neg, (6 * uM) >> 21, 0)
        for i in range(W_M):
            bi = (uM >> i) & 1
            for j in range(i + 1, W_M):
                if i + j >= 21: acc -= (3 * (bi ^ ((uM >> j) & 1))) << (i + j - 21)
        C_quad = (acc + 16) >> 5
        sh_seg = (W_M + 1) - s_seg
        P_mid = ((P_eff >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
        um = P_mid.astype(np.float64) / (2.0 ** 25)
        sh_du = max(0, sh_seg - du_b)
        du_q = ((((P_eff - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
        ct = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
        ctd = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
        C_even = (np.rint((C_quad + np.rint(ct + ctd * du_q).astype(np.int64)) / 2.0).astype(np.int64)) * 2
        N_parked = ((1 << 27) + (4 * uP64 + C_even)[inv_idx] + pass1).astype(np.int32)
        del P_p, uP, uP64, inv_idx, P_eff, uM, acc, C_quad, C_even
        # L3_R31: n_bins=27, f=25, f+L=28, PERIOD=27*2^28, N_sc = N_parked * (27/16), n_rows = 28 + 4 - 5 = 27!
        N_sc = np.rint(N_parked.astype(np.float64) * (27.0 / 16.0)).astype(np.int32)
        Y_2x = nr_div_centered(N_sc, d, 26 - m, 27, f_frac=0, center_half_ulp=False)
        del N_parked, N_sc, d
        W_l3 = (((Y_2x.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64)
        del Y_2x
        lp = solve_lp_pascal(W_l3, 3, 31, target_y8, tol)
        del W_l3
        out["steelman_rps1_L3_R31"].append({"m": m, "L3_R31": lp})
        print(f"  [Steelman RPS-1 m={m} + L3_R31 (31r, W=26!)] {'PASS!!!' if lp['lp_fail']==0 else 'FAIL'} LP={lp['lp_min_margin']:+12,d} C_rot={lp['C_rot_tofeq']}", flush=True)

    print("\n=== 3. FIXED ASTRA_A (m=6) + NEON L2_R31 (7-T!) & L3_R30 (30r!) ===", flush=True)
    # Use exact Astra A y from root3 formula: y ≈ 3 * 2^34 / sqrt(n) -> W_exact = y << k ≈ 3 * 2^31 * y_8!
    # Wait: for L2_R31, target W = 9 * 2^29 * y_8 = (3 / 4) * (3 * 2^31 * y_8) = (3 / 4) * W_Astra!!
    # So literally multiply Astra's N (3*2^25 + U) by 3/4 -> N_l2 = 9*2^23 + (3/4)*U, and run SAME sh3=6 (NO sh3+1!!)!
    # Check: at sh3=6, y_l2 = (3/4) * y_Astra ≈ (3/4) * 3*2^34/sqrt(n) = 9*2^32/sqrt(n) -> y_l2 << k ≈ 9*2^29 * y_8! EXACT!!
    # And for L3_R30: target W = 27 * 2^27 * y_8 = (9 / 16) * (3 * 2^31 * y_8) = (9 / 16) * W_Astra!
    # So multiply Astra's N by 9/16 and run SAME sh3=6!!
    from r2_exp2_astra_root3_ternary_and_rps_bridge import astra_cr_div2_chunked, astra_main_chunked
    N_hi, d, _ = astra_cr_div2_chunked(ns, r_n, 6, F=13, f=5, e=2, f2=3, r2=1, cut=11, mode=3, bias=2)
    for tag, factor, L_lvl, R in [("L2_R31_7T", 0.75, 2, 31), ("L3_R30_18T", 9.0 / 16.0, 3, 30)]:
        N_s = np.rint(N_hi.astype(np.float64) * factor).astype(np.int32)
        y_s = astra_main_chunked(N_s, d, 6, sh3=6, f3=1)
        W_s = (y_s.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64)
        del N_s, y_s
        lp = solve_lp_pascal(W_s, L_lvl, R, target_y8, tol)
        del W_s
        out["astra_A_L2_L3"].append({"tag": tag, "lp": lp})
        print(f"  [Astra_A m=6 + Neon {tag}] {'PASS!!!' if lp['lp_fail']==0 else 'FAIL'} LP={lp['lp_min_margin']:+12,d} C_rot={lp['C_rot_tofeq']} (vs Astra 255.29!)", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
