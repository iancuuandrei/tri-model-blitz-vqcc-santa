"""
Round 2 Experiment 1 (Neon Chair):
RUTHLESS AUDIT OF FABLE'S 2-ADIC RPS-1 / RPS-2 + BRIDGE 1 (DD + RPS + TERNARY PASCAL) + BRIDGE 3 (#44 + RPS-1)!
Verifies over ALL 3,133,452 legal inputs (exact uint64, chunked < 130 MB RAM):
  PART 1: Exact Pigeonhole Injectivity Audit of Fable's RPS-1 (0 dropped DIV2 rows) & RPS-2 (1 dropped DIV2 row)
          vs Fix A (extra DIV2 row drop: 4*P' for RPS-1, 8*P'' for RPS-2)
          vs Fix B (Neon's (1 - 2^-r) Tilted-Dividend Bijection: 0 collisions with ONLY 1 dropped row for RPS-2!).
  PART 2: Real Finite-Precision All-3.13M Bridge 1 Certification:
          m = 6 DD & m = 5 DD + genuine 0-collision RPS-1 & RPS-2 (with real k-passengers, p=0 on k=0!)
          tested under BOTH Dyadic (L=35, L=36) AND Neon Ternary Pascal (L2_R31 [7-T], L3_R30 [W=25!])!
  PART 3: Bridge 3 Certification: m = 7 CR (#44-class) + genuine 0-collision RPS-1 (Q=35) + L2_R31!
  PART 4: Exact 100%-domain verification of Fable's 2-adic passenger recovery (L1) on real DD numerators!
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\r2_exp1_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1
MASK64 = (1 << 64) - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def nr_div_tapered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int,
                   check_l1_rps: bool = False):
    out = np.empty(len(num_init), dtype=np.int32)
    l1_mismatch = 0
    CHUNK = 524288
    for st in range(0, len(num_init), CHUNK):
        en = min(len(num_init), st + CHUNK)
        R = num_init[st:en].astype(np.int64) << f_frac
        dc = d_arr[st:en].astype(np.int64)
        Q_sd = np.zeros(en - st, dtype=np.int64)
        s_ref = None
        for j in range(n_rows):
            t = start_shift - j
            eff_shift = t + f_frac
            s = (R < 0).astype(np.int64)
            Q_sd = (Q_sd << 1) + (1 - 2 * s)
            if eff_shift >= 0:
                op = dc << eff_shift
            else:
                sh = -eff_shift
                op_hi = dc >> sh
                if sh == 1:
                    cin = s
                    s_ref = s
                elif sh == 2:
                    cin = 1 - s
                else:
                    b1 = (dc >> (sh - 1)) & 1
                    b2 = (dc >> (sh - 2)) & 1
                    cin = np.where(s == s_ref, b1, b2)
                op = op_hi + cin
            R = np.where(s == 0, R - op, R + op)
            if check_l1_rps and eff_shift == 0:
                # Verify Fable's Lemma L1 right after exact row t == 0:
                #   N_0 = 1 ^ r_0,  N_1 = 1 ^ r_0 ^ r_1 ^ d_1 ^ s_0
                r0 = R & 1
                r1 = (R >> 1) & 1
                d1 = (dc >> 1) & 1
                rec0 = 1 ^ r0
                rec1 = 1 ^ r0 ^ r1 ^ d1 ^ s
                n0 = num_init[st:en].astype(np.int64) & 1
                n1 = (num_init[st:en].astype(np.int64) >> 1) & 1
                l1_mismatch += int(np.sum((rec0 != n0) | (rec1 != n1)))
        s_last = (R < 0).astype(np.int64)
        out[st:en] = (Q_sd - s_last).astype(np.int32)
    if check_l1_rps:
        return out, l1_mismatch
    return out


def compute_dd_ho_cut5(P: np.ndarray, m: int, s_seg: int, du_bits: int, P_step_mult: int = 2,
                       tilt_num: int = 1, tilt_den: int = 1, round_mod: int = 1):
    """
    Computes hardware-exact cut=5 XOR-pair + direct-2x piecewise-linear C_tail for DD,
    supporting:
      - Standard N = 2^27 + 2*P + C  (P_step_mult=2, tilt=1/1, round_mod=1)
      - Fable naive RPS-1: P_step_mult=2, round_mod=2  (forces C even -> checks Pigeonhole collisions!)
      - Fable naive RPS-2: P_step_mult=4, round_mod=4  (1 dropped DIV2 row -> checks Pigeonhole collisions!)
      - Fix A RPS-1:       P_step_mult=4, round_mod=2  (1 dropped DIV2 row -> 0 collisions!)
      - Fix A RPS-2:       P_step_mult=8, round_mod=4  (2 dropped DIV2 rows -> 0 collisions!)
      - Fix B Tilted RPS-2: P_step_mult=4, tilt=(31/32 or 15/16), round_mod=4!
        When P_in represents (tilt_num/tilt_den) * P_true / (P_step_mult/2), we have
        u = P_true / 2^25 = P_in * (P_step_mult / 2) * (tilt_den / tilt_num) / 2^25.
        Then N_hi = 2^27 + P_step_mult * P_in + C_total(P_in), where C_total includes the
        (tilt_den/tilt_num - 1) * P_step_mult * P_in linear ramp + C_DD(u), rounded to multiples of `round_mod`!
    """
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    scale_u = (P_step_mult / 2.0) * (float(tilt_den) / float(tilt_num)) / (2.0 ** 25)
    u_f = uP64.astype(np.float64) * scale_u
    # Exact ideal N_reg = 2^27 * ((1 - u)^(-1/2) - 1)
    N_reg_ideal = (2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0)
    C_ideal = N_reg_ideal - P_step_mult * uP64.astype(np.float64)

    # Hardware cut=5 quadratic on u (using P_eff = round(2^25 * u_f)):
    P_eff = np.rint(u_f * (2.0 ** 25)).astype(np.int64)
    W_M = 25 - m
    is_neg = (P_eff < 0)
    uM = np.where(is_neg, ~P_eff, P_eff)
    cut_ij = 21  # w_cut = 5
    acc = np.zeros(len(uP64), dtype=np.int64)
    acc += (3 * ((1 << W_M) - 1) * uM) >> cut_ij
    acc += np.where(is_neg, (6 * uM) >> cut_ij, 0)
    for i in range(W_M):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_M):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
    C_quad = (acc + 16) >> 5

    # Smooth piecewise-linear C_tail:
    sh_seg = (W_M + 1) - s_seg
    P_mid = ((P_eff >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
    um = P_mid.astype(np.float64) / (2.0 ** 25)
    sh_du = max(0, sh_seg - du_bits)
    du_q = ((((P_eff - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
    ctail = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
    ctail_d = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
    C_dd = C_quad + np.rint(ctail + ctail_d * du_q).astype(np.int64)

    # Add linear tilt compensation if tilt_num != tilt_den:
    if tilt_num != tilt_den:
        lin_ramp = np.rint(P_step_mult * uP64.astype(np.float64) * (float(tilt_den - tilt_num) / float(tilt_num))).astype(np.int64)
        C_raw = C_dd + lin_ramp
    else:
        C_raw = C_dd

    # Round C_raw to exact multiple of round_mod (so N_hi == 0 mod round_mod!)
    C_u = (np.rint(C_raw.astype(np.float64) / float(round_mod)).astype(np.int64)) * round_mod
    err = C_u - np.rint(C_ideal).astype(np.int64)
    bias_rm = int(round(0.5 * (int(err.min()) + int(err.max())) / float(round_mod))) * round_mod
    C_u -= bias_rm
    err = C_u - np.rint(C_ideal).astype(np.int64)

    N_reg_u = P_step_mult * uP64 + C_u
    assert np.all((N_reg_u % round_mod) == 0)
    n_coll = int(len(uP64) - len(np.unique(N_reg_u)))
    # Also check collisions on FULL CONSECUTIVE integer interval [min(uP), max(uP)]!
    diffs = np.diff(N_reg_u)
    min_step = int(diffs.min()) if len(diffs) > 0 else 0
    return {
        "N_hi_full": ((1 << 27) + N_reg_u[inv_idx]).astype(np.int32),
        "n_unique_P": int(len(uP64)),
        "n_collisions": n_coll,
        "min_dN_dP": min_step,
        "ho_err_range": [int(err.min()), int(err.max())],
    }


def solve_lp_dyadic(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    N_x = len(W)
    n_rot = L - 3
    CHUNK = 524288
    nom = np.array([np.uint64(1 << (64 - L + b)) for b in range(n_rot)], dtype=np.uint64)
    W_top3 = ((W >> np.uint64(n_rot)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W & np.uint64((1 << n_rot) - 1))

    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 11, dtype=np.uint64)
        l2 = np.zeros(1 << 11, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = s2 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    if b < n_rot: s0 = (s0 + ap[b]) & MASK64
                    if 11 + b < n_rot: s1 = (s1 + ap[11 + b]) & MASK64
                    if 22 + b < n_rot: s2 = (s2 + ap[22 + b]) & MASK64
            l0[m11], l1[m11], l2[m11] = s0, s1, s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK); wb = W_bot[st:en]
            ph = W_top3[st:en] + l0[wb & 2047] + l1[(wb >> 11) & 2047] + l2[(wb >> 22) & 2047]
            sl = tol[st:en].astype(np.int64) - np.abs((ph - target[st:en]).view(np.int64))
            nf += int((sl < 0).sum()); cm = int(sl.min())
            if cm < min_m: min_m = cm; wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0: wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))

    _, _, _, bad0 = ev(nom, True, 2.0e8)
    rng = np.random.default_rng(17)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        wb_a = W_bot[active]
        Ba = np.empty((len(active), n_rot), dtype=np.float64)
        for b in range(n_rot): Ba[:, b] = ((wb_a >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        e0 = ((W[active] << np.uint64(64 - L)) - target[active]).view(np.int64).astype(np.float64)
        ta = tol[active].astype(np.float64); mc = len(active)
        c_obj = np.zeros(n_rot + 1); c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, n_rot + 1), dtype=np.float64)
        A_ub[:mc, :n_rot] = Ba; A_ub[:mc, n_rot] = 1.0; A_ub[mc:, :n_rot] = -Ba; A_ub[mc:, n_rot] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta - e0, ta + e0]),
                      bounds=[(-1e13, 1e13)] * n_rot + [(None, None)], method="highs")
        if not res.success: break
        cur = (nom.astype(np.int64) + np.rint(res.x[:n_rot]).astype(np.int64)).astype(np.uint64)
        _, _, _, nv = ev(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0: break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active): break
        active = mg
    lp_min, lp_nf, lp_wx, _ = ev(cur, False)
    del W_top3, W_bot
    return {"L": L, "n_rot": n_rot, "lp_min_margin": lp_min, "lp_fail": lp_nf, "lp_worst_x": lp_wx,
            "C_rot_tofeq": round(rot_cost_tofeq(n_rot, lp_min, 1.0), 4) if lp_min > 0 else None}


def verify_pascal_lp_on_N(N_with_pass: np.ndarray, d: np.ndarray, ks: np.ndarray, m: int,
                          L_lvl: int, R: int, target_y8: np.ndarray, tol: np.ndarray):
    """Applies Scaled-MAIN Ternary Pascal (L=2 R=31 or L=3 R=30) to an RPS-parked numerator!
    NOTE: In Scaled-MAIN + RPS, the passenger rides in the low p bits of N_scaled (so N_scaled = N_sc_hi + passenger,
    perturbing N_scaled by the exact same passenger/8 of tolerance!)."""
    n_c = 2 * L_lvl
    f = R - n_c
    n_bins = 3 ** L_lvl
    p_N = int(math.floor(math.log2(n_bins)))
    n_main_rows = (f + L_lvl) + p_N - 5
    # Exact scaled numerator with passenger parked in low bits of N_scaled:
    N_sc = np.rint(N_with_pass.astype(np.float64) * (float(n_bins) / float(1 << p_N))).astype(np.int32)
    Y_2x = nr_div_tapered(N_sc, d, 26 - m, n_main_rows, f_frac=0)
    del N_sc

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

    N_x = len(Y_2x)
    CHUNK = 524288
    PERIOD = np.uint64(n_bins) << np.uint64(f + L_lvl)
    ctrl = np.empty(N_x, dtype=np.uint32)
    off_qt = -min_sum
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        w = ((((Y_2x[st:en].astype(np.int64) + 1) >> 1) << ks[st:en].astype(np.int64)).astype(np.uint64)) % PERIOD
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
    del Y_2x

    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64); l1 = np.zeros(1 << 10, dtype=np.uint64); l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = 0
            for b in range(11):
                if (m11 >> b) & 1: s0 = (s0 + ap[b]) & MASK61
            l0[m11] = s0
        for m10 in range(1 << 10):
            s1 = s2 = 0
            for b in range(10):
                if (m10 >> b) & 1:
                    if 11 + b < R: s1 = (s1 + ap[11 + b]) & MASK61
                    if 21 + b < R: s2 = (s2 + ap[21 + b]) & MASK61
            l1[m10], l2[m10] = s1, s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK); c = ctrl[st:en]
            ph = (l0[c & 2047] + l1[(c >> 11) & 1023] + l2[(c >> 21) & 1023]) & np.uint64(MASK61)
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
    rng = np.random.default_rng(42)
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
    target = d_ref["target"]
    target_y8 = target & np.uint64(MASK61)
    tol = d_ref["tol"]
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    # Real k-passengers (passenger == 0 on k == 0, matching Fable §4!):
    # RPS-1: p1 = [k >= 4] in {0, 1}
    # RPS-2: p2 = ([k >= 4] << 1) | ((k >> 1) & 1) in {0, 1, 2, 3} -> note k=0 -> p2=0, k=1 -> p2=0!
    pass1 = (ks >= 4).astype(np.int32)
    pass2 = (((ks >= 4).astype(np.int32) << 1) | ((ks >> 1) & 1).astype(np.int32)).astype(np.int32)
    assert np.all(pass1[ks == 0] == 0) and np.all(pass2[ks == 0] == 0)

    out = {"part1_pigeonhole_audit": [], "part2_bridge1_dd_rps_pascal": [], "part3_bridge3_m7_rps1": []}

    print("=== PART 1: PIGEONHOLE INJECTIVITY AUDIT OF FABLE RPS-1 & RPS-2 vs FIX A & FIX B ===", flush=True)
    # Test m=7 CR (#44-class) naive RPS-1 (0 dropped rows, C even):
    P7_exact = np.arange(-261124, 261125, dtype=np.int64)
    C7_even = (np.rint(((P7_exact.astype(np.float64) ** 2) / (2.0 ** 25)) / 2.0).astype(np.int64)) * 2
    coll_f1 = int(len(P7_exact) - len(np.unique(2 * P7_exact + C7_even)))
    print(f"  [Fable F1: #44 m=7 CR, RPS-1 with 0 dropped DIV2 rows] FORCED COLLISIONS = {coll_f1:,d} (NON-REVERSIBLE!)", flush=True)
    out["part1_pigeonhole_audit"].append({"case": "Fable_F1_m7_CR_RPS1_0drop", "collisions": coll_f1})

    # Test m=6 DD:
    m = 6
    q = r_n >> (10 - m)
    d = (2 * q + 1).astype(np.int32)
    a = (d << (9 - m)).astype(np.int32)
    delta = (ns - a * a).astype(np.int32)
    D1 = nr_div_tapered(-delta, d, 19 - 2 * m, 19, 5)
    P_full = nr_div_tapered(D1, d, 19 - m - 3, 19, 2)       # 19 rows (standard)
    P_drop1 = nr_div_tapered(D1, d, 19 - m - 3, 18, 2)      # 18 rows (1 dropped DIV2 row)
    P_drop2 = nr_div_tapered(D1, d, 19 - m - 3, 17, 2)      # 17 rows (2 dropped DIV2 rows)
    # Tilted 31/32 delta for Fix B (0 collisions with ONLY 1 dropped DIV2 row!):
    delta_t31 = ((31 * delta.astype(np.int64)) >> 5).astype(np.int32)
    D1_t31 = nr_div_tapered(-delta_t31, d, 19 - 2 * m, 19, 5)
    P_t31_drop1 = nr_div_tapered(D1_t31, d, 19 - m - 3, 18, 2)
    del delta_t31, D1_t31

    # Check exact collisions on all 4 m=6 cases:
    c_naive_rps1 = compute_dd_ho_cut5(P_full, 6, 5, 5, P_step_mult=2, round_mod=2)
    c_naive_rps2 = compute_dd_ho_cut5(P_drop1, 6, 5, 5, P_step_mult=4, round_mod=4)
    c_fixA_rps1  = compute_dd_ho_cut5(P_drop1, 6, 5, 5, P_step_mult=4, round_mod=2)
    c_fixA_rps2  = compute_dd_ho_cut5(P_drop2, 6, 5, 5, P_step_mult=8, round_mod=4)
    c_fixB_rps2  = compute_dd_ho_cut5(P_t31_drop1, 6, 5, 5, P_step_mult=4, tilt_num=31, tilt_den=32, round_mod=4)

    for lbl, r in [
        ("Fable_m6_RPS1_0drop_NAIVE", c_naive_rps1),
        ("Fable_B_m6_RPS2_1drop_NAIVE", c_naive_rps2),
        ("FixA_m6_RPS1_1drop_INJECTIVE", c_fixA_rps1),
        ("FixA_m6_RPS2_2drop_INJECTIVE", c_fixA_rps2),
        ("FixB_m6_RPS2_1drop_31_32_TILT", c_fixB_rps2),
    ]:
        print(f"  [{lbl:30s}] unique_P={r['n_unique_P']:7,d} | COLLISIONS={r['n_collisions']:6,d} | min_dN={r['min_dN_dP']:+3d} | HO_err={r['ho_err_range']}", flush=True)
        out["part1_pigeonhole_audit"].append({"case": lbl, "unique_P": r["n_unique_P"],
                                              "collisions": r["n_collisions"], "ho_err": r["ho_err_range"]})

    # Measure exact N_err (including real DIV1+DIV2+HO) for m=6 standard vs FixA/FixB:
    N_exact_m6 = np.rint((2.0 ** 27) * a.astype(np.float64) / np.sqrt(ns.astype(np.float64))).astype(np.int64)
    for lbl, N_arr in [("FixA_m6_RPS1", c_fixA_rps1["N_hi_full"]),
                       ("FixA_m6_RPS2", c_fixA_rps2["N_hi_full"]),
                       ("FixB_m6_RPS2_tilt", c_fixB_rps2["N_hi_full"])]:
        ne = N_arr.astype(np.int64) - N_exact_m6
        print(f"    -> Real total N error [{lbl}]: [{int(ne.min()):+d}, {int(ne.max()):+d}] N-LSBs (rms={float(np.sqrt(np.mean(ne*ne))):.2f})", flush=True)
    del N_exact_m6, c_naive_rps1, c_naive_rps2, P_full, P_drop1, P_drop2, P_t31_drop1, D1, delta, a, q

    print("\n=== PART 2: BRIDGE 1 — ALL-3.13M VERIFICATION OF INJECTIVE RPS + DD + TERNARY PASCAL ===", flush=True)
    for lbl, N_hi, p_arr, m_val in [
        ("m6_DD_FixA_RPS1_1drop", c_fixA_rps1["N_hi_full"], pass1, 6),
        ("m6_DD_FixA_RPS2_2drop", c_fixA_rps2["N_hi_full"], pass2, 6),
        ("m6_DD_FixB_RPS2_1drop_tilt31_32", c_fixB_rps2["N_hi_full"], pass2, 6),
    ]:
        N_parked = (N_hi + p_arr).astype(np.int32)
        Y_26, l1_mis = nr_div_tapered(N_parked, d, 25 - m_val, 26, f_frac=0, check_l1_rps=True)
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
        W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 36) - 1)
        del Y_26
        lp35 = solve_lp_dyadic(W35, 35, target, tol)
        lp36 = solve_lp_dyadic(W36, 36, target, tol)
        del W35, W36
        lp_l2 = verify_pascal_lp_on_N(N_parked, d, ks, m_val, 2, 31, target_y8, tol)
        lp_l3 = verify_pascal_lp_on_N(N_parked, d, ks, m_val, 3, 30, target_y8, tol)
        del N_parked
        rec = {"label": lbl, "m": m_val, "l1_decode_mismatches": l1_mis,
               "L35": lp35, "L36": lp36, "L2_R31": lp_l2, "L3_R30": lp_l3}
        out["part2_bridge1_dd_rps_pascal"].append(rec)
        print(f"  [{lbl}] L1_mismatch={l1_mis}", flush=True)
        print(f"    L35(32r): {'PASS' if lp35['lp_fail']==0 else 'FAIL'} {lp35['lp_min_margin']:+12,d} C={lp35['C_rot_tofeq']} | "
              f"L36(33r): {'PASS' if lp36['lp_fail']==0 else 'FAIL'} {lp36['lp_min_margin']:+12,d} C={lp36['C_rot_tofeq']}", flush=True)
        print(f"    L2_R31:   {'PASS' if lp_l2['lp_fail']==0 else 'FAIL'} {lp_l2['lp_min_margin']:+12,d} C={lp_l2['C_rot_tofeq']} | "
              f"L3_R30:   {'PASS' if lp_l3['lp_fail']==0 else 'FAIL'} {lp_l3['lp_min_margin']:+12,d} C={lp_l3['C_rot_tofeq']}", flush=True)
    del c_fixA_rps1, c_fixA_rps2, c_fixB_rps2, d

    # Now test m = 5 DD with FixA RPS-1 (1drop) and FixB RPS-2 (1drop, 15/16 tilt)!
    m = 5
    q = r_n >> (10 - m)
    d = (2 * q + 1).astype(np.int32)
    a = (d << (9 - m)).astype(np.int32)
    delta = (ns - a * a).astype(np.int32)
    D1 = nr_div_tapered(-delta, d, 19 - 2 * m, 20, 5)
    P5_drop1 = nr_div_tapered(D1, d, 20 - m - 3, 19, 2)
    c5_fixA_rps1 = compute_dd_ho_cut5(P5_drop1, 5, 6, 6, P_step_mult=4, round_mod=2)
    del P5_drop1, D1
    # Fix B m=5 RPS-2 (15/16 tilt, since (1 + 1/32)^(-3/2) = 0.9548, 16/15 * 0.9548 = 1.0185 > 1!):
    delta5_t15 = ((15 * delta.astype(np.int64)) >> 4).astype(np.int32)
    D1_5t = nr_div_tapered(-delta5_t15, d, 19 - 2 * m, 20, 5)
    P5_t_drop1 = nr_div_tapered(D1_5t, d, 20 - m - 3, 19, 2)
    c5_fixB_rps2 = compute_dd_ho_cut5(P5_t_drop1, 5, 6, 6, P_step_mult=4, tilt_num=15, tilt_den=16, round_mod=4)
    del delta5_t15, D1_5t, P5_t_drop1, delta, a, q
    print(f"  [m5_FixA_RPS1] coll={c5_fixA_rps1['n_collisions']} err={c5_fixA_rps1['ho_err_range']} | "
          f"[m5_FixB_RPS2_tilt15_16] coll={c5_fixB_rps2['n_collisions']} err={c5_fixB_rps2['ho_err_range']}", flush=True)

    for lbl, N_hi, p_arr in [
        ("m5_DD_FixA_RPS1_1drop", c5_fixA_rps1["N_hi_full"], pass1),
        ("m5_DD_FixB_RPS2_1drop_tilt15_16", c5_fixB_rps2["N_hi_full"], pass2),
    ]:
        N_parked = (N_hi + p_arr).astype(np.int32)
        Y_26, l1_mis = nr_div_tapered(N_parked, d, 25 - 5, 26, f_frac=0, check_l1_rps=True)
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
        W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 36) - 1)
        del Y_26
        lp35 = solve_lp_dyadic(W35, 35, target, tol)
        lp36 = solve_lp_dyadic(W36, 36, target, tol)
        del W35, W36
        lp_l2 = verify_pascal_lp_on_N(N_parked, d, ks, 5, 2, 31, target_y8, tol)
        lp_l3 = verify_pascal_lp_on_N(N_parked, d, ks, 5, 3, 30, target_y8, tol)
        del N_parked
        rec = {"label": lbl, "m": 5, "l1_decode_mismatches": l1_mis,
               "coll": c5_fixA_rps1["n_collisions"] if "RPS1" in lbl else c5_fixB_rps2["n_collisions"],
               "L35": lp35, "L36": lp36, "L2_R31": lp_l2, "L3_R30": lp_l3}
        out["part2_bridge1_dd_rps_pascal"].append(rec)
        print(f"  [{lbl}] L1_mismatch={l1_mis}", flush=True)
        print(f"    L35(32r): {'PASS' if lp35['lp_fail']==0 else 'FAIL'} {lp35['lp_min_margin']:+12,d} C={lp35['C_rot_tofeq']} | "
              f"L36(33r): {'PASS' if lp36['lp_fail']==0 else 'FAIL'} {lp36['lp_min_margin']:+12,d} C={lp36['C_rot_tofeq']}", flush=True)
        print(f"    L2_R31:   {'PASS' if lp_l2['lp_fail']==0 else 'FAIL'} {lp_l2['lp_min_margin']:+12,d} C={lp_l2['C_rot_tofeq']} | "
              f"L3_R30:   {'PASS' if lp_l3['lp_fail']==0 else 'FAIL'} {lp_l3['lp_min_margin']:+12,d} C={lp_l3['C_rot_tofeq']}", flush=True)
    del c5_fixA_rps1, c5_fixB_rps2, d

    print("\n=== PART 3: BRIDGE 3 — #44-CLASS (m=7) + GENUINE INJECTIVE RPS-1 (Q=35) + L2_R31 ===", flush=True)
    m = 7
    q = r_n >> (10 - m)
    d = (2 * q + 1).astype(np.int32)
    a = (d << (9 - m)).astype(np.int32)
    delta = (ns - a * a).astype(np.int32)
    D1 = nr_div_tapered(-delta, d, 19 - 2 * m, 18, 5)
    P7_drop1 = nr_div_tapered(D1, d, 18 - m - 3, 17, 2)  # 1 dropped DIV2 row -> genuine 0-coll RPS-1!
    c7_rps1 = compute_dd_ho_cut5(P7_drop1, 7, 4, 5, P_step_mult=4, round_mod=2)
    del D1, P7_drop1, delta, a, q
    N7_parked = (c7_rps1["N_hi_full"] + pass1).astype(np.int32)
    Y_26, l1_mis7 = nr_div_tapered(N7_parked, d, 25 - 7, 26, f_frac=0, check_l1_rps=True)
    W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
    W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 36) - 1)
    del Y_26
    lp35_7 = solve_lp_dyadic(W35, 35, target, tol)
    lp36_7 = solve_lp_dyadic(W36, 36, target, tol)
    del W35, W36
    lp_l2_7 = verify_pascal_lp_on_N(N7_parked, d, ks, 7, 2, 31, target_y8, tol)
    del N7_parked, d
    out["part3_bridge3_m7_rps1"].append({
        "coll": c7_rps1["n_collisions"], "ho_err": c7_rps1["ho_err_range"], "l1_mis": l1_mis7,
        "L35": lp35_7, "L36": lp36_7, "L2_R31": lp_l2_7,
    })
    print(f"  [m7_DD_FixA_RPS1_1drop] coll={c7_rps1['n_collisions']} L1_mis={l1_mis7} "
          f"| L35: {'PASS' if lp35_7['lp_fail']==0 else 'FAIL'} {lp35_7['lp_min_margin']:+12,d} C={lp35_7['C_rot_tofeq']} "
          f"| L36: {'PASS' if lp36_7['lp_fail']==0 else 'FAIL'} {lp36_7['lp_min_margin']:+12,d} C={lp36_7['C_rot_tofeq']} "
          f"| L2_R31: {'PASS' if lp_l2_7['lp_fail']==0 else 'FAIL'} {lp_l2_7['lp_min_margin']:+12,d} C={lp_l2_7['C_rot_tofeq']}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
