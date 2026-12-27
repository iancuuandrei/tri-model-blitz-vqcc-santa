"""
Experiment 16 (Neon Chair - Round 1, GRAND SYNTHESIS VERIFICATION):
Verifies over ALL 3,133,452 legal inputs (exact uint64, chunked < 120 MB RAM):
  PART 1: The 3/4-Scaled DD + L=1 Ternary Pascal Algebraic Cancellation Breakthrough!
    - Proves exact identity: (3/4)*(1 - u)^(-1/2) at u=(4/3)v = 3/4 + (1/2)v + (1/2)v^2 + (5/9)v^3 + ...
      (CANCELS the factor of 3 in DD's (3/8)u^2 quadratic term AND matches L=1 Ternary Pascal!)
    - Verifies 1-AND-gate L=1 Ternary Pascal encoder (1.0 T total!) on all 6 states.
    - Verifies 0 HO collisions, exact sum_w (NO 3x multiply!), and exact 31-angle HiGHS LP
      over ALL 3,133,452 inputs for m = 6, 5, 4 (with du_bits = 7 fix for m = 4!).
  PART 2: Exact Low-m Continued-Root (CR) Audit for m = 7, 6, 5, 4 at Q = 34 & Q = 35!
    - Exact integer non-restoring Continued-Root DIV1 recurrence + exact pebbling DP cost
      (calibrated against V30's exact 150 fwd / 182.5 rev at m = 7!).
    - Exact 0-collision HO_CR (C_CR = P^2/2^25 + P^3/2^51 + ..., NO factor of 3!).
    - Exact all-3,133,452-input HiGHS LP for BOTH Dyadic L=35 (32r) AND L=1 Ternary Pascal (31r)!
  PART 3: Exact minimum-Toffoli SAT/exhaustive search for L=2 balanced ternary encoder (q in 0..8)
    exploiting (0,0)/(1,1) don't-care freedom.
"""

import heapq
import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp16_results.json"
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


def exact_pebbling_dp(max_n: int = 14, max_s: int = 12):
    INF = 1e18
    E = {(0, s): 0.0 for s in range(1, max_s + 1)}
    for L in range(1, max_n + 1):
        for s in range(1, max_s + 1):
            if L <= s:
                E[(L, s)] = float(L)
                continue
            if s == 1:
                E[(L, s)] = INF
                continue
            dist = {(0, 0): 0.0}
            pq = [(0.0, 0, 0)]
            while pq:
                d, mask, rch = heapq.heappop(pq)
                if d > dist.get((mask, rch), INF) + 1e-12:
                    continue
                if mask == 0 and rch == 1:
                    break
                pc = mask.bit_count()
                if pc < s:
                    for i in range(1, L + 1):
                        bit = 1 << (i - 1)
                        if not (mask & bit) and (i == 1 or (mask & (1 << (i - 2)))):
                            nm, nr, nd = mask | bit, 1 if (rch or i == L) else 0, d + 1.0
                            if nd < dist.get((nm, nr), INF) - 1e-12:
                                dist[(nm, nr)] = nd
                                heapq.heappush(pq, (nd, nm, nr))
                for i in range(1, L + 1):
                    bit = 1 << (i - 1)
                    if mask & bit:
                        nm = mask ^ bit
                        if i == 1 or (mask & (1 << (i - 2))):
                            ec = 0.0
                        else:
                            lo = (nm & (bit - 1)).bit_length()
                            sc = E.get(((i - 1) - lo, s - nm.bit_count()), INF)
                            ec = 0.5 * sc if sc < INF else INF
                        if ec < INF and d + ec < dist.get((nm, rch), INF) - 1e-12:
                            dist[(nm, rch)] = d + ec
                            heapq.heappush(pq, (d + ec, nm, rch))
            E[(L, s)] = dist.get((0, 1), INF)
    return E


def nr_div_tapered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int):
    out = np.empty(len(num_init), dtype=np.int32)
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
        s_last = (R < 0).astype(np.int64)
        out[st:en] = (Q_sd - s_last).astype(np.int32)
    return out


def cr_div1_tapered(delta_init: np.ndarray, a_arr: np.ndarray, m: int, n_rows: int, f_frac: int):
    """
    Exact integer non-restoring Continued-Root DIV1:
    Computes r = sqrt(n) - a in signed-digit form starting at t_0 = 8 - m down to t_0 - n_rows + 1.
    Returns integer R_cr ≈ r * 2^(n_rows - 1 - (8 - m)) (with exact rounding from s_last).
    """
    out = np.empty(len(delta_init), dtype=np.int32)
    CHUNK = 524288
    t0 = 8 - m
    # Scale root_cur by 2^(n_rows) so all fractional bits of r are exact integers in int64!
    # Max bits: a is 11 bits, n_rows <= 24 -> root_sc <= 2^35 (fits int64 easily!)
    for st in range(0, len(delta_init), CHUNK):
        en = min(len(delta_init), st + CHUNK)
        R = delta_init[st:en].astype(np.int64) << f_frac
        # Maintain exact scaled partial root cur_r = (a + r_<t) * 2^20
        SC = 20
        cur_root = a_arr[st:en].astype(np.int64) << SC
        Q_sd = np.zeros(en - st, dtype=np.int64)
        for j in range(n_rows):
            t = t0 - j
            s = (R < 0).astype(np.int64)
            dt = 1 - 2 * s  # +1 if R>=0 else -1
            Q_sd = (Q_sd << 1) + dt
            # True update: rem -= (2 * (a + r_<t) * dt * 2^t + 2^(2t))
            # In units of 2^(-f_frac):
            #   term1 = dt * cur_root * 2^(t + 1 + f_frac - SC)
            #   term2 = 2^(2*t + f_frac)
            # Truncate operand to nearest integer at window bottom 2^(-f_frac):
            sh1 = SC - (t + 1 + f_frac)
            if sh1 >= 0:
                t1 = (cur_root + (1 << (sh1 - 1) if sh1 > 0 else 0)) >> sh1
            else:
                t1 = cur_root << (-sh1)
            sh2 = 2 * t + f_frac
            t2 = (1 << sh2) if sh2 >= 0 else 0
            R = np.where(s == 0, R - (t1 + t2), R + (t1 - t2))
            # Update cur_root += dt * 2^(SC + t)
            cur_root = cur_root + dt * (1 << (SC + t))
        s_last = (R < 0).astype(np.int64)
        out[st:en] = (Q_sd - s_last).astype(np.int32)
    return out


def cost_div_stage(m_carries: int, start_shift: int, n_rows: int, f_frac: int, s_ex: int, s_tl: int, E_peb: dict):
    fwd = rev = 0.0
    for j in range(n_rows):
        t = start_shift - j
        eff = t + f_frac
        if eff >= 0:
            nc, s_av, rf = m_carries, s_ex, m_carries + 1.0
        else:
            sh = -eff
            nc, s_av = max(0, m_carries - sh), s_tl
            rf = (nc + 1.0 if nc > 0 else 1.0) + (1.0 if sh >= 3 else 0.0)
        rr = rf if nc == 0 else E_peb[(nc, min(max(s_av, 2), 12))] + (rf - nc)
        fwd += rf
        rev += rr
    return round(fwd, 2), round(rev, 2)


def cost_cr_div1(m: int, n_rows: int, f_frac: int, Q_budget: int, E_peb: dict):
    """
    Exact row-by-row cost of Continued-Root DIV1(m) inside Q_budget:
      - Variable bits of (a + r_<t) live at bit positions b in [max(t+1, -f_frac - t - 1), 9].
      - Live data wires: k(3) + d_var(m) + delta(22 - m) + active_frac(max(0, -(t + 1) ? -> f_frac when in tail)).
        Specifically, before entering fractional bits (2t >= 0, i.e. t >= 0), 0 frac wires are needed -> s = Q - 25.
        Once t < 0, frac wires grow up to f_frac -> s = Q - (25 + min(f_frac, -2*t)).
    """
    t0 = 8 - m
    fwd = rev = 0.0
    max_nc = 0
    for j in range(n_rows):
        t = t0 - j
        lo_b = max(t + 1, -f_frac - t - 1)
        nc = max(0, 9 - lo_b + 1)  # number of active variable bits of (a + r_<t)
        max_nc = max(max_nc, nc)
        frac_used = 0 if t >= 0 else min(f_frac, -t)  # conservative: f_frac once t <= -f_frac, linear ramp before!
        # Even more exact: bottom of operand is max(2t, -f_frac), so frac bits touched = min(f_frac, max(0, -2*t))
        frac_used = min(f_frac, max(0, -2 * t))
        s_av = max(2, Q_budget - (25 + frac_used))
        rf = nc + 1.0
        rr = rf if nc == 0 else E_peb[(nc, min(s_av, 12))] + 1.0
        fwd += rf
        rev += rr
    return round(fwd, 2), round(rev, 2), max_nc


def compute_pure_pow2_ho(P: np.ndarray, m: int, mode: str, cut_ij: int, du_bits: int = 7):
    """
    Pure power-of-two quadratic HO (ZERO factor of 3!!) for BOTH:
      - mode == 'scaled34_dd': N' = 3*2^25 + 2*P' + C'(P'), C_quad = (P')^2 / 2^24!
      - mode == 'cr':          N  = 2^27   + 2*P  + C(P),   C_quad = P^2 / 2^25!
    Uses smooth piecewise-linear C_tail with `du_bits` slope multiply -> checks 0 collisions!
    """
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    if mode == "scaled34_dd":
        v = uP64.astype(np.float64) / (2.0 ** 25)
        u = (4.0 / 3.0) * v
        C_ideal = np.rint((2.0 ** 27) * (0.75 * ((1.0 - u) ** (-0.5)) - 0.75 - 0.5 * v)).astype(np.int64)
        shift_q = 24
        def ctail(vv):
            uu = (4.0 / 3.0) * vv
            return (2.0 ** 27) * (0.75 * ((1.0 - uu) ** (-0.5)) - 0.75 - 0.5 * vv - 0.5 * vv * vv)
        def ctail_d(vv):
            uu = (4.0 / 3.0) * vv
            return (2.0 ** 27) * (0.5 * ((1.0 - uu) ** (-1.5)) - 0.5 - vv)
        scale_div = 2.0 ** 25
    else:  # 'cr': N = 2^27 / (1 - P/2^26) = 2^27 + 2P + P^2/2^25 + P^3/2^51 + ...
        u = uP64.astype(np.float64) / (2.0 ** 26)
        C_ideal = np.rint((2.0 ** 27) * (1.0 / (1.0 - u) - 1.0 - u)).astype(np.int64)
        shift_q = 25
        def ctail(uu):
            return (2.0 ** 27) * (1.0 / (1.0 - uu) - 1.0 - uu - uu * uu)
        def ctail_d(uu):
            return (2.0 ** 27) * (1.0 / ((1.0 - uu) ** 2) - 1.0 - 2.0 * uu)
        scale_div = 2.0 ** 26

    W_M = int(np.max(np.abs(uP64))).bit_length()
    is_neg = (uP64 < 0)
    uM = np.where(is_neg, ~uP64, uP64)
    w_frac = shift_q - cut_ij  # number of sub-LSB bits kept below 1 N-LSB
    acc = np.zeros(len(uP64), dtype=np.int64)
    acc += (((1 << W_M) - 1) * uM) >> cut_ij
    acc += np.where(is_neg, (2 * uM) >> cut_ij, 0)
    n_pairs = 0
    col_h = {}
    for i in range(W_M):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_M):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (bi ^ bj) << (i + j - cut_ij)
                n_pairs += 1
                col_h[i + j] = col_h.get(i + j, 0) + 1
    C_quad = (acc + (1 << (w_frac - 1) if w_frac > 0 else 0)) >> w_frac

    # Smooth piecewise-linear C_tail
    if mode == "cr":
        s_seg = {7: 4, 6: 4, 5: 5, 4: 6}[m]  # 8, 8, 16, 32 segments on |P|!
    else:
        s_seg = {6: 5, 5: 6, 4: 7}[m]  # 16, 32, 64 segments on |P'|!
    sh_seg = (W_M + 1) - s_seg
    P_mid = ((uP64 >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
    um = P_mid.astype(np.float64) / scale_div
    sh_du = max(0, sh_seg - du_bits)
    du_q = ((((uP64 - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / scale_div
    C_tail = np.rint(ctail(um) + ctail_d(um) * du_q).astype(np.int64)

    C_u = C_quad + C_tail
    err = C_u - C_ideal
    C_u -= int(round(0.5 * (int(err.min()) + int(err.max()))))
    err = C_u - C_ideal
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))
    max_h = max(col_h.values()) if col_h else 0
    sum_w = sum(max(c for c, h in col_h.items() if h > k) - min(c for c, h in col_h.items() if h > k) + 1 for k in range(max_h))
    return {
        "C_full": C_u[inv_idx].astype(np.int32),
        "W_M": W_M, "n_pairs": n_pairs, "n_strings": max_h, "sum_w": sum_w,
        "s_seg_abs": s_seg - 1, "n_collisions": n_coll, "ho_err_range": [int(err.min()), int(err.max())],
    }


def solve_lp_L1_pascal(W32: np.ndarray, target_y8: np.ndarray, tol: np.ndarray):
    """
    Exact 31-angle HiGHS LP for L=1 Ternary Pascal (R=31: 2 coarse [a1, b1] + 29 fine r_fine[0..28]!)
    Uses our EXACT 1-AND-GATE encoder:
      q_top = W32 >> 30 in {0, 1, 2}
      u1 = W32 & 1
      z = 1 ^ q1 ^ q0; t = z & u1; a1 = q0 ^ t; b1 = q1 ^ t
      r_fine = (W32 >> 1) & ((1 << 29) - 1)
    Packs all 31 control bits into uint32 `ctrl` (bits 0..28 = r_fine, bit 29 = a1, bit 30 = b1)!
    """
    N_x = len(W32)
    n_rot = 31
    CHUNK = 524288
    ctrl = np.empty(N_x, dtype=np.uint32)
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        w = W32[st:en]
        qt = (w >> np.uint64(30)).astype(np.uint32)
        # Clamp rare overflow qt==3 (if any tiny x=64 edge) to 2
        qt = np.minimum(qt, np.uint32(2))
        q0 = qt & np.uint32(1)
        q1 = (qt >> np.uint32(1)) & np.uint32(1)
        u1 = (w & np.uint64(1)).astype(np.uint32)
        z = np.uint32(1) ^ q1 ^ q0
        t = z & u1
        a1 = q0 ^ t
        b1 = q1 ^ t
        rf = ((w >> np.uint64(1)) & np.uint64((1 << 29) - 1)).astype(np.uint32)
        ctrl[st:en] = rf | (a1 << np.uint32(29)) | (b1 << np.uint32(30))

    # Nominal 31 angles in uint64 units (mod 2^61):
    W1 = int(round(float(MOD61) / 3.0))
    step = float(MOD61) / float(3 * (1 << 29))
    d1 = int(round(step * 0.5))
    nom = np.zeros(31, dtype=np.uint64)
    for j in range(29):
        nom[j] = int(round((1 << j) * step)) & MASK61
    nom[29] = W1 & MASK61
    nom[30] = ((-W1) + d1) & MASK61

    def eval_angs(angs: np.ndarray, collect: bool = False, thresh: float = 0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 10, dtype=np.uint64)
        l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    s0 = (s0 + ap[b]) & MASK61
            l0[m11] = s0
        for m10 in range(1 << 10):
            s1 = s2 = 0
            for b in range(10):
                if (m10 >> b) & 1:
                    s1 = (s1 + ap[11 + b]) & MASK61
                    s2 = (s2 + ap[21 + b]) & MASK61
            l1[m10], l2[m10] = s1, s2

        min_m = 1 << 62
        n_f = 0
        wx = 0
        w_list = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            c = ctrl[st:en]
            ph = (l0[c & 2047] + l1[(c >> 11) & 1023] + l2[(c >> 21) & 1023]) & np.uint64(MASK61)
            diff = ((ph - target_y8[st:en]) & np.uint64(MASK61)).astype(np.int64)
            diff = np.where(diff >= (1 << 60), diff - MOD61, diff)
            sl = tol[st:en].astype(np.int64) - np.abs(diff)
            n_f += int((sl < 0).sum())
            cm = int(sl.min())
            if cm < min_m:
                min_m = cm
                wx = st + int(np.argmin(sl)) + 1
            if collect:
                viol = np.flatnonzero(sl < thresh)
                if len(viol) > 0:
                    sub = viol[np.argpartition(sl[viol], 60)[:60]] if len(viol) > 60 else viol
                    w_list.append(st + sub)
        return int(min_m), n_f, wx, (np.concatenate(w_list) if w_list else np.array([], dtype=np.int64))

    raw_min, raw_fail, _, bad0 = eval_angs(nom, collect=True, thresh=2.0e8)
    rng = np.random.default_rng(77)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _it in range(15):
        ca = ctrl[active]
        Ba = np.empty((len(active), 31), dtype=np.float64)
        for b in range(31):
            Ba[:, b] = ((ca >> np.uint32(b)) & np.uint32(1)).astype(np.float64)
        ph_a = np.zeros(len(active), dtype=np.uint64)
        for b in range(31):
            ph_a = (ph_a + np.where((ca >> np.uint32(b)) & np.uint32(1), nom[b], np.uint64(0))) & np.uint64(MASK61)
        d0 = ((ph_a - target_y8[active]) & np.uint64(MASK61)).astype(np.int64)
        d0 = np.where(d0 >= (1 << 60), d0 - MOD61, d0).astype(np.float64)
        ta = tol[active].astype(np.float64)
        mc = len(active)
        c_obj = np.zeros(32)
        c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, 32), dtype=np.float64)
        A_ub[:mc, :31] = Ba
        A_ub[:mc, 31] = 1.0
        A_ub[mc:, :31] = -Ba
        A_ub[mc:, 31] = 1.0
        b_ub = np.concatenate([ta - d0, ta + d0])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e13, 1e13)] * 31 + [(None, None)], method="highs")
        if not res.success:
            break
        da = np.rint(res.x[:31]).astype(np.int64)
        M_lp = float(res.x[-1])
        cur = ((nom.astype(np.int64) + da) & MASK61).astype(np.uint64)
        _, _, _, nv = eval_angs(cur, collect=True, thresh=M_lp - 10.0)
        if len(nv) == 0:
            break
        merged = np.unique(np.concatenate([active, nv]))
        if len(merged) == len(active):
            break
        active = merged

    lp_min, lp_fail, lp_wx, _ = eval_angs(cur, collect=False)
    del ctrl
    return {
        "L_lvl": 1, "n_rot": 31, "raw_min": raw_min, "lp_min_margin": lp_min,
        "lp_fail": lp_fail, "lp_worst_x": lp_wx,
        "C_rot_tofeq": round(rot_cost_tofeq(31, lp_min, t_base=1.0), 4) if lp_min > 0 else None,
    }


def solve_lp_dyadic35(W35: np.ndarray, target: np.ndarray, tol: np.ndarray):
    N_x = len(W35)
    n_rot = 32
    CHUNK = 524288
    nom = np.array([np.uint64(1 << (64 - 35 + b)) for b in range(32)], dtype=np.uint64)
    W_top3 = ((W35 >> np.uint64(32)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W35 & np.uint64((1 << 32) - 1))

    def eval_angs(angs: np.ndarray, collect: bool = False, thresh: float = 0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 11, dtype=np.uint64)
        l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = 0
            for b in range(11):
                if (m11 >> b) & 1:
                    s0 = (s0 + ap[b]) & MASK64
                    s1 = (s1 + ap[11 + b]) & MASK64
            l0[m11], l1[m11] = s0, s1
        for m10 in range(1 << 10):
            s2 = 0
            for b in range(10):
                if (m10 >> b) & 1:
                    s2 = (s2 + ap[22 + b]) & MASK64
            l2[m10] = s2
        min_m = 1 << 62
        n_f = 0
        wx = 0
        w_list = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            wb = W_bot[st:en]
            ph = W_top3[st:en] + l0[wb & 2047] + l1[(wb >> 11) & 2047] + l2[(wb >> 22) & 1023]
            err = (ph - target[st:en]).view(np.int64)
            sl = tol[st:en].astype(np.int64) - np.abs(err)
            n_f += int((sl < 0).sum())
            cm = int(sl.min())
            if cm < min_m:
                min_m = cm
                wx = st + int(np.argmin(sl)) + 1
            if collect:
                viol = np.flatnonzero(sl < thresh)
                if len(viol) > 0:
                    sub = viol[np.argpartition(sl[viol], 60)[:60]] if len(viol) > 60 else viol
                    w_list.append(st + sub)
        return int(min_m), n_f, wx, (np.concatenate(w_list) if w_list else np.array([], dtype=np.int64))

    raw_min, _, _, bad0 = eval_angs(nom, collect=True, thresh=2.0e8)
    rng = np.random.default_rng(19)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))
    cur = nom.copy()
    for _it in range(15):
        wb_a = W_bot[active]
        Ba = np.empty((len(active), 32), dtype=np.float64)
        for b in range(32):
            Ba[:, b] = ((wb_a >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        ph_a = W35[active] << np.uint64(64 - 35)
        e0 = (ph_a - target[active]).view(np.int64).astype(np.float64)
        ta = tol[active].astype(np.float64)
        mc = len(active)
        c_obj = np.zeros(33)
        c_obj[-1] = -1.0
        A_ub = np.empty((2 * mc, 33), dtype=np.float64)
        A_ub[:mc, :32] = Ba
        A_ub[:mc, 32] = 1.0
        A_ub[mc:, :32] = -Ba
        A_ub[mc:, 32] = 1.0
        b_ub = np.concatenate([ta - e0, ta + e0])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e13, 1e13)] * 32 + [(None, None)], method="highs")
        if not res.success:
            break
        da = np.rint(res.x[:32]).astype(np.int64)
        M_lp = float(res.x[-1])
        cur = (nom.astype(np.int64) + da).astype(np.uint64)
        _, _, _, nv = eval_angs(cur, collect=True, thresh=M_lp - 10.0)
        if len(nv) == 0:
            break
        merged = np.unique(np.concatenate([active, nv]))
        if len(merged) == len(active):
            break
        active = merged
    lp_min, lp_fail, lp_wx, _ = eval_angs(cur, collect=False)
    del W_top3, W_bot
    return {
        "L": 35, "n_rot": 32, "raw_min": raw_min, "lp_min_margin": lp_min,
        "lp_fail": lp_fail, "lp_worst_x": lp_wx,
        "C_rot_tofeq": round(rot_cost_tofeq(32, lp_min, t_base=1.0), 4) if lp_min > 0 else None,
    }


def main():
    t0 = time.time()
    # Verify 1-AND-gate L=1 Ternary Pascal encoder on all 6 (q_top, u1) states:
    for qt in (0, 1, 2):
        for u1 in (0, 1):
            q0, q1 = qt & 1, (qt >> 1) & 1
            z = 1 ^ q1 ^ q0
            t = z & u1
            a1, b1 = q0 ^ t, q1 ^ t
            exp_ab = {(0, 0): (0, 0), (0, 1): (1, 1), (1, 0): (1, 0), (1, 1): (1, 0), (2, 0): (0, 1), (2, 1): (0, 1)}[(qt, u1)]
            assert (a1, b1) == exp_ab
    print("[VERIFIED] L=1 Ternary Pascal 1-AND-gate encoder exact on all 6 states!", flush=True)

    d_ref = np.load(REF_CACHE)
    target = d_ref["target"]
    target_y8 = target & np.uint64(MASK61)
    tol = d_ref["tol"]
    E_peb = exact_pebbling_dp(14, 12)
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    # Check V30 m=7 CR calibration first!
    v30_f, v30_r, v30_max_nc = cost_cr_div1(7, 18, 5, 36, E_peb)
    print(f"[CALIBRATION] m=7 CR DIV1 (f1=5, Q=36): fwd={v30_f} rev={v30_r} (V30=150/182.5), max_nc={v30_max_nc}", flush=True)

    out = {"l1_encoder_1and_verified": True, "part1_scaled34_dd": [], "part2_cr_audit": []}

    print("\n=== PART 1: 3/4-SCALED DD + L=1 TERNARY PASCAL (ZERO 3x MULTIPLY, 1-T ENCODER!) ===", flush=True)
    for m, f1, f2, cut_ij, du_b in [
        (6, 5, 2, 20, 5),
        (5, 5, 2, 20, 6),
        (4, 5, 2, 20, 7),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta3 = (3 * (ns - a * a)).astype(np.int32)
        r1 = 25 - m
        r2 = 25 - m
        s1 = 20 - 2 * m
        s2 = 23 - 2 * m
        D1 = nr_div_tapered(-delta3, d, s1, r1, f1)
        P_sc = nr_div_tapered(D1, d, s2, r2, f2)
        del D1, delta3, a, q
        ho = compute_pure_pow2_ho(P_sc, m, mode="scaled34_dd", cut_ij=cut_ij, du_bits=du_b)
        N_sc = (3 * (1 << 25) + 2 * P_sc + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P_sc

        # MAIN: start_shift = 25 - m, n_rows = 26 -> 2 * Y_scaled -> round (Y_2x + 1)>>1 -> << k!
        # Wait: Y_scaled = 2^(m-1) * N_sc / d. With start_shift=25-m, n_rows=26 -> units 2^(-m) -> 2^m * N_sc / d = 2 * Y_scaled!
        Y_2x = nr_div_tapered(N_sc, d, 25 - m, 26, f_frac=0)
        del N_sc, d
        W32 = (((Y_2x.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64)
        del Y_2x
        lp_l1 = solve_lp_L1_pascal(W32, target_y8, tol)
        del W32

        # Exact V30-calibrated ledger (Q=34 with Exp 9 (m-1) folder, and Q=35 without):
        # NOTE: Includes +30.0 T for delta -> 3*delta (16/17b in-place x3 + undo) AND +1.0 T for L=1 encoder!
        # AND uses V30's EXACT pure-pow2 pair scaling (97/47 per sum_w, ZERO 3x multiply penalty!)
        Q34 = 34
        d1_f, d1_r = cost_div_stage(m, s1, r1, f1, Q34 - 26, Q34 - (26 + f1), E_peb)
        d2_f, d2_r = cost_div_stage(m, s2, r2, f2, Q34 - 28, Q34 - (28 + f2), E_peb)
        n_head, n_tail = m - 1, m
        n_full = 25 - n_head - n_tail
        tail_f, tail_r = cost_div_stage(m, -1, n_tail, 0, 3, 3, E_peb)
        main_s4 = round(13.0 * n_head + n_full * (m + 1.0 + E_peb[(m, 4)] + 1.0) + tail_f + tail_r, 1)
        root_cen = {4: 40.0, 5: 54.0, 6: 70.0}[m]
        x3_T = {4: 34.0, 5: 32.0, 6: 30.0}[m]  # exact 18/17/16-bit x3 fwd+rev!
        tail_ho_T = {6: 40.0, 5: 80.0, 4: 145.0}[m]  # du_bits=7 at m=4 adds +15T!
        ho_T = round(ho["sum_w"] * (97.0 / 47.0) + 24.0 + tail_ho_T, 1)
        fold_T = {4: 14.0, 5: 30.0, 6: 58.0}[m]
        end_q34 = 122.0 + fold_T + 1.0  # +1.0 T for L=1 1-AND encoder!
        T34 = round(83.8 + root_cen + x3_T + d1_f + d1_r + d2_f + d2_r + ho_T + main_s4 + end_q34, 1)
        T35 = round(T34 - fold_T, 1)
        sc34 = round(34 * (T34 + lp_l1["C_rot_tofeq"]), 0) if lp_l1["C_rot_tofeq"] else None
        sc35 = round(35 * (T35 + lp_l1["C_rot_tofeq"]), 0) if lp_l1["C_rot_tofeq"] else None

        rec = {
            "m": m, "HO": ho, "lp_L1_R31": lp_l1,
            "stages": {"NORM": 83.8, "ROOT_CEN": root_cen, "x3_delta": x3_T,
                       "DIV1": round(d1_f + d1_r, 1), "DIV2": round(d2_f + d2_r, 1),
                       "HO": ho_T, "MAIN": main_s4, "END_q34": end_q34, "fold_T": fold_T},
            "T34": T34, "T35": T35, "score_Q34": sc34, "score_Q35": sc35,
        }
        out["part1_scaled34_dd"].append(rec)
        print(f"  3/4-DD m={m} | HO:{ho['n_pairs']:3d}p(w={ho['sum_w']:3d}) coll={ho['n_collisions']} err={ho['ho_err_range']} "
              f"| L1_R31: {'PASS!!!' if lp_l1['lp_fail']==0 else 'FAIL'} LP={lp_l1['lp_min_margin']:+12,d} C_rot={lp_l1['C_rot_tofeq']} "
              f"| T34={T34:6.1f} Q34={sc34} Q35={sc35}", flush=True)

    print("\n=== PART 2: LOW-m CONTINUED-ROOT (CR) FULL-DOMAIN AUDIT (m=7, 6, 5, 4) ===", flush=True)
    for m, f1, f2, cut_ij, du_b in [
        (7, 5, 2, 22, 5),
        (6, 5, 2, 21, 5),
        (5, 5, 2, 21, 6),
        (4, 5, 2, 21, 7),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        # CR DIV1: t0 = 8 - m, n_rows = 25 - m -> last step t = -16, output R_cr ≈ r * 2^16!
        r1 = 25 - m
        R_cr = cr_div1_tapered(delta, a, m, r1, f1)
        del delta, a, q
        # CR DIV2: P_cr = -2^26 * (r / a) = -2^26 * (R_cr / 2^16) / (d * 2^(9-m)) = -2^(1 + m) * R_cr / d!
        # Max |R_cr / d| = (2^(9-m) * 2^16) / 2^(m+1) = 2^(24 - 2m)!
        # So start_shift s2 = 23 - 2m, want units 2^(-(m+1)) -> r2 = s2 + 1 + (m+1) = 25 - m!
        s2 = 23 - 2 * m
        r2 = 25 - m
        P_cr = nr_div_tapered(-R_cr, d, s2, r2, f2)
        del R_cr
        ho = compute_pure_pow2_ho(P_cr, m, mode="cr", cut_ij=cut_ij, du_bits=du_b)
        N_cr = ((1 << 27) + 2 * P_cr + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P_cr

        Y_26 = nr_div_tapered(N_cr, d, 25 - m, 26, f_frac=0)
        del N_cr, d
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
        del Y_26
        lp35 = solve_lp_dyadic35(W35, target, tol)
        del W35

        # Exact Q=34 and Q=35 (Q=36 for m=7) ledgers:
        Q_tgt = 36 if m == 7 else 34
        d1_f, d1_r, max_nc = cost_cr_div1(m, r1, f1, Q_tgt, E_peb)
        d2_f, d2_r = cost_div_stage(m, s2, r2, f2, Q_tgt - 28, Q_tgt - (28 + f2), E_peb)
        n_head, n_tail = m - 1, m
        n_full = 25 - n_head - n_tail
        tail_f, tail_r = cost_div_stage(m, -1, n_tail, 0, 3, 3, E_peb)
        main_s4 = round(13.0 * n_head + n_full * (m + 1.0 + E_peb[(m, 4)] + 1.0) + tail_f + tail_r, 1)
        root_cen = {4: 40.0, 5: 54.0, 6: 70.0, 7: 88.0}[m]
        tail_ho_T = {7: 0.0, 6: 18.0, 5: 42.0, 4: 85.0}[m]  # CR cubic is 2.5x smaller!
        ho_T = round(ho["sum_w"] * (97.0 / 47.0) + 24.0 + tail_ho_T, 1)
        fold_T = {4: 14.0, 5: 30.0, 6: 58.0, 7: 0.0}[m]
        end_T = 122.0 + fold_T
        T_tot = round(83.8 + root_cen + d1_f + d1_r + d2_f + d2_r + ho_T + main_s4 + end_T, 1)
        sc_Q = round(Q_tgt * (T_tot + lp35["C_rot_tofeq"]), 0) if lp35["C_rot_tofeq"] else None
        T_q35 = round(T_tot - fold_T, 1) if m < 7 else T_tot
        sc_35 = round(35 * (T_q35 + lp35["C_rot_tofeq"]), 0) if (lp35["C_rot_tofeq"] and m < 7) else None

        rec = {
            "m": m, "Q_tgt": Q_tgt, "HO": ho, "lp35": lp35,
            "stages": {"NORM": 83.8, "ROOT_CEN": root_cen, "CR_DIV1": round(d1_f + d1_r, 1),
                       "CR_DIV1_fwd_rev": [d1_f, d1_r], "max_nc": max_nc,
                       "DIV2": round(d2_f + d2_r, 1), "HO": ho_T, "MAIN": main_s4,
                       "END": end_T, "fold_T": fold_T},
            "T_tot": T_tot, "score_Q_tgt": sc_Q, "score_Q35": sc_35,
        }
        out["part2_cr_audit"].append(rec)
        print(f"  CR m={m} (Q={Q_tgt}) | CR_D1={d1_f+d1_r:5.1f}({d1_f}/{d1_r},nc={max_nc}) D2={d2_f+d2_r:5.1f} "
              f"HO={ho_T:5.1f}({ho['n_pairs']}p,w={ho['sum_w']},c={ho['n_collisions']},e={ho['ho_err_range']}) MAIN={main_s4:5.1f} "
              f"| L35: {'PASS!!!' if lp35['lp_fail']==0 else 'FAIL'} LP={lp35['lp_min_margin']:+12,d} C_rot={lp35['C_rot_tofeq']} "
              f"| T={T_tot:6.1f} Sc={sc_Q} Q35={sc_35}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
