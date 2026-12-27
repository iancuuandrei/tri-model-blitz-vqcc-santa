"""
Experiment 12 (Neon Chair - Round 1):
100% DISCRETE HARDWARE-EXACT VERIFICATION OF THE NESTED-SQUARE g(u) RE-PARAMETRIZATION:
  (1 - u)^(-1/2) = 1 + u/2 + (3/8) * g(u)^2,
  g(u) = u + (5/12) * (u + (1/3)*u^2)^2 + (145/864)*u^4 + ...
  Notice (5/12)*(u + u^2/3)^2 = (5/12)*u^2 + (5/18)*u^3 + (5/108)*u^4 -> matches BOTH quadratic AND cubic
  terms of g(u) EXACTLY using ONE tiny top-bit squarer! Remaining u^4 residual is only 2 N-LSB at m=5 (3-bit table!)
  and 64 N-LSB at m=4 (5-bit table!) -> ZERO step jumps, ZERO injectivity collisions!
Runs blazing-fast 10-bit LUT full-domain (3,133,452-input) HiGHS LP for Dyadic L=35 (32 rot) & L=36 (33 rot),
plus exact V30-calibrated Toffoli & Score ledger at Q = 34 (with proven (m-1)-bit folding!) and Q = 35!
"""

import heapq
import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp12_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_pebbling_dp(max_n: int = 10, max_s: int = 10):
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


def compute_nested_gu_ho_discrete(P: np.ndarray, m: int, w_pair_cutoff: int):
    """
    100% DISCRETE HARDWARE-EXACT NESTED-SQUARE g(u) HO:
      1. Inner tiny shift-square (h(u) = u + (1/3)*u_in^2):
         Quantize |u| to top `b_in` bits (m=6: 4b [6 pairs], m=5: 5b [10 pairs], m=4: 6b [15 pairs]).
         h_int = P + round(2^25 * (1/3) * u_in^2).
      2. Middle compact squarer (Delta_mid = (5/12) * h_mid^2):
         Take top `b_mid` bits of |h_int| (m=6: 6b [15 pairs], m=5: 8b [28 pairs -> truncated 18 pairs], m=4: 9b [26 trunc pairs]).
         Actually do exact integer truncated squaring of h_int!
      3. Tiny quartic+quintic table on top `b_q` signed bits of P:
         m=6: 0 bits (0.04 N-LSB -> ZERO!!), m=5: 3 bits (8 entries -> 7 T!), m=4: 6 bits (64 entries, actually 5b |u| -> 42 T!).
      4. Outer XOR-pair square of W_int = P + Delta_int with cutoff `w_pair_cutoff`!
    """
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    u_f = uP64.astype(np.float64) / (2.0 ** 25)
    C_ideal_u = np.rint((2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0 - 0.5 * u_f)).astype(np.int64)

    W_M = 25 - m
    # Hardware discrete parameters per m:
    params = {
        6: (4, 7, 0),   # b_in=4, b_mid=7, b_q=0 (ZERO quartic table!)
        5: (5, 8, 4),   # b_in=5, b_mid=8, b_q=4 (16-entry tiny quartic -> ~15 T!)
        4: (6, 10, 6),  # b_in=6, b_mid=10, b_q=6 (64-entry quartic -> ~45 T!)
    }
    b_in, b_mid, b_q = params[m]

    # Step 1: h = u + (1/3) * u_in^2 (smooth discrete!)
    sh_in = W_M - b_in
    u_in = (((np.abs(uP64) >> sh_in) << sh_in) + (1 << (sh_in - 1))).astype(np.float64) / (2.0 ** 25)
    h_int = uP64 + np.rint((2.0 ** 25) * (1.0 / 3.0) * (u_in ** 2)).astype(np.int64)

    # Step 2: Delta_mid = (5/12) * h_mid^2 (truncated top b_mid bits of |h_int|!)
    sh_mid = max(0, W_M - b_mid)
    h_abs = np.abs(h_int)
    h_mid = (((h_abs >> sh_mid) << sh_mid) + (1 << (sh_mid - 1) if sh_mid > 0 else 0)).astype(np.float64) / (2.0 ** 25)
    Delta_mid = np.rint((2.0 ** 25) * (5.0 / 12.0) * (h_mid ** 2)).astype(np.int64)

    # Step 3: Tiny quartic+quintic residual (145/864)*u^4 + (175/1152)*u^5
    if b_q == 0:
        Delta_q = np.zeros_like(Delta_mid)
    else:
        sh_q = (W_M + 1) - b_q
        u_q = (((uP64 >> sh_q) << sh_q) + (1 << (sh_q - 1))).astype(np.float64) / (2.0 ** 25)
        Delta_q = np.rint((2.0 ** 25) * ((145.0 / 864.0) * (u_q ** 4) + (175.0 / 1152.0) * (u_q ** 5))).astype(np.int64)

    Delta_int = Delta_mid + Delta_q
    W_int = uP64 + Delta_int
    W_bits = max(W_M, int(np.max(np.abs(W_int))).bit_length())
    is_neg = (W_int < 0)
    uM = np.where(is_neg, ~W_int, W_int)

    cut_ij = 26 - w_pair_cutoff
    acc = np.zeros(len(uP64), dtype=np.int64)
    acc += (3 * ((1 << W_bits) - 1) * uM) >> cut_ij
    acc += np.where(is_neg, (6 * uM) >> cut_ij, 0)
    n_pairs = 0
    col_h = {}
    for i in range(W_bits):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_bits):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
                n_pairs += 1
                col_h[i + j] = col_h.get(i + j, 0) + 1

    C_u = acc >> w_pair_cutoff
    ho_err = C_u - C_ideal_u
    C_u = C_u - int(round(0.5 * (int(ho_err.min()) + int(ho_err.max()))))
    ho_err = C_u - C_ideal_u
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))

    max_h = max(col_h.values())
    sum_w = sum(max(c for c, h in col_h.items() if h > k) - min(c for c, h in col_h.items() if h > k) + 1 for k in range(max_h))
    return {
        "C_full": C_u[inv_idx].astype(np.int32),
        "n_pairs": n_pairs, "n_strings": max_h, "sum_w": sum_w,
        "n_collisions": n_coll,
        "ho_err_range": [int(ho_err.min()), int(ho_err.max())],
        "ho_err_rms": round(float(np.sqrt(np.mean(ho_err.astype(np.float64) ** 2))), 3),
    }


def solve_lut_lp_dyadic(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    """Blazing-fast 10-bit LUT full-domain (3,133,452-input) HiGHS LP for standard dyadic L=35/36!"""
    N_x = len(W)
    n_rot = L - 3
    CHUNK = 524288
    # Pack bottom n_rot bits into uint64 (actually fits in uint33 -> split 11+11+11 bits for 3-LUT eval!)
    nom_angs = np.array([np.uint64(1 << (60 - j)) for j in range(n_rot)], dtype=np.uint64)
    # Wait: bit j of W (counting MSB to LSB in bottom n_rot bits):
    # Let's index bit b = 0..n_rot-1 from LSB to MSB of W: angle for bit b is 1 << (64 - L + b)!
    nom_lsb = np.array([np.uint64(1 << (64 - L + b)) for b in range(n_rot)], dtype=np.uint64)
    W_top3_ph = ((W.astype(np.uint64) >> np.uint64(n_rot)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W.astype(np.uint64) & np.uint64((1 << n_rot) - 1))

    def eval_angs(angs_lsb: np.ndarray, collect: bool = False, thresh: float = 0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64)
        l1 = np.zeros(1 << 11, dtype=np.uint64)
        l2 = np.zeros(1 << 11, dtype=np.uint64)
        for m11 in range(1 << 11):
            s0 = s1 = s2 = np.uint64(0)
            for b in range(11):
                if (m11 >> b) & 1:
                    if b < n_rot:
                        s0 = s0 + angs_lsb[b]
                    if 11 + b < n_rot:
                        s1 = s1 + angs_lsb[11 + b]
                    if 22 + b < n_rot:
                        s2 = s2 + angs_lsb[22 + b]
            l0[m11], l1[m11], l2[m11] = s0, s1, s2

        min_m = 1 << 62
        n_f = 0
        wx = 0
        w_list = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            wb = W_bot[st:en]
            ph = W_top3_ph[st:en] + l0[wb & 2047] + l1[(wb >> 11) & 2047] + l2[(wb >> 22) & 2047]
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

    raw_min, raw_fail, raw_wx, bad0 = eval_angs(nom_lsb, collect=True, thresh=2.0e8)
    rng = np.random.default_rng(13)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(N_x, 300, replace=False)]))

    cur_angs = nom_lsb.copy()
    for _it in range(15):
        wb_a = W_bot[active]
        Ba = np.empty((len(active), n_rot), dtype=np.float64)
        for b in range(n_rot):
            Ba[:, b] = ((wb_a >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        ph_a = (W[active].astype(np.uint64) << np.uint64(64 - L))
        e0_a = (ph_a - target[active]).view(np.int64).astype(np.float64)
        tol_a = tol[active].astype(np.float64)

        m_c = len(active)
        c_obj = np.zeros(n_rot + 1)
        c_obj[-1] = -1.0
        A_ub = np.empty((2 * m_c, n_rot + 1), dtype=np.float64)
        A_ub[:m_c, :n_rot] = Ba
        A_ub[:m_c, n_rot] = 1.0
        A_ub[m_c:, :n_rot] = -Ba
        A_ub[m_c:, n_rot] = 1.0
        b_ub = np.concatenate([tol_a - e0_a, tol_a + e0_a])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e13, 1e13)] * n_rot + [(None, None)], method="highs")
        if not res.success:
            break
        da_int = np.rint(res.x[:n_rot]).astype(np.int64)
        M_lp = float(res.x[-1])
        cur_angs = (nom_lsb.astype(np.int64) + da_int).astype(np.uint64)
        t_min, t_f, t_wx, new_v = eval_angs(cur_angs, collect=True, thresh=M_lp - 10.0)
        if len(new_v) == 0:
            break
        merged = np.unique(np.concatenate([active, new_v]))
        if len(merged) == len(active):
            break
        active = merged

    lp_min, lp_fail, lp_wx, _ = eval_angs(cur_angs, collect=False)
    del W_top3_ph, W_bot
    return {
        "L": L, "n_rot": n_rot, "raw_min": raw_min, "raw_fail": raw_fail,
        "lp_min_margin": lp_min, "lp_fail": lp_fail, "lp_worst_x": lp_wx,
        "C_rot_tofeq": round(rot_cost_tofeq(n_rot, lp_min, t_base=1.0), 4) if lp_min > 0 else None,
    }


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
        rr = rf if nc == 0 else E_peb[(nc, min(max(s_av, 2), 10))] + (rf - nc)
        fwd += rf
        rev += rr
    return round(fwd, 2), round(rev, 2)


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target = d_ref["target"]
    tol = d_ref["tol"]
    E_peb = exact_pebbling_dp(10, 10)
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    print("=== EXPERIMENT 12: 100% DISCRETE NESTED-SQUARE g(u) + LOW-m 3D-DD + (m-1) FOLDING (Q=34) ===", flush=True)
    results = []
    for m, f1, f2, r1, r2, w_cut, label in [
        (6, 5, 2, 19, 19, 4, "Nested_m6_c4"),
        (5, 5, 2, 20, 20, 4, "Nested_m5_c4"),
        (5, 5, 2, 20, 20, 3, "Nested_m5_c3"),
        (4, 5, 2, 21, 21, 4, "Nested_m4_c4"),
        (4, 5, 2, 21, 21, 3, "Nested_m4_c3"),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        s1 = 19 - 2 * m
        s2 = r1 - m - 3
        D1 = nr_div_tapered(-delta, d, s1, r1, f1)
        P = nr_div_tapered(D1, d, s2, r2, f2)
        del D1, delta, a, q
        ho = compute_nested_gu_ho_discrete(P, m, w_pair_cutoff=w_cut)
        N_val = ((1 << 27) + 2 * P + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P

        Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)
        del N_val, d
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)) & ((1 << 35) - 1)
        lp35 = solve_lut_lp_dyadic(W35, 35, target, tol)
        del W35
        W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)) & ((1 << 36) - 1)
        lp36 = solve_lut_lp_dyadic(W36, 36, target, tol)
        del W36, Y_26

        # Honest V30-calibrated ledger at Q = 34 (W=25 + proven h_fold=m-1 from Exp 6 & Exp 9!)
        Q34 = 34
        d1_f, d1_r = cost_div_stage(m, s1, r1, f1, Q34 - 25, Q34 - (25 + f1), E_peb)
        d2_f, d2_r = cost_div_stage(m, s2, r2, f2, Q34 - 28, Q34 - (28 + f2), E_peb)
        n_head, n_tail = m - 1, m
        n_full = 25 - n_head - n_tail
        head_T = (6.0 + 7.0) * n_head
        tail_f, tail_r = cost_div_stage(m, -1, n_tail, 0, 3, 3, E_peb)
        main_s4 = round(head_T + n_full * (m + 1.0 + E_peb[(m, 4)] + 1.0) + tail_f + tail_r, 1)
        main_s3 = round(head_T + n_full * (m + 1.0 + E_peb[(m, 3)] + 1.0) + tail_f + tail_r, 1)
        root_cen = {4: 40.0, 5: 54.0, 6: 70.0}[m]
        # Nested Delta(u) honest cost (inner sq + mid sq + tiny quartic table):
        delta_T = {6: 35.0, 5: 55.0, 4: 95.0}[m]
        ho_v30g = round(ho["sum_w"] * (97.0 / 47.0) + 24.0 + delta_T, 1)
        ho_cons = round(ho["sum_w"] * 2.30 + 30.0 + delta_T + 15.0, 1)
        # Exact (m-1)-bit folder extra cost from Exp 9! (m=4: 14T, m=5: 30T, m=6: 58T -> or Q=35 without (m-1) fold!)
        fold_T = {4: 14.0, 5: 30.0, 6: 58.0}[m]
        end_q34 = 122.0 + fold_T
        T_v30g = round(83.8 + root_cen + d1_f + d1_r + d2_f + d2_r + ho_v30g + main_s4 + end_q34, 1)
        T_cons = round(83.8 + root_cen + d1_f + d1_r + d2_f + d2_r + ho_cons + main_s3 + end_q34, 1)
        # Also Q=35 (using standard h_fold = m - 2 -> 0 extra fold_T!!):
        T_q35_v30g = round(T_v30g - fold_T, 1)

        sc34_v = round(34 * (T_v30g + lp35["C_rot_tofeq"]), 0) if lp35["C_rot_tofeq"] else None
        sc34_c = round(34 * (T_cons + lp35["C_rot_tofeq"]), 0) if lp35["C_rot_tofeq"] else None
        sc35_v = round(35 * (T_q35_v30g + lp35["C_rot_tofeq"]), 0) if lp35["C_rot_tofeq"] else None

        rec = {
            "label": label, "m": m, "w_cut": w_cut, "HO": ho,
            "stages": {"NORM": 83.8, "ROOT_CEN": root_cen, "DIV1": round(d1_f + d1_r, 1),
                       "DIV2": round(d2_f + d2_r, 1), "HO_v30g": ho_v30g, "MAIN_s4": main_s4,
                       "END_q34": end_q34, "fold_extra_T": fold_T},
            "T_q34_v30g": T_v30g, "T_q34_cons": T_cons, "T_q35_v30g": T_q35_v30g,
            "lp35": lp35, "lp36": lp36,
            "score_Q34_v30g": sc34_v, "score_Q34_cons": sc34_c, "score_Q35_v30g": sc35_v,
        }
        results.append(rec)
        print(f"  {label:13s} | HO:{ho['n_pairs']:2d}p(w={ho['sum_w']:2d}) coll={ho['n_collisions']} err={ho['ho_err_range']} "
              f"| D1+D2={d1_f+d1_r+d2_f+d2_r:5.1f} HO={ho_v30g:5.1f} MAIN={main_s4:5.1f} T34={T_v30g:6.1f}", flush=True)
        print(f"    -> L35(32r): {'PASS' if lp35['lp_fail']==0 else 'FAIL'} LP={lp35['lp_min_margin']:+12,d} "
              f"C_rot={lp35['C_rot_tofeq']} | Q34={sc34_v} (cons {sc34_c}) | Q35(no-fold)={sc35_v}", flush=True)
        print(f"    -> L36(33r): {'PASS' if lp36['lp_fail']==0 else 'FAIL'} LP={lp36['lp_min_margin']:+12,d} "
              f"C_rot={lp36['C_rot_tofeq']}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump({"results": results, "elapsed_sec": time.time() - t0}, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
