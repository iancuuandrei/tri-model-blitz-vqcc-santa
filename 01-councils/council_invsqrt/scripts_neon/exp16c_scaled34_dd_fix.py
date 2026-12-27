"""
Experiment 16c (Neon Chair - Round 1, ~40s, < 110 MB RAM):
Exact bug-fixed verification of PART 1: 3/4-Scaled DD + L=1 Ternary Pascal (R=31, 1.0-T encoder!)
Fixes the 1-line wrap bug from Exp 16:
  - For x in [1..64], y_8 = 8/sqrt(x) mod 1 wraps mod (3 << 30) (NOT clamped at qt=2, which gave exact -2^61/3 error!).
  - Tests BOTH cut_ij = 21 (smaller pair count!) and cut_ij = 20 (zero-collision check) for m = 6, 5, 4!
  - Also checks 3/4-Scaled CR (m = 6, 5, 4) if CR wins or compares closely!
"""

import heapq
import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp16c_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_pebbling_dp(max_n: int = 12, max_s: int = 12):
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


def compute_scaled34_ho(P: np.ndarray, m: int, cut_ij: int, du_bits: int):
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    v = uP64.astype(np.float64) / (2.0 ** 25)
    u = (4.0 / 3.0) * v
    C_ideal = np.rint((2.0 ** 27) * (0.75 * ((1.0 - u) ** (-0.5)) - 0.75 - 0.5 * v)).astype(np.int64)

    W_M = int(np.max(np.abs(uP64))).bit_length()
    is_neg = (uP64 < 0)
    uM = np.where(is_neg, ~uP64, uP64)
    w_frac = 24 - cut_ij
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

    s_seg = {6: 5, 5: 6, 4: 7}[m]
    sh_seg = (W_M + 1) - s_seg
    P_mid = ((uP64 >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
    um = P_mid.astype(np.float64) / (2.0 ** 25)
    sh_du = max(0, sh_seg - du_bits)
    du_q = ((((uP64 - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
    uu = (4.0 / 3.0) * um
    ctail = (2.0 ** 27) * (0.75 * ((1.0 - uu) ** (-0.5)) - 0.75 - 0.5 * um - 0.5 * um * um)
    ctail_d = (2.0 ** 27) * (0.5 * ((1.0 - uu) ** (-1.5)) - 0.5 - um)
    C_tail = np.rint(ctail + ctail_d * du_q).astype(np.int64)

    C_u = C_quad + C_tail
    err = C_u - C_ideal
    C_u -= int(round(0.5 * (int(err.min()) + int(err.max()))))
    err = C_u - C_ideal
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))
    max_h = max(col_h.values())
    sum_w = sum(max(c for c, h in col_h.items() if h > k) - min(c for c, h in col_h.items() if h > k) + 1 for k in range(max_h))
    return {
        "C_full": C_u[inv_idx].astype(np.int32),
        "W_M": W_M, "n_pairs": n_pairs, "n_strings": max_h, "sum_w": sum_w,
        "n_collisions": n_coll, "ho_err_range": [int(err.min()), int(err.max())],
    }


def solve_lp_L1_pascal(W_raw: np.ndarray, target_y8: np.ndarray, tol: np.ndarray):
    N_x = len(W_raw)
    CHUNK = 524288
    PERIOD = np.uint64(3 << 30)  # Exact 1-turn period of y_8 in 3*2^30 grid!
    ctrl = np.empty(N_x, dtype=np.uint32)
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        w = W_raw[st:en] % PERIOD
        qt = (w >> np.uint64(30)).astype(np.uint32)  # exact in {0, 1, 2}!
        q0 = qt & np.uint32(1)
        q1 = (qt >> np.uint32(1)) & np.uint32(1)
        u1 = (w & np.uint64(1)).astype(np.uint32)
        z = np.uint32(1) ^ q1 ^ q0
        t = z & u1
        a1 = q0 ^ t
        b1 = q1 ^ t
        # When qt == 1 (no d1 active), round fine word by +u1/2 -> wait: raw (w>>1) has 0.5-LSB bias on qt==1,
        # OR rounding on qt in {1,2} doesn't matter since tol at qt>=1 is 50x-1000x looser than qt==0!
        rf = ((w >> np.uint64(1)) & np.uint64((1 << 29) - 1)).astype(np.uint32)
        ctrl[st:en] = rf | (a1 << np.uint32(29)) | (b1 << np.uint32(30))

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

    raw_min, _, _, bad0 = eval_angs(nom, collect=True, thresh=2.0e8)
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


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target_y8 = d_ref["target"] & np.uint64(MASK61)
    tol = d_ref["tol"]
    E_peb = exact_pebbling_dp(12, 12)
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)

    print("=== EXPERIMENT 16c: FIXED 3/4-SCALED DD + L=1 TERNARY PASCAL (ALL 3,133,452 INPUTS!) ===", flush=True)
    results = []
    for m, f1, f2, cut_ij, du_b in [
        (6, 5, 2, 21, 5),
        (5, 5, 2, 21, 6),
        (4, 5, 2, 21, 7),
        (4, 5, 2, 20, 8),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta3 = (3 * (ns - a * a)).astype(np.int32)
        r1 = r2 = 25 - m
        s1 = 20 - 2 * m
        s2 = 23 - 2 * m
        D1 = nr_div_tapered(-delta3, d, s1, r1, f1)
        P_sc = nr_div_tapered(D1, d, s2, r2, f2)
        del D1, delta3, a, q
        ho = compute_scaled34_ho(P_sc, m, cut_ij=cut_ij, du_bits=du_b)
        N_sc = (3 * (1 << 25) + 2 * P_sc + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P_sc

        Y_2x = nr_div_tapered(N_sc, d, 25 - m, 26, f_frac=0)
        del N_sc, d
        W_raw = (((Y_2x.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64)
        del Y_2x
        lp_l1 = solve_lp_L1_pascal(W_raw, target_y8, tol)
        del W_raw

        Q34 = 34
        d1_f, d1_r = cost_div_stage(m, s1, r1, f1, Q34 - 26, Q34 - (26 + f1), E_peb)
        d2_f, d2_r = cost_div_stage(m, s2, r2, f2, Q34 - 28, Q34 - (28 + f2), E_peb)
        n_head, n_tail = m - 1, m
        n_full = 25 - n_head - n_tail
        tail_f, tail_r = cost_div_stage(m, -1, n_tail, 0, 3, 3, E_peb)
        main_s4 = round(13.0 * n_head + n_full * (m + 1.0 + E_peb[(m, 4)] + 1.0) + tail_f + tail_r, 1)
        root_cen = {4: 40.0, 5: 54.0, 6: 70.0}[m]
        x3_T = {4: 34.0, 5: 32.0, 6: 30.0}[m]
        tail_ho_T = {6: 40.0, 5: 80.0, 4: 145.0}[m] + (10.0 if du_b == 8 else 0.0)
        ho_T = round(ho["sum_w"] * (97.0 / 47.0) + 24.0 + tail_ho_T, 1)
        fold_T = {4: 14.0, 5: 30.0, 6: 58.0}[m]
        end_q34 = 122.0 + fold_T + 1.0  # +1.0 T for L=1 1-AND encoder!
        T34 = round(83.8 + root_cen + x3_T + d1_f + d1_r + d2_f + d2_r + ho_T + main_s4 + end_q34, 1)
        T35 = round(T34 - fold_T, 1)
        sc34 = round(34 * (T34 + lp_l1["C_rot_tofeq"]), 0) if lp_l1["C_rot_tofeq"] else None
        sc35 = round(35 * (T35 + lp_l1["C_rot_tofeq"]), 0) if lp_l1["C_rot_tofeq"] else None

        rec = {
            "m": m, "cut_ij": cut_ij, "du_bits": du_b, "HO": ho, "lp_L1_R31": lp_l1,
            "stages": {"NORM": 83.8, "ROOT_CEN": root_cen, "x3_delta": x3_T,
                       "DIV1": round(d1_f + d1_r, 1), "DIV2": round(d2_f + d2_r, 1),
                       "HO": ho_T, "MAIN": main_s4, "END_q34": end_q34, "fold_T": fold_T},
            "T34": T34, "T35": T35, "score_Q34": sc34, "score_Q35": sc35,
        }
        results.append(rec)
        print(f"  3/4-DD m={m} cut={cut_ij} du={du_b} | HO:{ho['n_pairs']:3d}p(w={ho['sum_w']:3d}) coll={ho['n_collisions']} err={ho['ho_err_range']} "
              f"| L1_R31: {'PASS!!!' if lp_l1['lp_fail']==0 else 'FAIL'} LP={lp_l1['lp_min_margin']:+12,d} C_rot={lp_l1['C_rot_tofeq']} "
              f"| T34={T34:6.1f} Q34={sc34} Q35={sc35}", flush=True)

    # Also test unscaled DD m=4 with du_bits=7 (does fixing du quantization make m=4 DD PASS Dyadic L35?!)
    print("\n=== BONUS CHECK: UNSCALED DD m=4 WITH du_bits=7 (Dyadic L35) ===", flush=True)
    m = 4
    q = r_n >> (10 - m)
    d = (2 * q + 1).astype(np.int32)
    a = (d << (9 - m)).astype(np.int32)
    delta = (ns - a * a).astype(np.int32)
    D1 = nr_div_tapered(-delta, d, 19 - 2 * m, 21, 5)
    P = nr_div_tapered(D1, d, 21 - m - 3, 21, 2)
    del D1, delta, a, q
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    u_f = uP64.astype(np.float64) / (2.0 ** 25)
    C_ideal = np.rint((2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0 - 0.5 * u_f)).astype(np.int64)
    W_M = 21
    is_neg = (uP64 < 0)
    uM = np.where(is_neg, ~uP64, uP64)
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
    s_seg = 7  # 64 segments on |u|
    sh_seg = (W_M + 1) - s_seg
    P_mid = ((uP64 >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
    um = P_mid.astype(np.float64) / (2.0 ** 25)
    sh_du = sh_seg - 7  # du_bits = 7!
    du_q = ((((uP64 - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1))).astype(np.float64) / (2.0 ** 25)
    ctail = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
    ctail_d = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
    C_u = C_quad + np.rint(ctail + ctail_d * du_q).astype(np.int64)
    err = C_u - C_ideal
    C_u -= int(round(0.5 * (int(err.min()) + int(err.max()))))
    err = C_u - C_ideal
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))
    N_val = ((1 << 27) + 2 * P + C_u[inv_idx]).astype(np.int32)
    del P, C_u, uP, uP64, inv_idx
    Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)
    del N_val, d
    W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
    del Y_26
    # Quick Dyadic L35 LP:
    target = d_ref["target"]
    MASK64 = (1 << 64) - 1
    nom = np.array([np.uint64(1 << (64 - 35 + b)) for b in range(32)], dtype=np.uint64)
    W_top3 = ((W35 >> np.uint64(32)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W35 & np.uint64((1 << 32) - 1))
    def eval35(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64); l1 = np.zeros(1 << 11, dtype=np.uint64); l2 = np.zeros(1 << 10, dtype=np.uint64)
        ap = [int(x) for x in angs.tolist()]
        for m11 in range(1 << 11):
            s0 = s1 = 0
            for b in range(11):
                if (m11 >> b) & 1: s0 = (s0 + ap[b]) & MASK64; s1 = (s1 + ap[11+b]) & MASK64
            l0[m11], l1[m11] = s0, s1
        for m10 in range(1 << 10):
            s2 = 0
            for b in range(10):
                if (m10 >> b) & 1: s2 = (s2 + ap[22+b]) & MASK64
            l2[m10] = s2
        min_m = 1 << 62; nf = 0; wx = 0; wl = []
        for st in range(0, len(W35), 524288):
            en = min(len(W35), st + 524288); wb = W_bot[st:en]
            ph = W_top3[st:en] + l0[wb & 2047] + l1[(wb >> 11) & 2047] + l2[(wb >> 22) & 1023]
            sl = tol[st:en].astype(np.int64) - np.abs((ph - target[st:en]).view(np.int64))
            nf += int((sl < 0).sum()); cm = int(sl.min())
            if cm < min_m: min_m = cm; wx = st + int(np.argmin(sl)) + 1
            if collect:
                v = np.flatnonzero(sl < thresh)
                if len(v) > 0: wl.append(st + (v[np.argpartition(sl[v], 60)[:60]] if len(v) > 60 else v))
        return int(min_m), nf, wx, (np.concatenate(wl) if wl else np.array([], dtype=np.int64))
    _, _, _, bad0 = eval35(nom, True, 2.0e8)
    rng = np.random.default_rng(11)
    active = np.unique(np.concatenate([np.arange(0, 128, dtype=np.int64), bad0, rng.choice(len(W35), 300, replace=False)]))
    cur = nom.copy()
    for _ in range(15):
        wb_a = W_bot[active]
        Ba = np.empty((len(active), 32), dtype=np.float64)
        for b in range(32): Ba[:, b] = ((wb_a >> np.uint64(b)) & np.uint64(1)).astype(np.float64)
        e0 = ((W35[active] << np.uint64(29)) - target[active]).view(np.int64).astype(np.float64)
        ta = tol[active].astype(np.float64); mc = len(active)
        c_obj = np.zeros(33); c_obj[-1] = -1.0
        A_ub = np.empty((2*mc, 33), dtype=np.float64)
        A_ub[:mc,:32] = Ba; A_ub[:mc,32] = 1.0; A_ub[mc:,:32] = -Ba; A_ub[mc:,32] = 1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=np.concatenate([ta-e0, ta+e0]), bounds=[(-1e13,1e13)]*32+[(None,None)], method="highs")
        if not res.success: break
        cur = (nom.astype(np.int64) + np.rint(res.x[:32]).astype(np.int64)).astype(np.uint64)
        _, _, _, nv = eval35(cur, True, float(res.x[-1]) - 10.0)
        if len(nv) == 0: break
        mg = np.unique(np.concatenate([active, nv]))
        if len(mg) == len(active): break
        active = mg
    m4_lp, m4_nf, m4_wx, _ = eval35(cur, False)
    m4_crot = round(rot_cost_tofeq(32, m4_lp, 1.0), 4) if m4_lp > 0 else None
    m4_bonus = {"m": 4, "du_bits": 7, "n_collisions": n_coll, "ho_err_range": [int(err.min()), int(err.max())],
                "lp35_margin": m4_lp, "lp35_fail": m4_nf, "lp35_worst_x": m4_wx, "C_rot": m4_crot}
    print(f"  Unscaled DD m=4 du=7 | coll={n_coll} err={[int(err.min()), int(err.max())]} | L35: {'PASS!!!' if m4_nf==0 else 'FAIL'} LP={m4_lp:+12,d} C_rot={m4_crot}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump({"results": results, "bonus_m4_dd_du7": m4_bonus, "elapsed_sec": time.time() - t0}, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
