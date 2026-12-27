"""
Round 2 Experiment 1b (Neon Chair, ~50s, < 110 MB RAM):
100% FAIR STEELMAN TEST OF FABLE'S RPS-1 & RPS-2 (ZERO-COLLISION INJECTIVE ONLY!):
  1. Tests whether genuine 0-collision RPS-2 (Fix A: N_hi = 2^27 + 8*P'' + 4*C_2, rounded to nearest
     with INFINITE-precision DIV1+DIV2+HO!) can even survive L=36 (33r) across all 3,133,452 inputs!
  2. Tests STEELMAN genuine 0-collision RPS-1 (Fix A: 1 dropped DIV2 row, N_hi = 2^27 + 4*P' + 2*C_1)
     with CENTERED DIV2 (+0.5 LSB offset, f2 = 4) at m = 6 DD, m = 5 DD, and m = 7 (#44-class)
     under Dyadic L=35 (32r), L=36 (33r), and Neon Ternary Pascal L2_R31 (31r, 7-T)!
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\r2_exp1b_results.json"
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


def nr_div_centered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int,
                    center_half_ulp: bool = True):
    """Exact tapered non-restoring division WITH +0.5-LSB centering (eliminating floor bias!)."""
    out = np.empty(len(num_init), dtype=np.int32)
    CHUNK = 524288
    # Note: Q_sd - s_last is floor(num / d * 2^(n_rows - 1 - start_shift)).
    # Adding d * 2^(start_shift - n_rows) (= +0.5 LSB of output!) before division rounds to NEAREST!
    # In units of 2^(-f_frac), that offset is (d << (start_shift - n_rows + f_frac)) (or d >> ... if negative).
    off_sh = start_shift - n_rows + f_frac
    for st in range(0, len(num_init), CHUNK):
        en = min(len(num_init), st + CHUNK)
        dc = d_arr[st:en].astype(np.int64)
        R = num_init[st:en].astype(np.int64) << f_frac
        if center_half_ulp:
            if off_sh >= 0:
                R = R + (dc << off_sh)
            else:
                R = R + (dc >> (-off_sh))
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
                    cin = s; s_ref = s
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


def solve_lp_dyadic(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    N_x = len(W)
    n_rot = L - 3
    CHUNK = 524288
    nom = np.array([np.uint64(1 << (64 - L + b)) for b in range(n_rot)], dtype=np.uint64)
    W_top3 = ((W >> np.uint64(n_rot)) & np.uint64(7)) << np.uint64(61)
    W_bot = (W & np.uint64((1 << n_rot) - 1))

    def ev(angs, collect=False, thresh=0.0):
        l0 = np.zeros(1 << 11, dtype=np.uint64); l1 = np.zeros(1 << 11, dtype=np.uint64); l2 = np.zeros(1 << 11, dtype=np.uint64)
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


def main():
    t0 = time.time()
    d_ref = np.load(REF_CACHE)
    target = d_ref["target"]
    tol = d_ref["tol"]
    xs = np.arange(1, MAX_X + 1, dtype=np.int32)
    ks = ((21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2).astype(np.int32)
    ns = (xs << (2 * ks)).astype(np.int32)
    del xs
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int32)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n)).astype(np.int32)
    pass1 = (ks >= 4).astype(np.int32)
    pass2 = (((ks >= 4).astype(np.int32) << 1) | ((ks >> 1) & 1).astype(np.int32)).astype(np.int32)

    out = {"ideal_rps2_ceiling": [], "steelman_rps1_centered": []}

    print("=== 1. ALGORITHM-INDEPENDENT IDEAL CEILING OF GENUINE 0-COLLISION RPS-2 (8*P'' + 4*C_2) ===", flush=True)
    # Even with INFINITE-precision DIV1 + DIV2 + HO, 0-collision RPS-2 requires P'' stepped by 8 N-LSBs!
    for m in [6, 7]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        # Infinite-precision exact P'' = round(-2^(5 + 2m) * delta / d^2)  (units of 8 N-LSBs!):
        u_exact = -delta.astype(np.float64) / (a.astype(np.float64) ** 2)
        P_pp = np.rint(u_exact * (2.0 ** 23)).astype(np.int64)  # 8 * P_pp ≈ 2^26 * u = 2^27 * (u/2)!
        # Exact HO on P_pp rounded to multiple of 4:
        u_pp = P_pp.astype(np.float64) / (2.0 ** 23)
        C_id = (2.0 ** 27) * ((1.0 - u_pp) ** (-0.5) - 1.0 - 0.5 * u_pp)
        C_4 = (np.rint(C_id / 4.0).astype(np.int64)) * 4
        N_hi = ((1 << 27) + 8 * P_pp + C_4).astype(np.int32)
        N_ex = np.rint((2.0 ** 27) * a.astype(np.float64) / np.sqrt(ns.astype(np.float64))).astype(np.int64)
        ne = N_hi.astype(np.int64) - N_ex
        del u_exact, P_pp, u_pp, C_id, C_4, N_ex, delta, a, q
        N_parked = (N_hi + pass2).astype(np.int32)
        Y_26 = nr_div_centered(N_parked, d, 25 - m, 26, f_frac=0, center_half_ulp=False)
        del N_hi, N_parked, d
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
        W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 36) - 1)
        del Y_26
        lp35 = solve_lp_dyadic(W35, 35, target, tol)
        lp36 = solve_lp_dyadic(W36, 36, target, tol)
        del W35, W36
        rec = {"m": m, "ideal_N_err": [int(ne.min()), int(ne.max())], "L35": lp35, "L36": lp36}
        out["ideal_rps2_ceiling"].append(rec)
        print(f"  [IDEAL-INF-PREC 0-coll RPS-2 m={m}] N_err={rec['ideal_N_err']} | "
              f"L35: {'PASS' if lp35['lp_fail']==0 else 'FAIL'} {lp35['lp_min_margin']:+12,d} C={lp35['C_rot_tofeq']} | "
              f"L36: {'PASS' if lp36['lp_fail']==0 else 'FAIL'} {lp36['lp_min_margin']:+12,d} C={lp36['C_rot_tofeq']}", flush=True)

    print("\n=== 2. STEELMAN GENUINE 0-COLLISION RPS-1 (4*P' + 2*C_1) WITH CENTERED f2=4 DIV2 ===", flush=True)
    for m, f1, f2, r1, r2, s_seg, du_b in [
        (6, 5, 4, 19, 18, 5, 5),
        (5, 5, 4, 20, 19, 6, 6),
        (7, 5, 4, 18, 17, 4, 5),
    ]:
        q = r_n >> (10 - m)
        d = (2 * q + 1).astype(np.int32)
        a = (d << (9 - m)).astype(np.int32)
        delta = (ns - a * a).astype(np.int32)
        D1 = nr_div_centered(-delta, d, 19 - 2 * m, r1, f1, center_half_ulp=True)
        P_p = nr_div_centered(D1, d, r1 - m - 3, r2, f2, center_half_ulp=True)
        del D1, delta
        # Hardware cut=5 HO rounded to even (0 collisions guaranteed because 4*P' steps by 4!):
        uP, inv_idx = np.unique(P_p, return_inverse=True)
        uP64 = uP.astype(np.int64)
        u_f = uP64.astype(np.float64) / (2.0 ** 24)
        P_eff = 2 * uP64
        W_M = 25 - m
        is_neg = (P_eff < 0)
        uM = np.where(is_neg, ~P_eff, P_eff)
        acc = (3 * ((1 << W_M) - 1) * uM) >> 21
        acc += np.where(is_neg, (6 * uM) >> 21, 0)
        for i in range(W_M):
            bi = (uM >> i) & 1
            for j in range(i + 1, W_M):
                if i + j >= 21:
                    acc -= (3 * (bi ^ ((uM >> j) & 1))) << (i + j - 21)
        C_quad = (acc + 16) >> 5
        sh_seg = (W_M + 1) - s_seg
        P_mid = ((P_eff >> sh_seg) << sh_seg) + (1 << (sh_seg - 1))
        um = P_mid.astype(np.float64) / (2.0 ** 25)
        sh_du = max(0, sh_seg - du_b)
        du_q = ((((P_eff - P_mid) >> sh_du) << sh_du) + (1 << (sh_du - 1) if sh_du > 0 else 0)).astype(np.float64) / (2.0 ** 25)
        ct = (2.0 ** 27) * ((1.0 - um) ** (-0.5) - 1.0 - 0.5 * um - 0.375 * um * um)
        ctd = (2.0 ** 27) * (0.5 * ((1.0 - um) ** (-1.5)) - 0.5 - 0.75 * um)
        C_even = (np.rint((C_quad + np.rint(ct + ctd * du_q).astype(np.int64)) / 2.0).astype(np.int64)) * 2
        N_reg_u = 4 * uP64 + C_even
        n_coll = int(len(uP64) - len(np.unique(N_reg_u)))
        N_hi = ((1 << 27) + N_reg_u[inv_idx]).astype(np.int32)
        N_ex = np.rint((2.0 ** 27) * a.astype(np.float64) / np.sqrt(ns.astype(np.float64))).astype(np.int64)
        ne = N_hi.astype(np.int64) - N_ex
        del P_p, uP, uP64, inv_idx, P_eff, uM, acc, C_quad, C_even, N_reg_u, N_ex, a, q
        N_parked = (N_hi + pass1).astype(np.int32)
        Y_26 = nr_div_centered(N_parked, d, 25 - m, 26, f_frac=0, center_half_ulp=False)
        del N_hi, N_parked, d
        W35 = (((Y_26.astype(np.int64) + 1) >> 1) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 35) - 1)
        W36 = (Y_26.astype(np.int64) << ks.astype(np.int64)).astype(np.uint64) & np.uint64((1 << 36) - 1)
        del Y_26
        lp35 = solve_lp_dyadic(W35, 35, target, tol)
        lp36 = solve_lp_dyadic(W36, 36, target, tol)
        del W35, W36
        rec = {"m": m, "coll": n_coll, "N_err": [int(ne.min()), int(ne.max())],
               "N_rms": round(float(np.sqrt(np.mean(ne * ne))), 2), "L35": lp35, "L36": lp36}
        out["steelman_rps1_centered"].append(rec)
        print(f"  [STEELMAN 0-coll RPS-1 m={m} f2=4] coll={n_coll} N_err={rec['N_err']} (rms={rec['N_rms']}) | "
              f"L35: {'PASS!!!' if lp35['lp_fail']==0 else 'FAIL'} {lp35['lp_min_margin']:+12,d} C={lp35['C_rot_tofeq']} | "
              f"L36: {'PASS!!!' if lp36['lp_fail']==0 else 'FAIL'} {lp36['lp_min_margin']:+12,d} C={lp36['C_rot_tofeq']}", flush=True)

    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
