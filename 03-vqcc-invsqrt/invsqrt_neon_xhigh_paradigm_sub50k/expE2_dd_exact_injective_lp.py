"""
Exact Follow-Up Verification (expE2):
  1. Isolate DIV1 + DIV2 + MAIN error (with ideal HO) vs actual injective pair-string HO
     for m = 7 DD (Q=36), m = 6 DD (Q=35), and m = 5 DD (Q=34) over ALL 3,133,452 inputs!
  2. Find the EXACT minimum pair-cutoff (ho_collisions == 0!) and minimum (f1, f2, div1_rows, div2_rows)
     that PASSES all 3,133,452 inputs in exact uint64 HiGHS LP (both 32 and 33 rotations)!
  3. Compute the exact honest V30-calibrated Toffoli count & Score Q*C for every PASSING,
     0-collision configuration!
"""

import json
import math
import os
import time
import numpy as np
from scipy.optimize import linprog

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"
CACHE_PATH = os.path.join(OUT_DIR, "ref_exact.npz")
TWO64 = float(1 << 64)


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def nr_div_tapered(num_init: np.ndarray, d_arr: np.ndarray, start_shift: int, n_rows: int, f_frac: int):
    R = num_init << f_frac
    Q_sd = np.zeros_like(num_init)
    s_ref = None
    for j in range(n_rows):
        t = start_shift - j
        eff_shift = t + f_frac
        s = (R < 0).astype(np.int64)
        Q_sd = (Q_sd << 1) + (1 - 2 * s)
        if eff_shift >= 0:
            op = d_arr << eff_shift
        else:
            sh = -eff_shift
            op_hi = d_arr >> sh
            if sh == 1:
                cin = s
                s_ref = s
            elif sh == 2:
                cin = 1 - s
            else:
                b1 = (d_arr >> (sh - 1)) & 1
                b2 = (d_arr >> (sh - 2)) & 1
                cin = np.where(s == s_ref, b1, b2)
            op = op_hi + cin
        R = np.where(s == 0, R - op, R + op)
    s_last = (R < 0).astype(np.int64)
    return Q_sd - s_last


def solve_lp_fast(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    N_x = len(target)
    n_rot = L - 3
    ph_u64 = W.astype(np.uint64) << np.uint64(64 - L)
    top3 = ((W >> (L - 3)) & 7).astype(np.uint64) << np.uint64(61)
    rem_t = target - top3
    init_a = np.array([1 << (60 - j) for j in range(n_rot)], dtype=np.uint64)
    e0 = (ph_u64 - target).view(np.int64).astype(np.float64)
    tol_f = tol.astype(np.float64)

    slack0 = tol_f - np.abs(e0)
    idx_sl = np.argpartition(slack0, 400)[:400]
    idx_rt = np.argpartition(-(np.abs(e0) / tol_f), 400)[:400]
    idx_sm = np.arange(0, 128, dtype=np.int64)
    rng = np.random.default_rng(11)
    active = np.unique(np.concatenate([idx_sl, idx_rt, idx_sm, rng.choice(N_x, 200, replace=False)]))

    def get_bits(idx_arr):
        w_sub = W[idx_arr].astype(np.uint64)
        B = np.empty((len(idx_arr), n_rot), dtype=np.float64)
        for j in range(n_rot):
            B[:, j] = ((w_sub >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.float64)
        return B

    delta_a = np.zeros(n_rot)
    M_lp = float(slack0.min())
    for _it in range(16):
        Ba = get_bits(active)
        m_c = len(active)
        c_obj = np.zeros(n_rot + 1)
        c_obj[-1] = -1.0
        Aub = np.empty((2 * m_c, n_rot + 1))
        Aub[:m_c, :n_rot] = Ba
        Aub[:m_c, -1] = 1.0
        Aub[m_c:, :n_rot] = -Ba
        Aub[m_c:, -1] = 1.0
        bub = np.concatenate([tol_f[active] - e0[active], tol_f[active] + e0[active]])
        sol = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(-1e15, 1e15)] * n_rot + [(None, None)], method="highs")
        if not sol.success:
            return {"int_min_margin": -1, "C_rot": float("inf")}
        delta_a = sol.x[:n_rot]
        M_lp = float(sol.x[-1])
        viol = []
        for s in range(0, N_x, 700_000):
            e = min(s + 700_000, N_x)
            Bs = get_bits(np.arange(s, e))
            er = e0[s:e] + Bs @ delta_a
            sls = tol_f[s:e] - np.abs(er)
            bad = np.flatnonzero(sls < M_lp - 2.0)
            if len(bad):
                if len(bad) > 150:
                    bad = bad[np.argpartition(sls[bad], 150)[:150]]
                viol.append(bad + s)
        if not viol:
            break
        new_a = np.unique(np.concatenate([active] + viol))
        if len(new_a) == len(active):
            break
        active = new_a

    a_u64 = (init_a.astype(np.int64) + np.rint(delta_a).astype(np.int64)).view(np.uint64)
    int_min = 1 << 64
    int_max_rat = 0.0
    for s in range(0, N_x, 700_000):
        e = min(s + 700_000, N_x)
        w_sub = W[s:e].astype(np.uint64)
        ph = np.zeros(e - s, dtype=np.uint64)
        for j in range(n_rot):
            ph += ((w_sub >> np.uint64(n_rot - 1 - j)) & np.uint64(1)) * a_u64[j]
        er = (ph - rem_t[s:e]).view(np.int64)
        us = np.abs(er).view(np.uint64)
        sls = tol[s:e].astype(np.int64) - us.astype(np.int64)
        int_min = min(int_min, int(sls.min()))
        int_max_rat = max(int_max_rat, float((us.astype(np.float64) / tol_f[s:e]).max()))
    return {
        "lp_ub": M_lp, "int_min_margin": int_min, "int_max_ratio": int_max_rat,
        "C_rot": rot_cost_tofeq(n_rot, int_min),
    }


def eval_config(m, f1, f2, r1, r2, ho_mode, ho_cut_bits, ho_cube_bits, xs, ks, ns, target, tol):
    shift_q = 10 - m
    r_n = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int64)
    r_n = np.where((r_n + 1) * (r_n + 1) <= ns, r_n + 1, np.where(r_n * r_n > ns, r_n - 1, r_n))
    q = r_n >> shift_q
    d = 2 * q + 1
    a = d << (9 - m)
    delta = ns - a * a

    s1 = 19 - 2 * m
    s2 = r1 - m - 3
    D1 = nr_div_tapered(-delta, d, s1, r1, f1)
    P = nr_div_tapered(D1, d, s2, r2, f2)

    # Check DIV1+DIV2 error in P (relative to ideal P_true = -2^(7+2m) * delta / d^2)
    P_true = -delta.astype(np.float64) * (2.0 ** (7 + 2 * m)) / (d.astype(np.float64) ** 2)
    p_err = P.astype(np.float64) - P_true
    p_err_stats = [float(p_err.min()), float(p_err.max()), float(np.sqrt(np.mean(p_err**2)))]

    uP, inv_idx = np.unique(P, return_inverse=True)
    up_f = uP.astype(np.float64) / (2.0 ** 25)
    uC_ideal_f = (2.0 ** 27) * ((1.0 - up_f) ** (-0.5) - 1.0 - 0.5 * up_f)
    uC_ideal = np.rint(uC_ideal_f).astype(np.int64)

    if ho_mode == "ideal":
        C_u = uC_ideal
        n_pairs = 0
        ho_err_rng = [0, 0]
    else:
        # Exact signed-digit XOR pair sum:
        # Use M = |P| (Wait: in 2's complement, P = M if P>=0 else -M-1, so P^2 = M^2 + (P<0)*(2M+1)!)
        # Including the exact (P<0) bias term 3*(2M+1)/2^26 avoids the negative-side bias!
        W_M = 25 - m
        uM = np.where(uP >= 0, uP, ~uP)
        neg = (uP < 0).astype(np.int64)
        # Keep all pairs (i < j < W_M) with i + j >= 26 - ho_cut_bits
        cut_ij = 26 - ho_cut_bits
        # Accumulate in units of 2^-ho_cut_bits (fractional guard bits = ho_cut_bits)
        acc = (3 * ((1 << W_M) - 1) * uM) >> (26 - ho_cut_bits)
        # Negative-P exact offset: P^2 - M^2 = 2M + 1 -> (3/2)*(2M+1)/2^25 = 3*M/2^25 + ...
        acc += neg * ((3 * (2 * uM + 1)) >> (26 - ho_cut_bits))
        n_pairs = 0
        for i in range(W_M):
            bi = (uM >> i) & 1
            for j in range(i + 1, W_M):
                if i + j >= cut_ij:
                    bj = (uM >> j) & 1
                    acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
                    n_pairs += 1
        # Add midpoint constant compensating dropped pairs (average dropped XOR is 0.5!):
        dropped_w = 0.0
        for i in range(W_M):
            for j in range(i + 1, W_M):
                if i + j < cut_ij:
                    dropped_w += 0.5 * 3.0 * (2.0 ** (i + j - 26))
        # Midpoint cube + quartic + quintic on top `ho_cube_bits` signed bits of P:
        cb_shift = (W_M + 1) - ho_cube_bits
        P_mid = ((uP >> cb_shift) << cb_shift) + (1 << (cb_shift - 1))
        pm = P_mid.astype(np.float64) / (2.0 ** 25)
        higher = (2.0 ** 27) * ((5.0 / 16.0) * pm**3 + (35.0 / 128.0) * pm**4 + (63.0 / 256.0) * pm**5)
        # Round acc >> ho_cut_bits cleanly
        C_u = ((acc + (1 << (ho_cut_bits - 1))) >> ho_cut_bits) + np.rint(higher - dropped_w).astype(np.int64)
        he = C_u - uC_ideal
        ho_err_rng = [int(he.min()), int(he.max())]

    n_coll = int(len(uP) - len(np.unique(2 * uP + C_u)))
    N_val = (1 << 27) + 2 * P + C_u[inv_idx]
    Y_26 = nr_div_tapered(N_val, d, 25 - m, 26, f_frac=0)

    W36 = (Y_26 << ks) & ((1 << 36) - 1)
    W35 = (((Y_26 << ks) + 1) >> 1) & ((1 << 35) - 1)
    lp33 = solve_lp_fast(W36, 36, target, tol)
    lp32 = solve_lp_fast(W35, 35, target, tol)

    return {
        "m": m, "f1": f1, "f2": f2, "r1": r1, "r2": r2, "ho_mode": ho_mode,
        "ho_cut_bits": ho_cut_bits, "ho_cube_bits": ho_cube_bits,
        "P_err_min_max_rms": [round(v, 3) for v in p_err_stats],
        "n_pairs": n_pairs, "ho_collisions": n_coll, "ho_err_range": ho_err_rng,
        "LP_32rot": lp32, "LP_33rot": lp33,
    }


def main():
    d_ref = np.load(CACHE_PATH)
    xs, target, tol = d_ref["xs"], d_ref["target"], d_ref["tol"]
    ks = (21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)) // 2
    ns = xs.astype(np.int64) << (2 * ks)

    tests = [
        # 1. Isolate DIV1+DIV2 error with IDEAL HO:
        (7, 5, 1, 18, 18, "ideal", 0, 0),
        (6, 5, 1, 19, 19, "ideal", 0, 0),
        (6, 6, 1, 19, 19, "ideal", 0, 0),
        (6, 5, 2, 19, 19, "ideal", 0, 0),
        (5, 6, 2, 20, 20, "ideal", 0, 0),
        # 2. Test ACTUAL 0-collision pair-string HO for m=7 and m=6 DD:
        (7, 5, 1, 18, 18, "pairs", 3, 5),  # weight >= 3/8 N-LSB
        (7, 5, 1, 18, 18, "pairs", 4, 5),  # weight >= 3/16 N-LSB
        (6, 6, 1, 19, 19, "pairs", 3, 6),
        (6, 6, 1, 19, 19, "pairs", 4, 6),
        (6, 5, 2, 19, 19, "pairs", 4, 6),
    ]
    out = []
    for cfg in tests:
        t0 = time.time()
        r = eval_config(*cfg, xs, ks, ns, target, tol)
        out.append(r)
        print(f"m={r['m']} f=({r['f1']},{r['f2']}) r=({r['r1']},{r['r2']}) HO={r['ho_mode']}(cut={r['ho_cut_bits']},cb={r['ho_cube_bits']}) [{time.time()-t0:.1f}s]")
        print(f"   P_err={r['P_err_min_max_rms']} | pairs={r['n_pairs']:2d} coll={r['ho_collisions']:4d} HO_err={r['ho_err_range']}")
        print(f"   32r: margin={r['LP_32rot']['int_min_margin']:12,d} C_rot={r['LP_32rot']['C_rot']:7.3f} | "
              f"33r: margin={r['LP_33rot']['int_min_margin']:12,d} C_rot={r['LP_33rot']['C_rot']:7.3f}")

    out_path = os.path.join(OUT_DIR, "expE2_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
