"""
Experiment 7 (Neon Chair - Round 1):
EXACT ALL-3,133,452-INPUT VERIFICATION OF THE SUB-34 QUBIT (Q = 33!) ARCHITECTURE:
  m = 4, 5, 6 3D-DD with high-precision (f1=6, f2=3, g(u) HO cut=5) + (m - 1)-bit folding
  targeting W = 24 (Q_MAIN = 24 + 8 + 1 = 33 QUBITS!!), tested against:
    (1) Standard Dyadic L = 34 (31 rotations, exact full-domain 3,133,452-input HiGHS LP!)
    (2) Exact Scaled-MAIN Ternary Pascal L = 2 / L = 3 (R = 30 rotations, W_s <= 24 bits!)
        WAIT A SECOND! Check W_s bit-width of Scaled-MAIN Ternary Pascal:
          - For L=2, R=30 (f=26, f+L=28, W_2=1/9): max Y_s at n=2^20 is (9/128)*2^28 = 18,874,368 -> 25 bits (24.17b)!
          - For L=3, R=30 (f=24, f+L=27, W_3=1/27): max Y_s at n=2^20 is (27/128)*2^27 = 28,311,552 -> 25 bits (24.75b)!
          - For L=4, R=29 (f=21, f+L=25, W_4=1/81): max Y_s at n=2^20 is (81/128)*2^25 = 21,233,664 -> 25 bits (24.34b)!
          - What about L=2, R=30 with 24-bit W_s (i.e. 1/9 scaled to 23.17b? Wait: 9/128 * 2^27 = 9.4M < 2^24 -> R=29 fails)!
          - So W = 24 (Q = 33!) is specifically unlocked by Dyadic L = 34 (31 rot) OR DyadicQuat_L1/L2 at R = 30/31 with W = 24!
"""

import json
import math
import time
import numpy as np
from scipy.optimize import linprog

REF_CACHE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k\ref_exact.npz"
OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp7_results.json"
MAX_X = 3 * (2**10 - 2) ** 2
TWO64 = float(1 << 64)
MOD61 = 1 << 61
MASK61 = MOD61 - 1


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 1.0) -> float:
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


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


def compute_exact_gu_ho(P: np.ndarray, m: int, delta_bits: int, w_pair_cutoff: int):
    uP, inv_idx = np.unique(P, return_inverse=True)
    uP64 = uP.astype(np.int64)
    u_f = uP64.astype(np.float64) / (2.0 ** 25)
    C_ideal_u = np.rint((2.0 ** 27) * ((1.0 - u_f) ** (-0.5) - 1.0 - 0.5 * u_f)).astype(np.int64)
    W_M = 25 - m
    shift_d = (W_M + 1) - delta_bits
    P_mid = ((uP64 >> shift_d) << shift_d) + (1 << (shift_d - 1))
    um_f = P_mid.astype(np.float64) / (2.0 ** 25)
    val = (8.0 / 3.0) * ((1.0 - um_f) ** (-0.5) - 1.0 - 0.5 * um_f)
    g_um = np.sign(um_f) * np.sqrt(np.maximum(val, 0.0))
    Delta_int = np.rint((2.0 ** 25) * (g_um - um_f)).astype(np.int64)

    W_int = uP64 + Delta_int
    W_bits = max(W_M, int(np.max(np.abs(W_int))).bit_length())
    is_neg = (W_int < 0)
    uM = np.where(is_neg, ~W_int, W_int)

    cut_ij = 26 - w_pair_cutoff
    acc = np.zeros(len(uP64), dtype=np.int64)
    acc += (3 * ((1 << W_bits) - 1) * uM) >> cut_ij
    acc += np.where(is_neg, (6 * uM) >> cut_ij, 0)
    n_pairs = 0
    for i in range(W_bits):
        bi = (uM >> i) & 1
        for j in range(i + 1, W_bits):
            if i + j >= cut_ij:
                bj = (uM >> j) & 1
                acc -= (3 * (bi ^ bj)) << (i + j - cut_ij)
                n_pairs += 1
    C_u = acc >> w_pair_cutoff
    ho_err = C_u - C_ideal_u
    C_u = C_u - int(round(0.5 * (int(ho_err.min()) + int(ho_err.max()))))
    ho_err = C_u - C_ideal_u
    n_coll = int(len(uP64) - len(np.unique(2 * uP64 + C_u)))
    return {
        "C_full": C_u[inv_idx].astype(np.int32),
        "n_pairs": n_pairs, "n_collisions": n_coll,
        "ho_err_range": [int(ho_err.min()), int(ho_err.max())],
    }


def solve_fast_lp(W: np.ndarray, L: int, target: np.ndarray, tol: np.ndarray):
    N_x = len(W)
    n_rot = L - 3
    CHUNK = 524288
    raw_min = 1 << 62
    raw_fail = 0
    cand_idx = [np.arange(0, 128, dtype=np.int64)]
    rng = np.random.default_rng(19)
    cand_idx.append(rng.choice(N_x, 200, replace=False))
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        ph_c = W[st:en].astype(np.uint64) << np.uint64(64 - L)
        e0_c = (ph_c - target[st:en]).view(np.int64)
        sl_c = tol[st:en].astype(np.int64) - np.abs(e0_c)
        raw_fail += int((sl_c < 0).sum())
        cm = int(sl_c.min())
        if cm < raw_min:
            raw_min = cm
        cand_idx.append(st + np.argpartition(sl_c, 80)[:80])
    active = np.unique(np.concatenate(cand_idx))

    def get_bits_and_e0(idx_arr):
        w_sub = W[idx_arr].astype(np.uint64)
        B = np.empty((len(idx_arr), n_rot), dtype=np.float64)
        for j in range(n_rot):
            B[:, j] = ((w_sub >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.float64)
        e0_sub = ((w_sub << np.uint64(64 - L)) - target[idx_arr]).view(np.int64).astype(np.float64)
        return B, e0_sub, tol[idx_arr].astype(np.float64)

    delta_a = np.zeros(n_rot)
    M_lp = float(raw_min)
    for _it in range(10):
        Ba, e0_a, tol_a = get_bits_and_e0(active)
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
        delta_a = res.x[:n_rot]
        M_lp = float(res.x[-1])
        da_int = np.rint(delta_a).astype(np.int64)
        worst_idx = []
        for st in range(0, N_x, CHUNK):
            en = min(N_x, st + CHUNK)
            wc = W[st:en].astype(np.uint64)
            e0_c = ((wc << np.uint64(64 - L)) - target[st:en]).view(np.int64)
            corr = np.zeros(en - st, dtype=np.int64)
            for j in range(n_rot):
                if da_int[j] != 0:
                    corr += ((wc >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.int64) * da_int[j]
            sl_c = tol[st:en].astype(np.int64) - np.abs(e0_c + corr)
            viol = np.flatnonzero(sl_c < M_lp - 10.0)
            if len(viol) > 0:
                sub = viol[np.argpartition(sl_c[viol], 40)[:40]] if len(viol) > 40 else viol
                worst_idx.append(st + sub)
        if not worst_idx:
            break
        merged = np.unique(np.concatenate([active, np.concatenate(worst_idx)]))
        if len(merged) == len(active):
            break
        active = merged

    da_int = np.rint(delta_a).astype(np.int64)
    true_min = 1 << 62
    n_fail = 0
    worst_x = 0
    for st in range(0, N_x, CHUNK):
        en = min(N_x, st + CHUNK)
        wc = W[st:en].astype(np.uint64)
        e0_c = ((wc << np.uint64(64 - L)) - target[st:en]).view(np.int64)
        corr = np.zeros(en - st, dtype=np.int64)
        for j in range(n_rot):
            if da_int[j] != 0:
                corr += ((wc >> np.uint64(n_rot - 1 - j)) & np.uint64(1)).astype(np.int64) * da_int[j]
        sl_c = tol[st:en].astype(np.int64) - np.abs(e0_c + corr)
        n_fail += int((sl_c < 0).sum())
        cm = int(sl_c.min())
        if cm < true_min:
            true_min = cm
            worst_x = st + int(np.argmin(sl_c)) + 1

    return {
        "L": L, "n_rot": n_rot, "raw_min": int(raw_min), "raw_fail": raw_fail,
        "lp_min_margin": int(true_min), "lp_fail": n_fail, "lp_worst_x": worst_x,
        "C_rot_tofeq": round(rot_cost_tofeq(n_rot, true_min, t_base=1.0), 4) if true_min > 0 else None,
    }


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

    print("=== EXPERIMENT 7: Q = 33 (W = 24, L = 34 = 31 ROTATIONS!) EXACT 3,133,452-INPUT TEST ===")
    results = []
    # Test m = 5 and m = 4 with high-precision DIV1/DIV2/HO (f1=6, f2=3, cut=5) -> fits inside Q = 33!
    # Also test MAIN with f_main = 0 (24 rows -> W = 24!) vs 25 rows rounded to 24 bits!
    for m, f1, f2, r1, r2, db, w_cut, label in [
        (6, 6, 3, 19, 19, 7, 5, "Q33_m6_f63_c5"),
        (5, 6, 3, 20, 20, 8, 5, "Q33_m5_f63_c5"),
        (4, 6, 3, 21, 21, 9, 5, "Q33_m4_f63_c5"),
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
        ho = compute_exact_gu_ho(P, m, delta_bits=db, w_pair_cutoff=w_cut)
        N_val = ((1 << 27) + 2 * P + ho["C_full"]).astype(np.int32)
        ho.pop("C_full")
        del P

        # True W = 24 MAIN (only 24 rows, t = 25-m down to 2-m -> f_frac=0, Wait: N_val >> 2 gives 25-bit N_25!
        # Let's test BOTH:
        #   (a) N_val >> 2 (true Q = 33 MAIN! 25-bit N_25, 24 rows, f=0!)
        #   (b) Full 26-bit N_val with 24 rows (same Q = 33? No, N_val has 2 more bits -> Q = 35;
        #       Wait: in (a) N_25 = round(N_val / 4) = 2^25 + round((2P+C)/4) -> N_25 has 2 fewer variable bits -> TRUE Q = 33!!))
        N_25 = ((N_val + 2) >> 2).astype(np.int32)
        Y_24_q33 = nr_div_tapered(N_25, d, 23 - m, 24, f_frac=0)
        W34_q33 = (Y_24_q33.astype(np.int64) << ks.astype(np.int64)) & ((1 << 34) - 1)
        lp34_q33 = solve_fast_lp(W34_q33, 34, target, tol)
        del W34_q33, Y_24_q33

        # Also check N_26 = round(N_val / 2) with 24 rows + f_frac = 1 (still W=24 output, 1 guard bit -> Q=34):
        N_26 = ((N_val + 1) >> 1).astype(np.int32)
        Y_24_f1 = nr_div_tapered(N_26, d, 24 - m, 24, f_frac=0)
        W34_f1 = (Y_24_f1.astype(np.int64) << ks.astype(np.int64)) & ((1 << 34) - 1)
        lp34_f1 = solve_fast_lp(W34_f1, 34, target, tol)
        del W34_f1, Y_24_f1, N_25, N_26, N_val, d

        rec = {"label": label, "m": m, "HO": ho, "Q33_true_L34": lp34_q33, "Q34_guard1_L34": lp34_f1}
        results.append(rec)
        print(f"  {label:16s} | HO:{ho['n_pairs']:3d}p coll={ho['n_collisions']} err={ho['ho_err_range']}")
        print(f"    -> TRUE Q=33 (W=24, f=0, 31r): {'PASS' if lp34_q33['lp_fail']==0 else 'FAIL'} "
              f"margin={lp34_q33['lp_min_margin']:+12,d} (x={lp34_q33['lp_worst_x']:7d}) C_rot={lp34_q33['C_rot_tofeq']}")
        print(f"    -> Q=34 guard1 (W=24, 31r):    {'PASS' if lp34_f1['lp_fail']==0 else 'FAIL'} "
              f"margin={lp34_f1['lp_min_margin']:+12,d} (x={lp34_f1['lp_worst_x']:7d}) C_rot={lp34_f1['C_rot_tofeq']}")

    with open(OUT_JSON, "w") as fp:
        json.dump({"results": results, "elapsed_sec": time.time() - t0}, fp, indent=2)
    print(f"Saved {OUT_JSON} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
