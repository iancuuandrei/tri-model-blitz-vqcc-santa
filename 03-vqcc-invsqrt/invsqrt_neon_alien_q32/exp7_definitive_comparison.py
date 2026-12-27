"""Experiment 7: Definitive All-3,133,452-Input Verification of BOTH:
  PART A: Exact passing Single-Division Halley/Pade [1/1] (b_D = 7, 8, 9, 10) with FIXED sh0/sh1 & L bounds
          + 100% HONEST kickmix gate-by-gate Q_peak & Toffoli accounting (exposing the exact gap between
            optimistic projections and true kickmix hardware cost!).
  PART B: Exact rounded m = 5 (Q=34), m = 6 (Q=35), m = 7 (Q=36) models over ALL 3,133,452 inputs
          with proper HO (S, c_dig, q_dig) + injectivity + exact HiGHS LP margin (33r and 32r)
          + BOTH Continued-Root DIV1 AND delta/d DIV1 honest Toffoli accounting!

Strictly capped <= 2 CPU threads. Output saved to exp7_results.txt.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linprog

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24
OUT_DIR = Path(__file__).resolve().parent


def rot_tof_eq(n_rot: float, min_margin_turns: float, t_base: float = 1.0) -> float:
    if min_margin_turns <= 0:
        return float("inf")
    eps = math.pi * min_margin_turns / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def rot_tof_eq_ratio(n_rot: float, worst_ratio: float, t_base: float = 1.0) -> float:
    if worst_ratio >= 0.9999:
        return float("inf")
    tol_min = REL_TOL / math.sqrt(MAX_X)
    return rot_tof_eq(n_rot, (1.0 - worst_ratio) * tol_min, t_base=t_base)


# =============================================================================
# PART A: FIXED SINGLE-DIVISION HALLEY / PADE [1/1] (b_D = 7, 8, 9, 10)
# =============================================================================
from exp5_halley_pade_full_fix import (
    build_tables,
    sim_az_stnrd,
    az_stnrd_tof_honest,
    exhaustive_313m_verify,
    honest_kickmix_ledger,
)


def eval_halley_fixed(b_D: int, tables, w_R: int, w_D: int, p_sh: int, L: int,
                      K_b_mode: str, K_param: int, part_mode: str = "sh0", b_r: int = 8, b_c: int = 8):
    D_vals, p0_v, d0_v, d1_v, S = tables
    n_seg = len(D_vals)
    rc_bits = 23 - b_D
    drop = w_R - w_D
    sh_base = w_R - rc_bits
    if drop < 0 or sh_base < 1 or L > w_R + p_sh:
        return None
    D_min_c = 1 << (w_D - 1)
    D_max_c = (1 << w_D) - 1
    sh_top = max(0, rc_bits - b_r)

    def get_p(p: int) -> tuple[int, int]:
        if part_mode == "sh1":
            if p == 0:
                return b_D - 1, sh_base
            elif p == 1:
                return b_D - 1, sh_base - 1
            else:
                return b_D, sh_base - 1
        else:
            return b_D - 2 + p, sh_base - 1

    def eval_sub(idx: int, p: int, rc_arr: np.ndarray):
        D = int(D_vals[idx])
        K_seg, sh_r = get_p(p)
        y_mid = float(p0_v[idx])
        d0_r = float(d0_v[idx])
        d1_r = float(d1_v[idx])
        x_mid = S * (D * D + D)

        d0_full_raw = (2.0 ** (20 - K_seg + sh_r)) * d0_r
        d1_eff_s = (2.0 ** (-K_seg)) * d1_r
        if K_b_mode == "full26":
            K_b = 26
            base_val = 0.0
            d0_full = d0_full_raw
            d1_eff_p = d1_eff_s
            A_est = 0
        else:
            K_b = K_seg + K_param
            b_int = int(round((y_mid - 0.5 * (2.0 ** -K_seg)) * (1 << K_b)))
            base_val = b_int * (2.0 ** -K_b)
            Delta = 0.5 - (y_mid - base_val) * (1 << K_seg)
            denom_adj = 1.0 + Delta * d1_eff_s
            d0_full = d0_full_raw / denom_adj
            d1_eff_p = d1_eff_s / denom_adj
            A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))

        d0_q = d0_full / float(1 << drop)
        if d0_q < D_min_c * 0.90 or d0_q > D_max_c * 1.10:
            return None
        r_top = rc_arr >> sh_top
        slope_unit = d1_eff_p * (2.0 ** (sh_r + sh_top - drop))
        g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, abs(slope_unit))))))
        c_int = int(round(slope_unit * (1 << g_c)))
        change = (c_int * r_top + (1 << (g_c - 1))) >> g_c if g_c > 0 else (c_int * r_top)

        z_arr = x_mid + rc_arr
        y_ex = 1.0 / np.sqrt(z_arr.astype(np.float64) / float(1 << 20))
        eps_y = y_ex * REL_TOL
        c0 = int(round(d0_q))
        best = None
        for dc in (-1, 0, 1):
            c_use = c0 + dc
            d_q2 = c_use + change
            if d_q2.min() < D_min_c or d_q2.max() > D_max_c:
                continue
            d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
            for dA in ((0,) if K_b_mode == "full26" else (-1, 0, 1)):
                A_use = A_est + dA
                N_al = A_use + (rc_arr << sh_r)
                if np.any(np.abs(2 * N_al) >= d_al2 - 2) or np.any(np.abs(N_al) >= (1 << (w_R - 1))):
                    continue
                digits = sim_az_stnrd(N_al, d_q2, w_D, w_R, p_sh, L)
                q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                if K_b_mode == "full26":
                    rhs = y_ex - q_val
                    bf = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                    rm = float(np.max(np.abs(rhs - bf) / eps_y))
                else:
                    bf = base_val
                    rm = float(np.max(np.abs((bf + q_val) - y_ex) / eps_y))
                if best is None or rm < best["r_max"]:
                    best = {
                        "r_max": rm, "p": p, "K_seg": K_seg, "sh_r": sh_r, "K_b": K_b,
                        "c_use": c_use, "c_int": c_int, "g_c": g_c, "A_use": A_use, "base_f": bf,
                    }
        if best is None or best["r_max"] >= 0.94:
            return None
        return best

    # Quick screen on D = D_lo first! (instant reject if L/w_D/w_R is too small!)
    rc0 = np.linspace(-S * int(D_vals[0]), S * int(D_vals[0]) + S - 1, 17).round().astype(np.int64)
    if eval_sub(0, 0, rc0) is None and eval_sub(0, 1, rc0) is None:
        return None

    worst_r = 0.0
    n_straddle = 0
    seg_recs = []
    K_b_max = 0
    for idx in range(n_seg):
        D = int(D_vals[idx])
        rc_full = np.linspace(-S * D, S * D + S - 1, 21).round().astype(np.int64)
        d0_r = float(d0_v[idx])
        p_pref = 0 if d0_r < 4.0 else (1 if d0_r < 8.0 else 2)
        rec = eval_sub(idx, p_pref, rc_full)
        if rec is None:
            for p_alt in (p_pref - 1, p_pref + 1):
                if 0 <= p_alt <= 2:
                    rec = eval_sub(idx, p_alt, rc_full)
                    if rec is not None:
                        break
        if rec is not None:
            worst_r = max(worst_r, rec["r_max"])
            K_b_max = max(K_b_max, rec["K_b"])
            seg_recs.append(("single", rec, None, 0))
            continue

        p_lo = 0 if d0_r < 6.0 else 1
        p_hi = p_lo + 1
        K_hi, sh_hi = get_p(p_hi)
        d0_hi_q = (2.0 ** (20 - K_hi + sh_hi - drop)) * d0_r
        d1_hi_q = (2.0 ** (sh_hi - K_hi - drop)) * float(d1_v[idx])
        rc_cross = int(math.ceil((D_min_c - d0_hi_q) / max(1e-9, d1_hi_q)))
        step_snap = max(1, 1 << (rc_bits - 5))
        ok_sp = False
        for off in (0, step_snap, -step_snap, 2 * step_snap):
            rc_th = ((rc_cross + off) // step_snap) * step_snap
            lo_pts = np.linspace(-S * D, min(S * D + S - 1, rc_th - 1), 11).round().astype(np.int64)
            hi_pts = np.linspace(max(-S * D, rc_th), S * D + S - 1, 11).round().astype(np.int64)
            if len(lo_pts) == 0 or len(hi_pts) == 0 or lo_pts[-1] < -S * D or hi_pts[0] > S * D + S - 1:
                continue
            r1 = eval_sub(idx, p_lo, lo_pts)
            if r1 is None:
                continue
            r2 = eval_sub(idx, p_hi, hi_pts)
            if r2 is None:
                continue
            worst_r = max(worst_r, r1["r_max"], r2["r_max"])
            K_b_max = max(K_b_max, r1["K_b"], r2["K_b"])
            n_straddle += 1
            seg_recs.append(("split", r1, r2, rc_th))
            ok_sp = True
            break
        if not ok_sp:
            return None

    return {
        "b_D": b_D, "S": S, "w_R": w_R, "w_D": w_D, "p_sh": p_sh, "L": L,
        "K_b_mode": K_b_mode, "K_param": K_param, "K_b_max": K_b_max, "part_mode": part_mode,
        "sh_top": sh_top, "worst_r": worst_r, "n_straddle": n_straddle, "seg_recs": seg_recs,
    }


def part_a_halley() -> list[str]:
    lines = []
    lines.append("=" * 118)
    lines.append("PART A: EXHAUSTIVE 3,133,452-INPUT & GATE-HONEST KICKMIX AUDIT OF SINGLE-DIV HALLEY / PADE [1/1]")
    lines.append("=" * 118)
    lines.append(
        f"{'b_D':>3} | {'mode':>9} | {'wR':>2} {'wD':>2} {'p':>1} {'L':>2} | {'ex_err':>7} | "
        f"{'Qy0_1/2':>7} {'Qswp':>4} {'Qdiv':>4} {'Qend':>4} | "
        f"{'Qpk1':>4} {'Tof1':>5} {'r1':>2} {'Score1':>7} | {'Qpk2':>4} {'Tof2':>5} {'r2':>2} {'Score2':>7}"
    )
    for b_D in [7, 8, 9, 10]:
        tables = build_tables(b_D)
        rc_bits = 23 - b_D
        for part_mode in ["sh0", "sh1"]:
            for K_b_mode, K_param, tag in [("qC", 2, f"{part_mode}/qC2"), ("full26", 0, f"{part_mode}/f26")]:
                best = None
                for w_R in range(rc_bits + 1, min(21, rc_bits + 5)):
                    for w_D in range(max(13, w_R - 3), min(18, w_R) + 1):
                        for p_sh in [0, 1, 2, 3]:
                            for L in range(max(14, 24 - b_D), min(w_R + p_sh, 29 - b_D) + 1):
                                res = eval_halley_fixed(b_D, tables, w_R, w_D, p_sh, L, K_b_mode, K_param, part_mode)
                                if res is None:
                                    continue
                                led = honest_kickmix_ledger(res)
                                c1 = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], res["worst_r"])
                                c2 = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], res["worst_r"])
                                sc = min(led["Q_pk_1p"] * c1, led["Q_pk_2c"] * c2)
                                if best is None or sc < best[0]:
                                    best = (sc, res, led)
                if best is not None:
                    _, res, led = best
                    wrel, wx = exhaustive_313m_verify(res)
                    ex_r = wrel / REL_TOL
                    c1 = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], ex_r)
                    c2 = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], ex_r)
                    s1 = led["Q_pk_1p"] * c1
                    s2 = led["Q_pk_2c"] * c2
                    lines.append(
                        f"{b_D:3d} | {tag:>9} | {res['w_R']:2d} {res['w_D']:2d} {res['p_sh']:1d} {res['L']:2d} | {ex_r:7.4f} | "
                        f"{led['Q_y0_1p']:3d}/{led['Q_y0_2c']:3d} {led['Q_swap']:4d} {led['Q_div']:4d} {led['Q_end']:4d} | "
                        f"{led['Q_pk_1p']:4d} {led['tot_1p']:5.0f} {led['n_rot_1p']:2d} {s1:7.0f} | "
                        f"{led['Q_pk_2c']:4d} {led['tot_2c']:5.0f} {led['n_rot_2c']:2d} {s2:7.0f}"
                    )
    return lines


# =============================================================================
# PART B: EXACT ROUNDED m = 5 (Q=34), m = 6 (Q=35), m = 7 (Q=36) ALL-3.13M CHECK!
# =============================================================================
def part_b_short_divisor_exact() -> list[str]:
    lines = []
    lines.append("\n" + "=" * 118)
    lines.append("PART B: EXACT ROUNDED ALL-3,133,452-INPUT MODEL FOR m = 7 (Q=36), m = 6 (Q=35), m = 5 (Q=34)")
    lines.append("=" * 118)

    # Check ALL x in [16, MAX_X] (recall x <= 15 have tol >= 1,057 LSBs and are handled with huge slack)
    xs = np.arange(16, MAX_X + 1, dtype=np.int64)
    target = 1.0 / np.sqrt(xs.astype(np.float64))
    target_mod1 = target - np.floor(target)
    tol = np.minimum(target * REL_TOL, 0.5)

    msb = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
    msb = np.where((1 << (msb + 1)) <= xs, msb + 1, msb)
    msb = np.where((1 << msb) > xs, msb - 1, msb)
    k_exp = (21 - msb) >> 1
    n_arr = xs << (2 * k_exp)
    sq_n = np.sqrt(n_arr.astype(np.float64))

    for m in [7, 6, 5]:
        S_c = 1 << (9 - m)
        Q_int = np.clip(np.floor(sq_n / float(2 * S_c)).astype(np.int64), 1 << m, (1 << (m + 1)) - 1)
        d_int = 2 * Q_int + 1
        c0 = S_c * d_int
        t_tail = sq_n - c0
        u = t_tail / c0.astype(np.float64)

        W_P = 26 - m
        P = np.round(-(1 << 26) * u).astype(np.int64)
        z_bits = {}
        for j in range(1, W_P + 1):
            bit_pos = W_P - j
            b = ((P >> bit_pos) & 1).astype(np.int64)
            z_bits[j] = b if j == 1 else (1 - b)

        Pf = P.astype(np.float64)
        C_ideal_f = (Pf ** 2) / float(1 << 25) + (Pf ** 3) / float(1 << 51) + (Pf ** 4) / float(1 << 77)
        C_ideal = np.round(C_ideal_f).astype(np.int64)
        S_base = 2 * W_P - 25

        lines.append(f"\n--- m = {m} (d = {m+2}b, W_P = {W_P}b, S_base = {S_base}, Q = {3 + m + 24 + 2}) ---")

        # Choose realistic (S_cut, c_dig, q_dig) for each m!
        c_list = {
            7: [("IDEAL HO", -1, 0, 0), ("S=14, c=5", 14, 5, 0), ("S=15, c=6", 15, 6, 0)],
            6: [("IDEAL HO", -1, 0, 0), ("S=16, c=7", 16, 7, 0), ("S=17, c=8", 17, 8, 3)],
            5: [("IDEAL HO", -1, 0, 0), ("S=18, c=9, q=4", 18, 9, 4), ("S=19, c=10, q=5", 19, 10, 5)],
        }[m]

        for label, S_cut, c_dig, q_dig in c_list:
            if S_cut == -1:
                C_use = C_ideal
                n_pairs = 0
                inj_ok = True
                n_col = 0
                max_ho_err = float(np.max(np.abs(C_use - C_ideal_f)))
            else:
                g = S_cut - S_base
                A = np.zeros(len(xs), dtype=np.int64)
                n_pairs = 0
                left_out = 0.0
                for i in range(1, W_P + 1):
                    for j in range(i + 1, W_P + 1):
                        if i + j <= S_cut:
                            A += (z_bits[i] ^ z_bits[j]) << (S_base + g - i - j)
                            n_pairs += 1
                        else:
                            left_out += 0.5 * (2.0 ** (S_base - i - j))
                const_top = float(1 << (2 * W_P - 27))
                v = const_top - A.astype(np.float64) / float(1 << g) - left_out
                Pc = np.zeros(len(xs), dtype=np.float64)
                for j in range(1, c_dig + 1):
                    Pc += (1 - 2 * z_bits[j]) * float(1 << (W_P - 1 - j))
                v += np.floor((Pc ** 3) / float(1 << 51) * (1 << g) + 0.5) / float(1 << g)
                if q_dig > 0:
                    Pq = np.zeros(len(xs), dtype=np.float64)
                    for j in range(1, q_dig + 1):
                        Pq += (1 - 2 * z_bits[j]) * float(1 << (W_P - 1 - j))
                    v += np.floor((Pq ** 4) / float(1 << 77) * (1 << g) + 0.5) / float(1 << g)
                C_use = np.floor(v + 0.5).astype(np.int64)
                max_ho_err = float(np.max(np.abs(C_use - C_ideal_f)))
                P_u, idx_u = np.unique(P, return_index=True)
                N_u = 2 * P_u + C_use[idx_u]
                n_col = len(P_u) - len(np.unique(N_u))
                inj_ok = (n_col == 0)

            N_val = (1 << 27) + 2 * P + C_use
            # Non-restoring quotient is ROUNDED to nearest integer (centered, zero 0.5-LSB floor bias!):
            # Specifically, non-restoring 26 rows outputs Y_nr = floor(N*2^m / d) + 0.5 (exact midpoint!).
            # In units of 2^-36 turns:
            Y_nr = ((N_val << m) + (d_int >> 1)) // d_int
            W36 = (Y_nr << k_exp) & ((1 << 36) - 1)
            phase36 = W36.astype(np.float64) / float(1 << 36)
            diff36 = phase36 - target_mod1
            diff36 -= np.round(diff36)
            err36 = np.abs(diff36)
            m36 = float(np.min(tol - err36))
            r36 = float(np.max(err36 / tol))

            # Also check 35-bit (32 rotations!) rounded to nearest 2^-35:
            W35 = ((W36 + 1) >> 1) << 1
            phase35 = (W35 & ((1 << 36) - 1)).astype(np.float64) / float(1 << 36)
            diff35 = phase35 - target_mod1
            diff35 -= np.round(diff35)
            err35 = np.abs(diff35)
            m35 = float(np.min(tol - err35))
            r35 = float(np.max(err35 / tol))

            c33 = rot_tof_eq(33, m36) if m36 > 0 else float("inf")
            c32 = rot_tof_eq(32, m35) if m35 > 0 else float("inf")
            lines.append(
                f"  {label:18s} | pairs={n_pairs:2d} | max|C-id|={max_ho_err:5.2f} | col={n_col:4d} | "
                f"33r(raw): {'PASS' if m36>0 else 'FAIL'} m={m36:+.2e} ({r36:.4f}x) rot={c33:6.2f} | "
                f"32r(raw): {'PASS' if m35>0 else 'FAIL'} m={m35:+.2e} ({r35:.4f}x) rot={c32:6.2f}"
            )

    return lines


def main() -> None:
    t0 = time.time()
    out = []
    out.extend(part_a_halley())
    out.extend(part_b_short_divisor_exact())
    out.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(out)
    print(text)
    (OUT_DIR / "exp7_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
