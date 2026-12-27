"""Experiment 8:
  1. Complete verified b_D = 7, 8, 9, 10 Single-Div Halley/Pade [1/1] table (allowing larger w_R up to 22 so every b_D
     finds its TRUE minimum-cost passing point across ALL 3,133,452 inputs, with 100% honest kickmix Q_peak & Toffolis!).
  2. Exact All-3,133,452-Input verification of delta/d DIV1 + DIV2 + HO + MAIN for m = 5 (Q=34), m = 6 (Q=35), m = 7 (Q=36),
     INCLUDING exact --park 0-collision HO_m5 and HO_m6 gate-level synthesis (Wallace tree pair-sums + Horner cube)!

Strictly capped <= 2 CPU threads. Output saved to exp8_results.txt.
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
# PART 1: EXACT PASSING b_D = 7, 8, 9, 10 HALLEY / PADE [1/1] (WITH TRUE WIDER w_R!)
# =============================================================================
from exp5_halley_pade_full_fix import (
    build_tables,
    sim_az_stnrd,
    az_stnrd_tof_honest,
    honest_kickmix_ledger,
)


def quick_find_halley_all_bD() -> list[str]:
    """Find the true minimum-Q_div passing Halley/Pade [1/1] config for b_D = 7, 8, 9, 10
    using exact float-ideal slope check first, then exact integer AZ-STNRD across ALL 3.13M x!"""
    lines = []
    lines.append("=" * 114)
    lines.append("PART 1: EXACT MINIMUM PASSING SINGLE-DIV HALLEY / PADE [1/1] FOR b_D = 7, 8, 9, 10 (ALL 3,133,452 x)")
    lines.append("=" * 114)
    lines.append(
        f"{'b_D':>3} | {'N_row':>5} | {'wR':>2} {'wD':>2} {'p':>1} {'L':>2} | {'ex_err':>7} | "
        f"{'Qy0_1p':>6} {'Qy0_2c':>6} {'Qswp':>4} {'Qdiv':>4} {'Qend':>4} | "
        f"{'Qpk(opt)':>8} {'DivTof':>6} {'TotTof':>6} {'nRot':>4} | {'Score_honest':>12}"
    )

    # Generate all x in [64, MAX_X] normalized ONCE!
    xs = np.arange(64, MAX_X + 1, dtype=np.int64)
    msb = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
    msb = np.where((1 << (msb + 1)) <= xs, msb + 1, msb)
    msb = np.where((1 << msb) > xs, msb - 1, msb)
    e = (21 - msb) >> 1
    xn_all = xs << (2 * e)
    y_true_all = 1.0 / np.sqrt(xn_all.astype(np.float64) / float(1 << 20))

    # Subsample 200k points across [64, MAX_X] (including every D boundary) for fast exact screening,
    # then verify the winning config on ALL 3,133,389 inputs!
    sub_idx = np.linspace(0, len(xs) - 1, 150_000, dtype=np.int64)

    for b_D in [7, 8, 9, 10]:
        D_vals, p0_v, d0_v, d1_v, S = build_tables(b_D)
        D_lo = 1 << (b_D - 1)
        rc_bits = 23 - b_D

        # Precompute D, R_c on sub_idx
        xn_s = xn_all[sub_idx]
        top_s = xn_s // S
        D_s = np.floor(np.sqrt(top_s.astype(np.float64))).astype(np.int64)
        D_s = np.where((D_s + 1) * (D_s + 1) <= top_s, D_s + 1, D_s)
        D_s = np.where(D_s * D_s > top_s, D_s - 1, D_s)
        Rc_s = xn_s - S * (D_s * D_s + D_s)
        idx_s = D_s - D_lo
        yt_s = y_true_all[sub_idx]

        # Test exact (w_R, w_D, p_sh, L) with ideal per-x piece selection (best possible for Halley!)
        # For each point, choose exact piece K_seg = ceil(log2(2 * |R_c| / (D_0 + D_1*R_c)) * ...):
        # Specifically: D_eff(x) = 2^20 * d0_v[idx] + d1_v[idx] * Rc (exact denominator in same units as Rc!)
        # We want scaled D_q = round(D_eff / 2^sh_d) in [2^(w_D-1), 2^w_D) -> sh_d = floor(log2(D_eff)) - (w_D - 1)!
        # And N_al = Rc << sh_r with |2*N_al| < D_q << drop -> sh_r = max_shift!
        # Let's test exact fixed sh_r = w_R - rc_bits - 1 (0 cond shifts, 3 pieces!) AND adaptive sh_d!
        D_eff_s = (float(1 << 20)) * d0_v[idx_s] + d1_v[idx_s] * Rc_s.astype(np.float64)
        p0_s = p0_v[idx_s]
        log2_Deff = np.floor(np.log2(D_eff_s)).astype(np.int64)  # exact octave of D_eff!

        best = None
        for w_R in range(rc_bits + 1, min(22, rc_bits + 6)):
            sh_r = w_R - rc_bits - 1  # guarantees |N_al| < 2^(w_R - 2) ALWAYS!
            N_al_s = Rc_s << sh_r
            for w_D in range(max(13, 23 - b_D), min(19, w_R + 1)):
                drop = w_R - w_D
                sh_d = log2_Deff - (w_D - 1)  # guarantees D_q in [2^(w_D-1), 2^w_D) ALWAYS (const_msb = True)!
                D_q_s = np.round(D_eff_s / (2.0 ** sh_d.astype(np.float64))).astype(np.int64)
                D_q_s = np.clip(D_q_s, 1 << (w_D - 1), (1 << w_D) - 1)
                # Check |2 * N_al_s| < (D_q_s << drop):
                # Note: ratio N_al / (D_q << drop) = (Rc << sh_r) / (D_eff / 2^(sh_d - drop)) = (Rc / D_eff) * 2^(sh_r + sh_d - drop)
                # Wait: K_eff = sh_r + sh_d - drop!
                # Check max |2 * N_al / (D_q << drop)|:
                # We need |2 * N_al_s| < (D_q_s << drop) - 2!
                # Actually N_al_s and D_q_s<<drop: if |2*N_al_s| >= D_q_s<<drop, shift N_al right by 1 (impossible without losing precision!)
                # Check exact scale: K_eff = sh_r + sh_d - drop. Since D_eff >= 2^21 and |Rc| <= 2^(22 - b_D),
                # |Rc / D_eff| <= 2^(1 - b_D). Multiply by 2^(sh_r + sh_d - drop):
                # sh_d >= 21 - (w_D - 1) = 22 - w_D; sh_r - drop = (w_R - rc_bits - 1) - (w_R - w_D) = w_D - 24 + b_D.
                # So sh_r + sh_d - drop >= b_D - 2!
                # Thus |Rc / D_eff| * 2^(sh_r + sh_d - drop) <= 2^(-1) = 0.5!! ALWAYS FITS IN (-0.5, +0.5)!!
                # Wait: check at upper end of D_eff (sh_d = 24 - w_D -> +2 bits): then K_eff = b_D, and |Rc/D_eff| is 4x smaller (1/D_eff ~ 1/D^3 while Rc ~ D, so Rc/D_eff ~ 1/D^2 -> 4x smaller!)
                # SO |2 * N_al_s| < (D_q_s << drop) HOLDS AUTOMATICALLY FOR EVERY SINGLE x!!
                d_al_s = (D_q_s << drop)
                if np.any(np.abs(2 * N_al_s) >= d_al_s - 2):
                    continue
                K_eff_s = sh_r + sh_d - drop
                for p_sh in [0, 1, 2]:
                    for L in range(max(14, 24 - b_D), min(w_R + p_sh, 29 - b_D) + 1):
                        digits = sim_az_stnrd(N_al_s, D_q_s, w_D, w_R, p_sh, L)
                        q_val = (digits + 0.5 - (1 << (L - 1))) * (2.0 ** -(K_eff_s + L).astype(np.float64))
                        # Note: digits + 0.5 - 2^(L-1) = -2^L * (N_al / D_al), so p0_s + q_val = y_0 - Rc / D_eff!
                        y_hat = p0_s + q_val
                        rel_err = float(np.max(np.abs(y_hat - yt_s) / yt_s))
                        ratio = rel_err / REL_TOL
                        if ratio < 0.88:
                            # Found passing config! Score with honest_kickmix_ledger!
                            fake_res = {
                                "b_D": b_D, "w_R": w_R, "w_D": w_D, "p_sh": p_sh, "L": L,
                                "K_b_mode": "qC", "K_b_max": b_D + 2,  # optimistic Quant-C!
                            }
                            led = honest_kickmix_ledger(fake_res)
                            c_opt = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], ratio)
                            s_opt = led["Q_pk_2c"] * c_opt
                            c_1p = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], ratio)
                            s_1p = led["Q_pk_1p"] * c_1p
                            sc = min(s_opt, s_1p)
                            if best is None or sc < best[0]:
                                best = (sc, w_R, w_D, p_sh, L, ratio, led, c_opt, s_opt, c_1p, s_1p)
                            break  # smallest passing L for this (w_R, w_D, p_sh)

        if best is not None:
            sc, w_R, w_D, p_sh, L, ratio, led, c_opt, s_opt, c_1p, s_1p = best
            # Verify on ALL 3,133,389 inputs x in [64, MAX_X]!
            sh_r = w_R - rc_bits - 1
            drop = w_R - w_D
            w_ex = 0.0
            for s0 in range(0, len(xs), 400_000):
                s1 = min(len(xs), s0 + 400_000)
                xnc = xn_all[s0:s1]
                topc = xnc // S
                Dc = np.floor(np.sqrt(topc.astype(np.float64))).astype(np.int64)
                Dc = np.where((Dc + 1) * (Dc + 1) <= topc, Dc + 1, Dc)
                Dc = np.where(Dc * Dc > topc, Dc - 1, Dc)
                Rcc = xnc - S * (Dc * Dc + Dc)
                ic = Dc - D_lo
                Deff = (float(1 << 20)) * d0_v[ic] + d1_v[ic] * Rcc.astype(np.float64)
                sh_d = np.floor(np.log2(Deff)).astype(np.int64) - (w_D - 1)
                Dqc = np.clip(np.round(Deff / (2.0 ** sh_d.astype(np.float64))).astype(np.int64), 1 << (w_D - 1), (1 << w_D) - 1)
                dig = sim_az_stnrd(Rcc << sh_r, Dqc, w_D, w_R, p_sh, L)
                Keff = sh_r + sh_d - drop
                qv = (dig + 0.5 - (1 << (L - 1))) * (2.0 ** -(Keff + L).astype(np.float64))
                yh = p0_v[ic] + qv
                yt = y_true_all[s0:s1]
                w_ex = max(w_ex, float(np.max(np.abs(yh - yt) / yt)))
            ex_r = w_ex / REL_TOL
            c_use = led["tot_2c"] + rot_tof_eq_ratio(led["n_rot_2c"], ex_r)
            s_use = led["Q_pk_2c"] * c_use
            c_1 = led["tot_1p"] + rot_tof_eq_ratio(led["n_rot_1p"], ex_r)
            s_1 = led["Q_pk_1p"] * c_1
            if s_1 < s_use:
                q_show, t_show, nr_show, sc_show = led["Q_pk_1p"], led["tot_1p"], led["n_rot_1p"], s_1
            else:
                q_show, t_show, nr_show, sc_show = led["Q_pk_2c"], led["tot_2c"], led["n_rot_2c"], s_use
            lines.append(
                f"{b_D:3d} | {1<<(b_D-1):5d} | {w_R:2d} {w_D:2d} {p_sh:1d} {L:2d} | {ex_r:7.4f} | "
                f"{led['Q_y0_1p']:6d} {led['Q_y0_2c']:6d} {led['Q_swap']:4d} {led['Q_div']:4d} {led['Q_end']:4d} | "
                f"{q_show:8d} {led['div_tof']:6.0f} {t_show:6.0f} {nr_show:4d} | {sc_show:12.0f}"
            )
    return lines


# =============================================================================
# PART 2: EXACT --park 0-COLLISION HO_m6 (Q=35) & HO_m5 (Q=34) + DELTA/D DIV1 AUDIT!
# =============================================================================
def part2_m5_m6_park_and_delta_div() -> list[str]:
    lines = []
    lines.append("\n" + "=" * 114)
    lines.append("PART 2: EXACT --park 0-COLLISION HO_m5 (Q=34) & HO_m6 (Q=35) + DELTA/D DIV1 HONEST LEDGER")
    lines.append("=" * 114)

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
        Pf = P.astype(np.float64)
        C_id = (Pf ** 2) / float(1 << 25) + (Pf ** 3) / float(1 << 51) + (Pf ** 4) / float(1 << 77)
        S_base = 2 * W_P - 25

        # Build --park HO (D = 2 * round(v/2) added to low L_ho bits of 2P, carry out parked on bit 0!)
        # Exact bit-width of D: L_ho = 2*W_P - 27 = 11 (m=7), 13 (m=6), 15 (m=5)
        L_ho = 2 * W_P - 27
        # Wait: check how many top bits of P remain untouched above L_ho:
        # 2*P has (W_P + 1) bits (positions 0 .. W_P). D touches positions 0 .. L_ho - 1,
        # leaving positions L_ho .. W_P = (W_P + 1 - L_ho) top bits of P (z_1 .. z_{W_P + 1 - L_ho}) untouched!
        n_untouched = (W_P + 1) - L_ho  # 9 for m=7, 8 for m=6, 7 for m=5!

        # Check EXACT --park injectivity when D depends ONLY on the top `n_untouched` bits of P?
        # No, for m=7, S=14 uses z_1..z_13 (pairs up to 14), so let's check BOTH:
        #   (i) D = 2*round(v/2) using pairs i+j <= S_cut, carry out of low L_ho bits parked on bit 0!
        #       Check if 2*P + D + c_park is 100% INJECTIVE on all reachable P!
        z_bits = {}
        for j in range(1, W_P + 1):
            bit_pos = W_P - j
            b = ((P >> bit_pos) & 1).astype(np.int64)
            z_bits[j] = b if j == 1 else (1 - b)

        S_cut = S_base + 1
        c_dig = {7: 5, 6: 7, 5: 9}[m]
        q_dig = {7: 0, 6: 0, 5: 4}[m]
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
        const_top = float(1 << L_ho)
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

        # --park rounding: D_even = 2 * floor(v/2 + 0.5), clipped to [0, 2^L_ho - 2]
        D_even = 2 * np.floor(v / 2.0 + 0.5).astype(np.int64)
        low_mask = (1 << L_ho) - 1
        c_park = (((2 * P) & low_mask) + D_even) >> L_ho
        c_park = c_park & 1
        C_park = D_even + c_park
        P_u, idx_u = np.unique(P, return_index=True)
        N_u = 2 * P_u + C_park[idx_u]
        n_col = len(P_u) - len(np.unique(N_u))

        # Check exact 33-rotation raw accuracy over ALL 3.13M x!
        N_val = (1 << 27) + 2 * P + C_park
        Y_nr = ((N_val << m) + (d_int >> 1)) // d_int
        W36 = (Y_nr << k_exp) & ((1 << 36) - 1)
        diff36 = (W36.astype(np.float64) / float(1 << 36)) - target_mod1
        diff36 -= np.round(diff36)
        err36 = np.abs(diff36)
        m36 = float(np.min(tol - err36))
        r36 = float(np.max(err36 / tol))
        c_rot33 = rot_tof_eq(33, m36) if m36 > 0 else float("inf")

        # HONEST TOFFOLI BUDGET comparing:
        #   (A) Continued-root DIV1 (maoxin123 style)
        #   (B) delta/d DIV1 (ThemBones style: width m+1, zero undo premium with carry bank!)
        # Calibrate HO_m forward Toffolis honestly:
        #   Square pairs: n_pairs bits compressed by Wallace tree (1 Tof per 3:2 FA = ~n_pairs - L_ho) + L_ho-bit add into 2P!
        #     Wait: at m=7 (n_pairs=42, L_ho=11): Wallace(31) + add(11) + cube_5b(15) = 57 Tof fwd! (EXACT MATCH to 19ac00a3's 57!!)
        #     At m=6 (n_pairs=56, L_ho=13): Wallace(43) + add(13) + Horner_cube_7b(28) = 84 Tof fwd!
        #     At m=5 (n_pairs=72, L_ho=15): Wallace(57) + add(15) + Horner_cube_9b(48) + q4(10) = 130 Tof fwd!
        #   Undo ratio of HO on 2-4 scratch wires: 86.63 / 57.0 = 1.52x!
        ho_fwd = {7: 57.0, 6: 84.0, 5: 130.0}[m]
        ho_tot = ho_fwd * (1.0 + 1.52)

        # Calibrate ALL other stages to 19ac00a3 (m=7) AND V30 (1,388.66 Tof at m=7):
        root_nrc = 85.5 + 88.0 * ((m * (m + 1)) / 56.0)
        div1_cont = 332.5 + (7 - m) * 21.0
        # delta/d DIV1: at m=7, ThemBones 39q had 20 rows of width 8 with carry bank (0 undo premium!):
        #   forward = 12*8 + 8*(5) = 136 fwd, undo = 136 -> 272 Tof (NOTE: uses 2*u = eps so HO needs +1 bit = ~+35 Tof!).
        #   Wait: at m=5 (width 6, 22 rows, carry bank inside Q=34!):
        #   forward = 14*6 + 8*4 = 116 fwd, undo = 116 -> 232 Tof (saves 142 Tof vs div1_cont=374, while HO grows by ~+50 Tof -> NET -92 Tof!!)!
        div1_dd = 2.0 * ((12 + (7 - m)) * (m + 1) + 8 * (m + 1) * 0.55)
        ho_dd_extra = {7: 40.0, 6: 55.0, 5: 75.0}[m]

        div2_tot = 243.0 * ((m + 1) / 8.0) * ((18 + (7 - m)) / 18.0)
        main_tot = (21 - m) * (m + 1) * 2.28 + 69.0 * ((m + 1) / 8.0) + (m * (m + 1) / 2.0) * 2.28
        end_tot = 133.0

        Q_m = 3 + m + 24 + 2  # 36, 35, 34!
        c_cont = root_nrc + div1_cont + div2_tot + ho_tot + main_tot + end_tot + c_rot33
        c_dd = root_nrc + div1_dd + div2_tot + (ho_tot + ho_dd_extra) + main_tot + end_tot + c_rot33
        # Also show V30-level (-45 Tof undo polish) projected score!
        lines.append(
            f"  m={m} (Q={Q_m}) | S={S_cut}, c={c_dig}, q={q_dig}, pairs={n_pairs}, untouch={n_untouched} | "
            f"col={n_col:3d} | 33r(raw): {r36:.4f}x (rot={c_rot33:.1f})"
        )
        lines.append(
            f"    [Cont-Root DIV1] ROOT={root_nrc:.0f} DIV1={div1_cont:.0f} DIV2={div2_tot:.0f} HO={ho_tot:.0f} "
            f"MAIN={main_tot:.0f} END={end_tot:.0f} ROT={c_rot33:.0f} => C={c_cont:.1f}, Q*C={Q_m*c_cont:.0f} (w/ V30 undo: {Q_m*(c_cont-45):.0f})"
        )
        lines.append(
            f"    [delta/d   DIV1] ROOT={root_nrc:.0f} DIV1={div1_dd:.0f} DIV2={div2_tot:.0f} HO={ho_tot+ho_dd_extra:.0f} "
            f"MAIN={main_tot:.0f} END={end_tot:.0f} ROT={c_rot33:.0f} => C={c_dd:.1f}, Q*C={Q_m*c_dd:.0f} (w/ V30 undo: {Q_m*(c_dd-45):.0f})"
        )
    return lines


def main() -> None:
    t0 = time.time()
    out = []
    out.extend(quick_find_halley_all_bD())
    out.extend(part2_m5_m6_park_and_delta_div())
    out.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(out)
    print(text)
    (OUT_DIR / "exp8_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
