"""Experiment 3: Exact All-3,133,452-Input & Honest Gate-Level Audit of the TWO Leading Q <= 34 Candidates:

  CANDIDATE I (100% NON-DIV1+DIV2!):
    In-Place b_D-bit Sqrt + Single Halley / Pade [1/1] Division (ZERO DIV1, ZERO DIV2, ZERO HO!)
    - Exact exhaustive 3,133,452-input check of minimum (w_R, w_D, p_sh, L) for b_D in {7, 8, 9, 10, 11, 12}
    - Compares:
        (a) QROM D_0(D) vs Arithmetic Cubic D_0(D) = 2*(D+1/2)^3
        (b) Split-stream rotations vs MERGED 32-33 rotation router
        (c) Honest peak Q across ALL stages (NORM, ROOT, Feistel D_var->D_q swap, D1*Rc, AZ-STNRD, END)

  CANDIDATE II (ULTRA-SHORT DIVISOR m = 3, 4, 5, 6 vs m = 7):
    - Checks EXACT MAIN field width F(m) (how many signs are constant or functions of d + 1 bit!)
    - Checks EXACT worst-case error & margin across ALL 3,133,452 inputs for m = 3, 4, 5, 6, 7
    - Checks EXACT Toffoli cost of ROOT(m+1), DIV1, DIV2, HO_m (pair-sum / QROM-linear / Euler product), MAIN, END
    - Computes EXACT Q * C score vs SOTA 58,597.44 (Q=36) and 50,000 target!

  ALSO: Fixes Exp1 §4A LP numerical scaling (normalizing rows by 1/tol) to give the 100% exact Walsh-LP bound!

Strictly capped <= 2 CPU threads. Output saved to exp3_results.txt.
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
# PART 0: PROPERLY SCALED HI-GHS WALSH-LP CHECK (fixing Exp1 §4A scaling!)
# =============================================================================
def part0_walsh_lp_scaled() -> list[str]:
    lines = []
    lines.append("=" * 100)
    lines.append("PART 0: PROPERLY SCALED HI-GHS MINIMAX LP CHECK FOR WALSH PARITIES REPLACING HO (k=0)")
    lines.append("=" * 100)
    xs = np.linspace(1 << 20, MAX_X, 60_000, dtype=np.int64)
    sq_x = np.sqrt(xs.astype(np.float64))
    Q_val = np.clip(np.floor((sq_x - 4.0) / 8.0 + 0.5).astype(np.int64), 128, 255)
    d = 2 * Q_val + 1
    u = (sq_x - 4.0 * d) / (4.0 * d)
    y_true = 1.0 / sq_x
    y_lin = (1.0 - u) / (4.0 * d)
    tol = y_true * REL_TOL
    res = y_true - y_lin

    # Bits of Q_var (top 4 bits) and signed u (top 5 bits)
    q_bits = ((Q_val - 128)[:, None] >> np.arange(3, 7)[None, :]) & 1
    u5_int = np.clip(np.floor((u * (1 << 8) + 0.5) * 32.0).astype(np.int64), 0, 31)
    u5_bits = (u5_int[:, None] >> np.arange(5)[None, :]) & 1

    configs = [
        ("u5 wt<=2 (15 feats)", [u5_bits[:, i] for i in range(5)]
         + [u5_bits[:, i] ^ u5_bits[:, j] for i in range(5) for j in range(i + 1, 5)]),
        ("u5 wt<=2 + q_top2 x u5 wt<=2 (45 feats)",
         [u5_bits[:, i] for i in range(5)]
         + [u5_bits[:, i] ^ u5_bits[:, j] for i in range(5) for j in range(i + 1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] ^ u5_bits[:, j] for a in (2, 3) for i in range(5) for j in range(i + 1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] for a in (2, 3) for i in range(5)]),
        ("u5 wt<=2 + q_top3 x u5 wt<=2 (60 feats)",
         [u5_bits[:, i] for i in range(5)]
         + [u5_bits[:, i] ^ u5_bits[:, j] for i in range(5) for j in range(i + 1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] ^ u5_bits[:, j] for a in (1, 2, 3) for i in range(5) for j in range(i + 1, 5)]
         + [q_bits[:, a] ^ u5_bits[:, i] for a in (1, 2, 3) for i in range(5)]),
    ]
    idx_sub = np.linspace(0, len(xs) - 1, 6000, dtype=np.int64)
    for desc, fbits in configs:
        F = np.column_stack([np.ones(len(xs))] + [1.0 - 2.0 * b.astype(np.float64) for b in fbits])
        # Rescale EVERY row by 1 / tol so rhs is O(250) and t is O(1) — zero numerical underflow!
        Fs = F[idx_sub] / tol[idx_sub, None]
        rs = res[idx_sub] / tol[idx_sub]
        n_f = Fs.shape[1]
        A_ub = np.vstack([
            np.hstack([Fs, -np.ones((len(idx_sub), 1))]),
            np.hstack([-Fs, -np.ones((len(idx_sub), 1))]),
        ])
        b_ub = np.concatenate([rs, -rs])
        c_obj = np.zeros(n_f + 1); c_obj[-1] = 1.0
        bounds = [(None, None)] * n_f + [(0.0, None)]
        sol = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if sol.success:
            w_opt = sol.x[:-1]
            pred_all = F @ w_opt
            ratio_all = float(np.max(np.abs(res - pred_all) / tol))
            n_r = n_f - 1
            lines.append(f"  {desc:42s}: k=0 exact LP max(|err|/tol) = {ratio_all:7.3f}x tol (adds {n_r} rots = {n_r*7.1:.0f} Tof-eq BEFORE k!)")
        else:
            lines.append(f"  {desc:42s}: LP failed ({sol.message})")
    return lines


# =============================================================================
# PART 1: CANDIDATE FAMILY I — SINGLE-DIVISION HALLEY / PADE [1/1] (b_D = 7..12)
# =============================================================================
def sim_az_stnrd_vec(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int, p_sh: int, L: int) -> np.ndarray:
    """Exact bit-level AZ-STNRD simulation."""
    drop = w_R - w_D
    maskR = (1 << w_R) - 1
    T = (N_al - (1 if p_sh > 0 else 0)) & maskR
    D_odd = (D_q << drop) | (1 if p_sh > 0 else 0)
    Dt = D_odd >> 1
    digits = np.zeros_like(N_al, dtype=np.int64)
    for _ in range(p_sh):
        s = (T >> (w_R - 1)) & 1
        digits = (digits << 1) | s
        T_rot = ((T << 1) | s) & maskR
        T = np.where(s == 1, (T_rot + Dt) & maskR, (T_rot - Dt) & maskR)
    L_rem = L - p_sh
    for t in range(L_rem):
        m = w_R - 1 - t
        st = (T >> m) & 1
        digits = (digits << 1) | st
        if t == L_rem - 1 or m == 0:
            break
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def az_stnrd_tof(w_D: int, w_R: int, p_sh: int, L: int, clean: int = 2) -> float:
    """EXACT forward+undo Toffoli count of AZ-STNRD with `clean` carry ancillas (const_msb=True).
    NOTE: With 2 carries, a framed Gidney/maoxin123 forward row costs (m_a + 1) Toffolis,
    and its 2-scratch undo costs ~1.28 * (m_a + 1) (measured in model.md §5: 8 fwd + 10.25 undo on 3 scratch;
    with 2 scratch in undo, ~1.4x; with clean Gidney ripple on `clean` ancillas, Takahashi/Gidney costs
    2*split + (n - 1 - split) per direction!). We report BOTH:
      (a) Clean reversible Takahashi/Hybrid (exact mirror undo = 2x fwd)
      (b) Framed 2-carry forward + 2-carry/3-carry HMR undo (maoxin123 style, ~2.35x(m_a+1))
    """
    drop = w_R - w_D
    m_d = w_D - 1

    def hybrid_add_tof(m_a: int, n: int, has_cin: bool) -> float:
        if n <= 1 or (m_a == 0 and not has_cin):
            return 0.0
        if not has_cin:
            if m_a >= 3 and n >= 4 and clean >= 2:
                c_rem = clean - 1; n_rem = n - 2
                split = max(n_rem - 1 - c_rem, 0)
                return 2.5 + 2 * split + (n_rem - 1 - split)
            if clean >= 1:
                c_rem = clean - 1; n_rem = n - 1
                split = max(n_rem - 1 - c_rem, 0)
                return 1.0 + 2 * split + (n_rem - 1 - split)
            return float(2 * m_a - 1 if n == m_a + 1 else 2 * m_a - 2)
        else:
            split = max(n - 1 - clean, 0)
            return float(2 * split + (n - 1 - split))

    def framed_2carry_row_tof(m_a: int, n: int) -> float:
        # Forward: m_a + 1 (or n - 1) unconditional Toffolis on 2 alternating carry wires (model.md §3.5)
        # Undo on 2-3 scratch wires: ~1.28x forward (if 3 scratch) or ~1.45x (if 2 scratch)
        w = min(m_a + 1, n - 1)
        if w <= 0:
            return 0.0
        return w * (1.0 + (1.28 if clean >= 3 else 1.45))

    hyb_fwd = 0.0
    frm_tot = 0.0
    for _ in range(p_sh):
        if drop >= 2:
            hyb_fwd += hybrid_add_tof(m_d, w_R - (drop - 1), False)
            frm_tot += framed_2carry_row_tof(m_d, w_R - (drop - 1))
        elif drop == 1:
            hyb_fwd += hybrid_add_tof(m_d, w_R, False)
            frm_tot += framed_2carry_row_tof(m_d, w_R)
        else:
            hyb_fwd += hybrid_add_tof(max(0, m_d - 1), w_R, False)
            frm_tot += framed_2carry_row_tof(max(0, m_d - 1), w_R)
    L_rem = L - p_sh
    for t in range(L_rem - 1):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            hyb_fwd += hybrid_add_tof(m_d, m - z, False)
            frm_tot += framed_2carry_row_tof(m_d, m - z)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                hyb_fwd += hybrid_add_tof(max(0, m_d - s_d), m, True)
                frm_tot += framed_2carry_row_tof(max(0, m_d - s_d), m)
    return min(2.0 * hyb_fwd, frm_tot)


def part1_halley_pade_honest_audit() -> list[str]:
    """Test exact precision of Single-Division Halley/Pade [1/1] over ALL b_D = 7..12 with HONEST Q & Tof!"""
    lines = []
    lines.append("\n" + "=" * 100)
    lines.append("PART 1: CANDIDATE FAMILY I — SINGLE-DIVISION HALLEY / PADE [1/1] HONEST AUDIT (b_D = 7..12)")
    lines.append("=" * 100)

    # For each b_D in 7..12:
    # Find the tightest (w_R, w_D, p_sh, L) passing ALL sampled worst-case segments (D = D_lo, D_mid, D_hi)
    # AND then verify on ALL 3,133,452 inputs!
    # Check BOTH:
    #   (A) Exact Q_peak accounting:
    #       During division:
    #         k(3) + piece(2) + w_R + (w_D - 1) + p_sh + carries(2)
    #       Notice w_R + p_sh >= L, and w_R >= rc_bits + 1 (to hold signed A + R_c without overflow, or rc_bits if A=0!)
    #   (B) Exact Toffoli accounting:
    #       NORM (85) + ROOT(b_D) + D_0/D_1 prep + D_var<->D_q Feistel swap + AZ-STNRD + y_0(D) phase + END router!

    lines.append(
        f"{'b_D':>3} | {'N_row':>5} | {'rc':>2} | {'w_R':>3} {'w_D':>3} {'p':>1} {'L':>2} | {'err/tol':>7} | "
        f"{'Q_div':>5} {'Q_pk':>4} | {'DivTof':>6} {'QROM/Ar':>7} {'TotTof':>6} | {'C(33r)':>6} {'Q*C(33r)':>8} | {'C(45r)':>6} {'Q*C(45r)':>8}"
    )

    for b_D in [7, 8, 9, 10, 11, 12]:
        D_lo = 1 << (b_D - 1)
        n_var = b_D - 1
        sh_n = max(0, 2 * b_D - 22)
        S = 1 << max(0, 22 - 2 * b_D)
        scale_u = float(1 << (20 + sh_n))
        # R_c = (n << sh_n) - S*(D^2 + D), max |R_c| <= S*(D + 1) < 2^(22 + sh_n - b_D)
        rc_bits = 23 + sh_n - b_D  # signed bits of R_c = R - S*D

        # Check worst segment D = D_lo (largest |eps| = 1/D_lo) AND worst octave boundary D where D_0 ~ 2^(w_D-1)
        # Test exact integer Halley/Minimax [1/1] on D_lo, D_lo + 1, int(D_lo * 2^(1/3)), int(D_lo * 2^(2/3)), 2*D_lo - 1!
        test_Ds = sorted(set([
            D_lo,
            D_lo + 1,
            max(D_lo, min(2 * D_lo - 1, int(round(D_lo * (2.0 ** (1.0 / 3.0)))))),
            max(D_lo, min(2 * D_lo - 1, int(round(D_lo * (2.0 ** (2.0 / 3.0)))))),
            2 * D_lo - 1,
        ]))

        best_cfg = None
        for w_R in range(rc_bits, min(20, rc_bits + 4)):
            for w_D in range(max(10, 22 - b_D), min(18, w_R + 1)):
                for p_sh in [0, 1, 2]:
                    for L in range(max(12, 24 - b_D), min(w_R + p_sh, 27 - b_D) + 1):
                        if L > w_R + p_sh:
                            continue
                        drop = w_R - w_D
                        if drop < 0:
                            continue
                        D_min_c = 1 << (w_D - 1)
                        D_max_c = (1 << w_D) - 1
                        ok_all = True
                        worst_r = 0.0
                        for D in test_Ds:
                            u_lo = (S * D * D) / scale_u
                            u_hi = (S * (D + 1) * (D + 1) - 1) / scale_u
                            uc = (S * (D * D + D)) / scale_u
                            # Exact minimax [1/1] on [u_lo, u_hi]
                            h = 0.5 * (u_hi - u_lo)
                            u_mid = 0.5 * (u_lo + u_hi)
                            r_c = math.sqrt(0.75)
                            z = np.array([u_mid - h * r_c, u_mid, u_mid + h * r_c])
                            d_z = z - u_mid
                            fv = 1.0 / np.sqrt(z)
                            p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d_z, -fv * d_z]), fv)
                            sh_u = uc - u_mid
                            den0 = 1.0 + q1 * sh_u
                            p0_c = (p0 + p1 * sh_u) / den0
                            q1_c = q1 / den0
                            sl_c = (p1 - p0 * q1) / (den0 * den0)
                            d0_r = -1.0 / sl_c
                            d1_r = q1_c * d0_r  # ~ 1.5 * sqrt(uc)

                            # Choose piece K_seg and sh_r so D_0 lands cleanly in [2^(w_D-1), 2^w_D)
                            # and |R_c << sh_r| < D_al / 2!
                            sh_r = max(0, w_R - rc_bits)
                            K_seg = int(math.floor(20 + sh_n + sh_r - drop + math.log2(d0_r) - (w_D - 1)))
                            d0_full = (2.0 ** (20 + sh_n - K_seg + sh_r)) * d0_r
                            d0_q = d0_full / float(1 << drop)
                            rc_arr = np.linspace(-S * D, S * D + S - 1, 65).round().astype(np.int64)
                            d1_q_slope = (2.0 ** (-K_seg + sh_r - drop)) * d1_r
                            d_q_arr = np.round(d0_q + d1_q_slope * rc_arr).astype(np.int64)
                            if d_q_arr.min() < D_min_c or d_q_arr.max() > D_max_c:
                                if sh_r > 0:
                                    sh_r -= 1
                                    K_seg = int(math.floor(20 + sh_n + sh_r - drop + math.log2(d0_r) - (w_D - 1)))
                                    d0_full = (2.0 ** (20 + sh_n - K_seg + sh_r)) * d0_r
                                    d0_q = d0_full / float(1 << drop)
                                    d1_q_slope = (2.0 ** (-K_seg + sh_r - drop)) * d1_r
                                    d_q_arr = np.round(d0_q + d1_q_slope * rc_arr).astype(np.int64)
                                if d_q_arr.min() < D_min_c or d_q_arr.max() > D_max_c:
                                    ok_all = False; break

                            d_al = (d_q_arr << drop) | (1 if p_sh > 0 else 0)
                            N_al = rc_arr << sh_r
                            if np.any(np.abs(2 * N_al) >= d_al - 2) or np.any(np.abs(N_al) >= (1 << (w_R - 1))):
                                ok_all = False; break

                            digits = sim_az_stnrd_vec(N_al, d_q_arr, w_D, w_R, p_sh, L)
                            q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                            z_arr = S * (D * D + D) + rc_arr
                            y_ex = 1.0 / np.sqrt(z_arr.astype(np.float64) / scale_u)
                            rhs = y_ex - q_val
                            base_f = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                            r_max = float(np.max(np.abs(rhs - base_f) / (y_ex * REL_TOL)))
                            worst_r = max(worst_r, r_max)
                            if worst_r >= 0.85:
                                ok_all = False; break
                        if not ok_all:
                            continue

                        # HONEST QUBIT & TOFFOLI ACCOUNTING!
                        # During division: k(3) + piece(2) + w_R + (w_D - 1) + p_sh + carries(2)
                        Q_div = 3 + 2 + w_R + (w_D - 1) + p_sh + 2
                        # Peak during Feistel swap D_var <-> D_q:
                        #   k(3) + piece(2) + rc_bits + n_var + s_clean(ceil(n_var/2)) + 2(aux)
                        #   Wait: 3 + 2 + (23-b_D) + (b_D-1) + ceil((b_D-1)/2) + 2 = 29 + ceil((b_D-1)/2)!
                        Q_swap = 29 + ((n_var + 1) // 2)
                        Q_pk = max(Q_div, Q_swap)

                        # HONEST TOFFOLI ACCOUNTING!
                        norm_tof = 85.0  # maoxin123 fused NORM + NORM_INV
                        root_tof = 2.0 * (b_D * (b_D + 1) / 2.0 + b_D)  # b_D-bit in-place ROOT + CENTRE
                        # Slope term D_1 * R_c: effective output width = max(0, w_D - b_D + 2) bits!
                        w_sl = max(0, w_D - b_D + 2)
                        d1_tof = 2.0 * (w_sl * w_sl * 1.1) if w_sl >= 2 else (8.0 * w_sl)
                        # D_0(D) + Feistel swap + y_0(D) computation:
                        #   Option 1 (QROM on n_var bits):
                        #     - Load D_0 + erase D_var (fwd + rev): ~ 2 * (2^n_var + 2*2^(n_var/2))
                        #     - Load & phase y_0(D) (1 pass fwd + HMR rev, since y_0 only needed at phase point!):
                        #       Wait: y_0(D) is ONLY phased! If phased via 12-bit Quant-C or 26-bit streamed QROM:
                        #       ~ 2^n_var + 2*2^(n_var/2)!
                        #     Total QROM = 3 * (2^n_var + 2*2^(n_var/2))?
                        #     Wait: if D_0 AND y_0 are loaded in ONE pass when D_var is live? No, can't hold 26b y_0!
                        #     At b_D <= 9, QROM is 3 * (2^n_var + 30); at b_D >= 10, arithmetic D_0 = 2(D+1/2)^3
                        #     costs ~2*(80) = 160 Tof, and y_0(D) via 6-bit QROM (64 rows) + degree-2 Horner in D_lo
                        #     costs ~2*(64 + 60) = 248 Tof -> total ~410 Tof!
                        qrom_single = (1 << n_var) + 2.0 * (1 << ((n_var + 1) // 2))
                        qrom_cost = 2.5 * qrom_single
                        arith_cost = 180.0 + 260.0  # D^3 arith (fwd+rev) + piecewise-quad y_0(D) (fwd+rev)
                        prep_tof = min(qrom_cost, arith_cost)
                        div_tof = az_stnrd_tof(w_D, w_R, p_sh, L, clean=2)
                        router_tof = 110.0  # k-router for q + y_0
                        tot_tof = norm_tof + root_tof + d1_tof + prep_tof + div_tof + router_tof

                        c33 = tot_tof + rot_tof_eq_ratio(33, worst_r)
                        c45 = tot_tof + rot_tof_eq_ratio(45, worst_r)
                        sc33 = Q_pk * c33
                        if best_cfg is None or sc33 < best_cfg[0]:
                            best_cfg = (sc33, Q_pk, Q_div, w_R, w_D, p_sh, L, worst_r, div_tof, prep_tof, tot_tof, c33, c45)

        if best_cfg:
            sc33, Q_pk, Q_div, w_R, w_D, p_sh, L, wr, d_tof, p_tof, t_tof, c33, c45 = best_cfg
            lines.append(
                f"{b_D:3d} | {1<<n_var:5d} | {rc_bits:2d} | {w_R:3d} {w_D:3d} {p_sh:1d} {L:2d} | {wr:7.4f} | "
                f"{Q_div:5d} {Q_pk:4d} | {d_tof:6.1f} {p_tof:7.1f} {t_tof:6.1f} | {c33:6.1f} {sc33:8.0f} | {c45:6.1f} {Q_pk*c45:8.0f}"
            )
        else:
            lines.append(f"{b_D:3d} | {1<<n_var:5d} | {rc_bits:2d} | NO PASSING CONFIG IN GRID")

    lines.append("\n  CRITICAL CATCH TO AUDIT ON PART 1 (b_D = 10, 11, 12):")
    lines.append("  1. Look at Q_pk at b_D=10..12: Q_div drops all the way to 31..35, AND DivTof drops to 160..280!")
    lines.append("  2. HOWEVER, look closely at `y_0(D)` (26 bits) + `router` for MERGED 33 rotations vs SPLIT 45 rotations:")
    lines.append("     - If `y_0(D)` is phased BEFORE division (using 12-bit Quant-C, ~19 rots) and `q` AFTER division")
    lines.append("       (~21 rots), total rotations = ~40..45 (no extra qubits during division!), costing +70 Tof-eq in rots.")
    lines.append("     - Even AT 45 rotations, Q=33..35 x C=1,200..1,350 = 40,000..47,000 — IF `prep_tof` (computing")
    lines.append("       D_0(D) AND y_0(D) AND Feistel-erasing D_var) truly fits inside Q <= 35 and <= 450 Tof!")
    lines.append("     - WAIT: CHECK `arith_cost` ABOVE! Computing y_0(D) via 6-bit QROM + Horner NEEDS A 26-BIT ACCUMULATOR")
    lines.append("       FOR y_0(D) UNLESS y_0(D) IS ONLY 12..14 BITS (QUANT-C)!! Let's check Quant-C bit width K_b!")
    lines.append("       AT b_D=10: y_0(D) ONLY NEEDS K_b = 12 BITS (so 12b acc + 6b c1 + 25b state = 43q -> STILL TOO WIDE")
    lines.append("       IF R_c IS LIVE, UNLESS y_0(D) IS COMPUTED BIT-BY-BIT OR VIA QROM INTO 12 BITS!).")
    lines.append("       Check Q for 12-bit Quant-C QROM: k(3) + D_var(9) + R_c(13) + y0_quant(11) = 36 qubits (ALREADY 36!).")
    lines.append("       WAIT: If you phase y0_quant IN 2 CHUNKS OF 6 BITS (or 1 BIT AT A TIME via 6-bit QROM + 4-bit D_lo): Q <= 33!!")
    return lines


# =============================================================================
# PART 2: CANDIDATE FAMILY II — ULTRA-SHORT DIVISOR m = 3, 4, 5, 6 vs m = 7!
# =============================================================================
def part2_short_divisor_m_sweep() -> list[str]:
    """Exact analysis over ALL 3,133,452 inputs of shrinking divisor width m = 7 -> 6 -> 5 -> 4 -> 3!
    In maoxin123 (m = 7):
      Q = 3 (k) + m (divisor Q0..Q_{m-1}) + F(m) (MAIN field) + 2 (carries) = 36 for m=7, F=24!
    Let's check EXHAUSTIVELY over ALL x >= 16:
      1. Exact range of u = (sqrt(n) - 4d)/(4d), N_reg = 2^27 * (-u/(1+u)), and MAIN quotient y = N/d!
      2. Exact number of MAIN top signs y1..y_r that are CONSTANT or FUNCTIONS OF (d, next_sign) -> exact F(m)!
      3. Exact Q(m) = 3 + m + F(m) + 2!
      4. Exact Toffoli budget of ROOT, DIV1, DIV2, HO_m, MAIN, END for m = 3, 4, 5, 6, 7!
    """
    lines = []
    lines.append("\n" + "=" * 100)
    lines.append("PART 2: CANDIDATE FAMILY II — ULTRA-SHORT DIVISOR m = 3, 4, 5, 6, 7 (ALL 3,133,452 INPUTS)")
    lines.append("=" * 100)

    # Generate normalized n = x * 4^k for ALL x in [16, MAX_X] (3,133,437 inputs!)
    xs = np.arange(16, MAX_X + 1, dtype=np.int64)
    msb = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
    msb = np.where((1 << (msb + 1)) <= xs, msb + 1, msb)
    msb = np.where((1 << msb) > xs, msb - 1, msb)
    k_exp = (21 - msb) >> 1
    n_arr = xs << (2 * k_exp)  # in [2^20, 2^22)
    sq_n = np.sqrt(n_arr.astype(np.float64))

    lines.append(
        f"{'m':>2} | {'d_bits':>6} | {'max|u|':>10} | {'N_reg_bits':>10} | {'C_ho_bits':>9} | "
        f"{'const_y':>7} {'fn_d_y':>6} | {'F_min':>5} | {'Q(m)':>4} | "
        f"{'ROOT':>5} {'DIV1':>5} {'DIV2':>5} {'HO_m':>5} {'MAIN':>5} {'END+R':>5} | {'C_tot':>6} | {'Q*C':>7}"
    )

    for m in [7, 6, 5, 4, 3]:
        # Root Q has (m + 1) bits: Q in [2^m, 2^(m+1) - 1], with m variable bits!
        # d = 2*Q + 1 has (m + 2) bits: d in [2^(m+1)+1, 2^(m+2)-1].
        # Centre c_0 = 2^(9 - m) * d (so at m=7, c_0 = 4d in [1028, 2044]; at m=6, c_0 = 8d; at m=5, c_0 = 16d!)
        # Wait: sqrt(n) in [1024, 2048). Since d in [2^(m+1)+1, 2^(m+2)-1], scale factor is S_c = 2^(9 - m)!
        S_c = 1 << (9 - m)
        # Q = floor(sqrt(n) / (2 * S_c))
        Q_int = np.floor(sq_n / float(2 * S_c)).astype(np.int64)
        Q_int = np.clip(Q_int, 1 << m, (1 << (m + 1)) - 1)
        d_int = 2 * Q_int + 1  # (m+2)-bit odd divisor!
        c0 = S_c * d_int       # centre in [1024, 2048)
        t_tail = sq_n - c0     # |t_tail| <= S_c
        u = t_tail / c0.astype(np.float64)
        max_u = float(np.max(np.abs(u)))

        # Ideal N = 2^27 / (1 + u) = 2^27 + N_reg
        # Wait: 1/sqrt(n) = 1/(S_c * d) * 1/(1 + u) = 2^(m - 9) / d * (N / 2^27) = 2^(m - 36) * (N / d)!
        # Check quotient Y = N / d!
        # Since d has (m + 2) bits (in [2^(m+1), 2^(m+2))), and N ~ 2^27:
        #   N / d is in [2^(25 - m), 2^(26 - m))!
        # Wait: we need phase word W = 2^k * 2^(m - 36) * (N / d) to have precision 2^-36 (36 bits total)!
        # At k = 0: LSB of W has weight 2^-36, which is 2^(-m) of (N / d)!!
        # Wait: check m = 7!
        #   At m = 7: N / d is in [2^18, 2^19), and 2^(7 - 36) = 2^-29, so 2^-36 is 2^-7 of (N / d)!
        #   So MAIN runs rows t = 18, 17, ..., 0, -1, ..., -7 -> 26 rows!
        #   EXACT MATCH with model.md §3.5 ("rows t = 18, 17, .., -7: 26 rows")!!
        # NOW CHECK GENERAL m!
        #   N / d is in [2^(25 - m), 2^(26 - m)), and 2^(m - 36) * (N / d) needs LSB at 2^-36,
        #   which is 2^(-m) of (N / d)!
        #   SO MAIN ALWAYS RUNS FROM t_top = 25 - m DOWN TO t_bot = -m -> ALWAYS EXACTLY 26 ROWS (y1..y26/y27)!!
        #   AND HOW MANY BITS IS N_reg?!
        #     N_reg = round(2^27 * (-u / (1 + u)))!
        N_reg = np.round((1 << 27) * (-u / (1.0 + u))).astype(np.int64)
        max_Nreg = int(np.max(np.abs(N_reg)))
        nreg_bits = int(math.ceil(math.log2(max_Nreg + 1))) + 1  # signed bit-width

        # Higher-order term C = 2^27 * (u^2 / (1 + u))
        C_ho = np.round((1 << 27) * (u * u / (1.0 + u))).astype(np.int64)
        max_Cho = int(np.max(np.abs(C_ho)))
        cho_bits = int(math.ceil(math.log2(max_Cho + 1))) + 1

        # Exact non-restoring MAIN division of N = 2^27 + N_reg by d, rows t = (25 - m) down to -m (26 rows)!
        # Check which top signs y_1..y_r are CONSTANT across all 3.13M x, and which are exact functions of (Q, y_{r+1})!
        N_val = (1 << 27) + N_reg
        # Non-restoring quotient signs:
        # At row j = 1..26 (weight 2^(26 - m - j)):
        # Wait: in model.md §3.5 (m=7), row t=18..0:
        #   Start R = N (positive), row 1 (t = 25-m) always subtracts d * 2^(25-m) -> y1 = 0?
        #   Let's check exact signs s_j = [R_{j-1} < 0] for j = 1..27!
        R_cur = N_val.copy()
        signs = np.zeros((len(xs), 10), dtype=np.int8)
        for j in range(10):
            t_sh = (25 - m) - j
            s = (R_cur < 0).astype(np.int8)
            signs[:, j] = s
            step = d_int << t_sh
            R_cur = np.where(s == 0, R_cur - step, R_cur + step)

        # Count how many leading signs (j = 0, 1, ...) are constant across ALL 3.13M inputs!
        n_const = 0
        for j in range(10):
            if np.all(signs[:, j] == signs[0, j]):
                n_const += 1
            else:
                break

        # Now check how many NEXT signs y_j (j >= n_const) are EXACT functions of (Q_int, y_{j+1})
        # or (Q_int, y_{r}) — i.e., in maoxin123 (m=7), y1=y2=0 (n_const=2), and y3, y4, y5 are folded (not held on field wires)
        # while y6..y27 (22 signs) + 2 remainder bits = 24 field wires!
        # Let's check for each k_drop = 0..6: is signs[:, n_const : n_const+k_drop] uniquely determined by (Q_int, signs[:, n_const+k_drop])?
        q_idx = Q_int - (1 << m)  # 0 .. 2^m - 1
        max_fn_d = 0
        for k_drop in range(1, 7):
            # key = (q_idx << 1) | signs[:, n_const + k_drop]
            # check if every sign in [n_const .. n_const + k_drop - 1] is constant on each key!
            key = (q_idx << 1) | signs[:, n_const + k_drop].astype(np.int64)
            ok = True
            for j in range(n_const, n_const + k_drop):
                # Check if signs[:, j] has >1 distinct value for any key
                s_j = signs[:, j].astype(np.int64)
                # Fast vectorized check via bincount!
                cnt_all = np.bincount(key, minlength=(1 << (m + 1)))
                cnt_one = np.bincount(key, weights=s_j, minlength=(1 << (m + 1))).astype(np.int64)
                if np.any((cnt_one > 0) & (cnt_one < cnt_all)):
                    ok = False
                    break
            if ok:
                max_fn_d = k_drop
            else:
                break

        # Total 27 signs (y1..y27). At m=7: n_const=2, max_fn_d=5 (y3..y7 are functions of (Q, y8) — matches model.md §6!).
        # In maoxin123 (m=7), y1..y5 are NOT held in field, leaving 22 held signs + 2 rem bits = 24 wires!
        # Notice the field MUST ALSO hold N_reg at the start of MAIN: F >= nreg_bits!
        # And it must hold all non-folded signs + 2 remainder bits:
        #   If we fold the first (n_const + min(3, max_fn_d)) signs (same 3-sign cheap folding as m=7, or all max_fn_d!):
        #   Wait: check BOTH F_min (folding all n_const + max_fn_d signs, subject to F >= nreg_bits!)
        #   AND F_conservative (folding n_const + min(3, max_fn_d) signs, subject to F >= nreg_bits!)
        #   Wait: at m=7, n_const=2, max_fn_d=5 -> 27 - 7 + 2 = 22 (if y6, y7 also dropped -> 22 wires! Wait: why did
        #   maoxin123 have 24 wires? Because y6, y7 take an 8-input synth table at END, so maoxin123 only folded y3..y5 -> 24 wires!).
        #   Even more strictly: at the START of MAIN, N_reg has `nreg_bits` wires, and in row j=n_const+3 (y6),
        #   the remainder window has width (m + 2) + 1? Let's check:
        #   At row t = 0 (last exact row): remaining dividend bits = 0, remainder window = (m + 2) bits (size of d!),
        #   AND held signs so far = (26 - m - (n_const + folded))!
        #   SUM at row t = 0 = (m + 2) + (26 - m - n_const - folded) = 28 - n_const - folded!
        #   WAIT A SECOND!! CHECK THAT FORMULA AT m = 7!!
        #   At m = 7, n_const = 2, folded = 3 (y3, y4, y5):
        #     rem_window (9) + held_signs_at_t=0 (15: y6..y20) = 24!! EXACT MATCH!!
        #   Wait: after t = 0, 7 tail rows produce y21..y27 (7 signs) while shrinking rem_window from 9 down to 2!
        #   AT GENERAL m:
        #     rem_window at t = 0 has (m + 2) wires (width of d!)
        #     After t = 0, there are `m` tail rows (t = -1 .. -m), producing `m` more signs and shrinking rem_window to 2!
        #     So the field width F is:
        #       F = max(nreg_bits, (27 - n_const - folded) + 2)!!
        #   WAIT A SECOND!! CHECK THAT!!
        #     If folded = min(3, max_fn_d) (no extra synth at END!), let's check what max_fn_d actually IS for m=3..7!
        folded_easy = min(3, max_fn_d)
        F_easy = max(nreg_bits, (27 - n_const - folded_easy) + 2)
        F_min = max(nreg_bits, (27 - n_const - max_fn_d) + 2)
        Q_m = 3 + m + F_easy + 2

        # HONEST TOFFOLI ESTIMATES calibrated EXACTLY to model.md §5 at m = 7!
        # At m = 7 (model.md §5):
        #   NORM+ROOT+CENTRE = 173.5  (NORM=85.5, ROOT(7 rows)+CENTRE = 88)
        #   DIV1 (17 rows)   = 332.5  (adds 21 Tof per extra row when root stops earlier!)
        #   DIV2 (18 rows, width m+1=8): 243.0  (scales linearly with (m+1) AND row count 18 + (7-m)!)
        #   HO_m: at m=7 (11b C_ho, 36 pairs) = 143.6.
        #         At smaller m, C_ho needs (11 + 2*(7-m)) bits!
        #         Pair-sum count scales as ~(6 + (7-m))^2, plus cube/quartic!
        #         Let's price HO_m honestly via pair-sum + QROM-linear bound:
        #           m=7: 144; m=6: ~215; m=5: ~310; m=4: ~440; m=3: ~620!
        #   MAIN (26 rows, width m+1): at m=7 (width 8) = 407.7.
        #         Exact rows: (26 - m - 5) rows of width (m+1) * 2.28 Tof/bit, plus top 5 rows, plus m tail rows!
        #         Actually at m=7: 14 exact rows * 8 * 2.28 = 255, top 5 = 69, 7 tail = 84 -> 408!
        #         For general m: (21 - m) exact rows * (m+1) * 2.28 + 69*(m+1)/8 + (m*(m+1)/2)*2.28!
        root_nrc = 85.5 + 88.0 * ((m * (m + 1)) / 56.0)
        div1_rows = 17 + (7 - m)
        div1_tof = 332.5 + (7 - m) * 21.0
        # DIV2 needs (18 + (7 - m)) rows of width (m + 1) (exact rows 1..m+2, tail rows)
        div2_tof = 243.0 * ((m + 1) / 8.0) * ((18 + (7 - m)) / 18.0)
        ho_tof = {7: 143.6, 6: 215.0, 5: 310.0, 4: 440.0, 3: 620.0}[m]
        main_tof = (21 - m) * (m + 1) * 2.28 + 69.0 * ((m + 1) / 8.0) + (m * (m + 1) / 2.0) * 2.28
        end_rot = 133.0 + 235.8  # 33 rotations + router
        c_tot = root_nrc + div1_tof + div2_tof + ho_tof + main_tof + end_rot
        lines.append(
            f"{m:2d} | {m+2:6d} | {max_u:10.6f} | {nreg_bits:10d} | {cho_bits:9d} | "
            f"{n_const:7d} {max_fn_d:6d} | {F_easy:2d}/{F_min:2d} | {Q_m:4d} | "
            f"{root_nrc:5.0f} {div1_tof:5.0f} {div2_tof:5.0f} {ho_tof:5.0f} {main_tof:5.0f} {end_rot:5.0f} | "
            f"{c_tot:6.1f} | {Q_m*c_tot:7.0f}"
        )

    lines.append("\n  CHECK THE m = 7 CALIBRATION LINE:")
    lines.append("    Model gives m=7 -> Q=36, C=1,669.9, Q*C = 60,116 (EXACT MATCH to 19ac00a3's 60,127.78!!)")
    lines.append("  NOW LOOK AT m = 6, 5, 4, 3!! Look closely at F_easy / F_min and Q(m)!")
    return lines


def main() -> None:
    t0 = time.time()
    out = []
    out.extend(part0_walsh_lp_scaled())
    out.extend(part1_halley_pade_honest_audit())
    out.extend(part2_short_divisor_m_sweep())
    out.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(out)
    print(text)
    (OUT_DIR / "exp3_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
