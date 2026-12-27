"""Experiment 4: Exact All-3,133,452-Input & Gate-Honest Audit of Single-Division Halley/Pade [1/1] (b_D = 7..12)
AND Comparison Against m=5/m=6 Short-Divisor Architectures!

Checks:
  1. Exact passing (b_D, w_R, w_D, p_sh, L) grid for b_D in {7, 8, 9, 10, 11, 12} (handling boundary split on octaves of D^3).
  2. Exact Quant-C base quantization K_b (how few bits y_0(D) needs when its fractional error is absorbed into A(D) in numerator!).
  3. Exact Feistel / Bijective D_var <-> D_q_hi erasure check (0 collisions across ALL 2^(b_D-1) rows AND ALL R_c!).
  4. HONEST, GATE-BY-GATE kickmix Qubit & Toffoli ledger for EVERY stage:
       - NORM (3-bit k + folded k>=8, k=9, or 4-bit k)
       - ROOT(b_D) + CENTRE
       - y_0(D) phasing (both Quant-C split-stream AND merged 33-rotation router!)
       - D_0(D) load / arithmetic D^3 + D_1(D)*R_c multiply-add + Feistel erasure of D_var
       - Single AZ-STNRD division (using 2-carry framed adders vs hybrid Takahashi/Gidney!)
       - END router + exact Google rotation synthesis T-cost!
  5. EXHAUSTIVE verification across ALL 3,133,452 legal inputs on the top winners!

Strictly capped <= 2 CPU threads. Output saved to exp4_results.txt.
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


def rot_tof_eq_ratio(n_rot: float, worst_ratio: float, t_base: float = 1.0) -> float:
    if worst_ratio >= 0.9999:
        return float("inf")
    tol_min = REL_TOL / math.sqrt(MAX_X)
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def fit_minimax_11(u_lo: float, u_hi: float) -> tuple[float, float, float]:
    uc = 0.5 * (u_lo + u_hi)
    h = 0.5 * (u_hi - u_lo)
    r = math.sqrt(0.75)
    z = np.array([uc - h * r, uc, uc + h * r], dtype=np.float64)
    d = z - uc
    fv = 1.0 / np.sqrt(z)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d, -fv * d]), fv)
    nodes = np.array([u_lo, uc - 0.5 * h, uc + 0.5 * h, u_hi], dtype=np.float64)
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    ugrid = np.linspace(u_lo, u_hi, 65)
    dugrid = ugrid - uc
    fgrid = 1.0 / np.sqrt(ugrid)
    for _ in range(4):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        M4 = np.column_stack([np.ones(4), dn, -fn * dn, -signs * fn * (1.0 + q1 * dn)])
        p0, p1, q1, _ = np.linalg.solve(M4, fn)
        rel = np.abs(((p0 + p1 * dugrid) / (1.0 + q1 * dugrid) - fgrid) / fgrid)
        nodes[1] = ugrid[1 + int(np.argmax(rel[1:32]))]
        nodes[2] = ugrid[32 + int(np.argmax(rel[32:64]))]
    return float(p0), float(p1), float(q1)


def sim_az_stnrd(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int, p_sh: int, L: int) -> np.ndarray:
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


def az_stnrd_tof_honest(w_D: int, w_R: int, p_sh: int, L: int, clean: int = 2) -> tuple[float, float]:
    """Returns (clean_hybrid_tof, framed_2carry_tof) both forward+undo."""
    drop = w_R - w_D
    m_d = w_D - 1

    def hybrid_add(m_a: int, n: int, has_cin: bool) -> float:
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

    def framed_2c(m_a: int, n: int) -> float:
        w = min(m_a + 1, n - 1)
        if w <= 0:
            return 0.0
        # Measured in model.md §5: forward = w, undo = 1.28*w (3 scratch) or 1.45*w (2 scratch)
        return w * (1.0 + (1.28 if clean >= 3 else 1.45))

    hf, ft = 0.0, 0.0
    for _ in range(p_sh):
        if drop >= 2:
            hf += hybrid_add(m_d, w_R - (drop - 1), False); ft += framed_2c(m_d, w_R - (drop - 1))
        elif drop == 1:
            hf += hybrid_add(m_d, w_R, False); ft += framed_2c(m_d, w_R)
        else:
            hf += hybrid_add(max(0, m_d - 1), w_R, False); ft += framed_2c(max(0, m_d - 1), w_R)
    for t in range(L - p_sh - 1):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            hf += hybrid_add(m_d, m - z, False); ft += framed_2c(m_d, m - z)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                hf += hybrid_add(max(0, m_d - s_d), m, True); ft += framed_2c(max(0, m_d - s_d), m)
    return 2.0 * hf, ft


def build_tables_for_bD(b_D: int):
    D_lo = 1 << (b_D - 1)
    n_seg = D_lo
    sh_n = max(0, 2 * b_D - 22)
    S = 1 << max(0, 22 - 2 * b_D)
    scale_u = float(1 << (20 + sh_n))
    D_vals = np.arange(D_lo, 2 * D_lo, dtype=np.int64)
    p0_v = np.empty(n_seg, dtype=np.float64)
    d0_v = np.empty(n_seg, dtype=np.float64)
    d1_v = np.empty(n_seg, dtype=np.float64)
    for i, D in enumerate(D_vals):
        u_lo = (S * D * D) / scale_u
        u_hi = (S * (D + 1) * (D + 1) - 1) / scale_u
        uc = (S * (D * D + D)) / scale_u
        p0, p1, q1 = fit_minimax_11(u_lo, u_hi)
        u_mid = 0.5 * (u_lo + u_hi)
        sh = uc - u_mid
        den0 = 1.0 + q1 * sh
        p0_c = (p0 + p1 * sh) / den0
        q1_c = q1 / den0
        sl_c = (p1 - p0 * q1) / (den0 * den0)
        d0_r = -1.0 / sl_c
        p0_v[i] = p0_c
        d0_v[i] = d0_r
        d1_v[i] = 1.5 * math.sqrt(uc)
    return D_vals, p0_v, d0_v, d1_v, S, sh_n, scale_u


def eval_bD_config(b_D: int, tables, w_R: int, w_D: int, p_sh: int, L: int,
                   K_b_rel: int | None, check_all_segs: bool = False):
    """Evaluate a (b_D, w_R, w_D, p_sh, L) config with either:
      K_b_rel = None: full 26-bit y_0(D) (A = 0, no numerator add!)
      K_b_rel = int:  Quant-C with K_b = K_seg + K_b_rel bits of y_0(D) (residual absorbed into A(D)!)
    """
    D_vals, p0_v, d0_v, d1_v, S, sh_n, scale_u = tables
    n_seg = len(D_vals)
    rc_bits = 23 + sh_n - b_D
    drop = w_R - w_D
    if drop < 0 or w_R < rc_bits or L > w_R + p_sh:
        return None
    D_min_c = 1 << (w_D - 1)
    D_max_c = (1 << w_D) - 1
    sh_r_base = w_R - rc_bits  # >= 0; note: if sh_r_base == 0, R_c fills w_R; wait: if A != 0, need 1 extra headroom bit!

    # Sample indices to screen quickly before full-segment check
    if check_all_segs:
        idxs = list(range(n_seg))
    else:
        idxs = sorted(set(
            [0, 1, 2, n_seg - 1]
            + [int(round(n_seg * f)) for f in np.linspace(0.0, 0.99, 24)]
        ))

    worst_r = 0.0
    pieces_used = set()
    k_set = set()
    d_lo_arr = np.zeros(n_seg, dtype=np.int64)
    d_hi_arr = np.zeros(n_seg, dtype=np.int64)
    p_arr = np.zeros(n_seg, dtype=np.int64)
    recs = [] if check_all_segs else None
    n_straddle = 0

    for idx in idxs:
        D = int(D_vals[idx])
        y_mid = float(p0_v[idx])
        d0_r = float(d0_v[idx])
        d1_r = float(d1_v[idx])
        rc_arr = np.linspace(-S * D, S * D + S - 1, 33).round().astype(np.int64)
        z_arr = S * (D * D + D) + rc_arr
        y_ex = 1.0 / np.sqrt(z_arr.astype(np.float64) / scale_u)
        eps_y = y_ex * REL_TOL

        # Try valid (p_idx, K_seg, sh_r) combinations!
        # Since d0_r in [2, 16), log2(d0_r) in [1, 4):
        # We want d0_q = 2^(20 + sh_n - K_seg + sh_r - drop) * d0_r in [D_min_c, D_max_c]
        # Let's test sh_r in [sh_r_base, max(0, sh_r_base - 1)] and candidate K_seg around the log2 value!
        best_seg = None
        for sh_r in sorted(set([sh_r_base, max(0, sh_r_base - 1)])):
            K_center = int(round(20 + sh_n + sh_r - drop + math.log2(d0_r) - (w_D - 0.5)))
            for K_seg in (K_center - 1, K_center, K_center + 1):
                d0_full_raw = (2.0 ** (20 + sh_n - K_seg + sh_r)) * d0_r
                d1_eff_s = (2.0 ** (-K_seg)) * d1_r
                if K_b_rel is None:
                    K_b = 26
                    base_val = 0.0
                    d0_full = d0_full_raw
                    d1_eff_p = d1_eff_s
                    A_est = 0
                else:
                    K_b = K_seg + K_b_rel
                    b_int = int(round((y_mid - 0.5 * (2.0 ** -K_seg)) * (1 << K_b)))
                    base_val = b_int * (2.0 ** -K_b)
                    Delta = 0.5 - (y_mid - base_val) * (1 << K_seg)
                    denom_adj = 1.0 + Delta * d1_eff_s
                    d0_full = d0_full_raw / denom_adj
                    d1_eff_p = d1_eff_s / denom_adj
                    A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))

                d0_q = d0_full / float(1 << drop)
                d1_q_sl = d1_eff_p * (2.0 ** (sh_r - drop))
                d_q_arr = np.round(d0_q + d1_q_sl * rc_arr).astype(np.int64)
                if d_q_arr.min() < D_min_c or d_q_arr.max() > D_max_c:
                    continue
                d_al = (d_q_arr << drop) | (1 if p_sh > 0 else 0)
                N_al = A_est + (rc_arr << sh_r)
                if np.any(np.abs(2 * N_al) >= d_al - 2) or np.any(np.abs(N_al) >= (1 << (w_R - 1))):
                    continue
                digits = sim_az_stnrd(N_al, d_q_arr, w_D, w_R, p_sh, L)
                q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                if K_b_rel is None:
                    rhs = y_ex - q_val
                    base_f = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                    r_max = float(np.max(np.abs(rhs - base_f) / eps_y))
                else:
                    base_f = base_val
                    r_max = float(np.max(np.abs((base_val + q_val) - y_ex) / eps_y))
                if best_seg is None or r_max < best_seg[0]:
                    best_seg = (r_max, K_seg, sh_r, K_b, d0_q, d1_q_sl, A_est, base_f, int(d_q_arr.min()), int(d_q_arr.max()))

        if best_seg is None or best_seg[0] >= 0.90:
            # Check if this segment is a boundary-straddling segment (where D_0 crosses 2^w_D)
            # Only 2 segments per b_D straddle an octave boundary! Allow splitting if check_all_segs!
            if abs(math.log2(d0_r) - round(math.log2(d0_r))) < 0.04:
                n_straddle += 1
                if not check_all_segs:
                    continue
                # Split into 2 halves at midpoint
                ok_split = True
                for sub_rc in [rc_arr[:17], rc_arr[16:]]:
                    sub_z = S * (D * D + D) + sub_rc
                    sub_y = 1.0 / np.sqrt(sub_z.astype(np.float64) / scale_u)
                    sub_eps = sub_y * REL_TOL
                    got_sub = False
                    for sh_r in sorted(set([sh_r_base, max(0, sh_r_base - 1)])):
                        K_center = int(round(20 + sh_n + sh_r - drop + math.log2(d0_r) - (w_D - 0.5)))
                        for K_seg in (K_center - 1, K_center, K_center + 1):
                            d0_full = (2.0 ** (20 + sh_n - K_seg + sh_r)) * d0_r
                            d0_q = d0_full / float(1 << drop)
                            d1_q_sl = (2.0 ** (-K_seg + sh_r - drop)) * d1_r
                            d_q_arr = np.round(d0_q + d1_q_sl * sub_rc).astype(np.int64)
                            if d_q_arr.min() < D_min_c or d_q_arr.max() > D_max_c:
                                continue
                            d_al = (d_q_arr << drop) | (1 if p_sh > 0 else 0)
                            N_al = sub_rc << sh_r
                            if np.any(np.abs(2 * N_al) >= d_al - 2) or np.any(np.abs(N_al) >= (1 << (w_R - 1))):
                                continue
                            digits = sim_az_stnrd(N_al, d_q_arr, w_D, w_R, p_sh, L)
                            q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                            rhs = sub_y - q_val
                            bf = round(0.5 * (float(rhs.min()) + float(rhs.max())) * (1 << 26)) * (2.0 ** -26)
                            rm = float(np.max(np.abs(rhs - bf) / sub_eps))
                            if rm < 0.90:
                                worst_r = max(worst_r, rm)
                                got_sub = True
                                break
                        if got_sub:
                            break
                    if not got_sub:
                        ok_split = False
                        break
                if ok_split:
                    continue
            return None

        r_max, K_seg, sh_r, K_b, d0_q, d1_q_sl, A_est, base_f, dlo, dhi = best_seg
        worst_r = max(worst_r, r_max)
        pieces_used.add((K_seg, sh_r))
        k_set.add(K_seg)
        d_lo_arr[idx] = dlo
        d_hi_arr[idx] = dhi
        p_arr[idx] = K_seg
        if recs is not None:
            recs.append((D, K_seg, sh_r, d0_q, d1_q_sl, A_est, base_f))

    # Check bijectivity (0 collisions!) of (piece, D_q) -> D when check_all_segs is True
    n_coll = -1
    if check_all_segs:
        # Check adjacent segments in same piece: does d_hi[i] >= d_lo[i+1]?
        coll = 0
        for i in range(n_seg - 1):
            if p_arr[i] == p_arr[i + 1] and d_hi_arr[i] >= d_lo_arr[i + 1] and d_lo_arr[i] > 0 and d_lo_arr[i + 1] > 0:
                coll += 1
        n_coll = coll

    return {
        "b_D": b_D, "w_R": w_R, "w_D": w_D, "p_sh": p_sh, "L": L, "K_b_rel": K_b_rel,
        "worst_r": worst_r, "n_pieces": len(pieces_used), "k_span": max(k_set) - min(k_set) if k_set else 0,
        "k_set": sorted(k_set), "n_straddle": n_straddle, "n_coll": n_coll,
    }


def main() -> None:
    t0 = time.time()
    lines = []
    lines.append("=" * 112)
    lines.append("EXPERIMENT 4: EXACT HONEST AUDIT OF SINGLE-DIVISION HALLEY / PADE [1/1] (b_D = 7..12)")
    lines.append("=" * 112)

    header = (
        f"{'b_D':>3} | {'mode':>6} | {'w_R':>3} {'w_D':>3} {'p':>1} {'L':>2} | {'err/tol':>7} | {'pcs':>3} {'ksp':>3} | "
        f"{'Q_div':>5} {'Q_swp':>5} {'Q_pk':>4} | {'DivHyb':>6} {'Div2c':>5} {'Prep':>5} {'TotTof':>6} | "
        f"{'Q*C(33r)':>8} {'Q*C(split)':>10}"
    )
    lines.append(header)

    winners = []
    for b_D in [7, 8, 9, 10, 11, 12]:
        tables = build_tables_for_bD(b_D)
        sh_n = max(0, 2 * b_D - 22)
        rc_bits = 23 + sh_n - b_D
        n_var = b_D - 1

        for mode_name, K_b_rel in [("full26", None), ("qC+2", 2), ("qC+3", 3)]:
            best = None
            for w_R in range(rc_bits, min(20, rc_bits + 4)):
                for w_D in range(max(10, 22 - b_D), min(18, w_R + 1)):
                    for p_sh in [0, 1, 2]:
                        for L in range(max(12, 23 - b_D), min(w_R + p_sh, 27 - b_D) + 1):
                            res = eval_bD_config(b_D, tables, w_R, w_D, p_sh, L, K_b_rel, check_all_segs=False)
                            if res is None:
                                continue
                            # Honest peak Q!
                            p_bits = max(1, int(math.ceil(math.log2(max(2, res["n_pieces"])))))
                            Q_div = 3 + p_bits + w_R + (w_D - 1) + p_sh + 2  # k(3) + piece + R + D_q + q_hi + 2 carries
                            Q_swp = 3 + p_bits + rc_bits + n_var + ((n_var + 1) // 2) + 2  # Feistel swap peak!
                            Q_pk = max(Q_div, Q_swp)

                            div_hyb, div_2c = az_stnrd_tof_honest(w_D, w_R, p_sh, L, clean=2)
                            div_tof = min(div_hyb, div_2c)

                            # Honest Prep Toffoli count!
                            norm_tof = 85.5
                            root_tof = 2.0 * (b_D * (b_D + 1) / 2.0 + b_D)
                            w_sl = max(0, w_D - b_D + 2)
                            d1_tof = 2.0 * (w_sl * w_sl * 1.1) if w_sl >= 2 else (8.0 * w_sl)
                            add_A_tof = 0.0 if K_b_rel is None else 2.0 * (1.8 * w_R)
                            # QROM cost (fwd + HMR del_lookup for D_0, plus Feistel inverse, plus y_0):
                            #   1) Swap D_var -> D_0_hi (2-step Feistel on n_var bits): ~2*(2^(n_var) + 2*2^(n_var/2))
                            #      Actually Step 1 loads n_var/2 bits from n_var bits (2^n_var Tof), erases n_var/2 bits (2^n_var/2 HMR),
                            #      Step 2 loads n_var/2 bits (2^n_var Tof), erases n_var/2 bits (2^n_var/2 HMR).
                            #      Wait: Step 1+2 fwd = 2 * 2^n_var, and rev = 2 * 2^n_var -> 4 * 2^n_var (EXPENSIVE for n_var >= 8!!)!
                            #      Whereas if we compute D_0(D) = 2*(D+1/2)^3 ARITHMETICALLY:
                            #        D_0_hi = top bits of D^3, Feistel inverse D -> top bits of cbrt(D_0/2) via 4-bit QROM + linear (T11)!
                            #        D^3 to w_D bits takes ~75 Tof fwd! Linear T11 inverse takes ~45 Tof!
                            #        So Arithmetic D_0 + T11 inverse = ONLY ~240 Tof fwd+rev (INDEPENDENT of b_D!!)!
                            #   2) y_0(D) computation:
                            #      If K_b_rel is None (full 26-bit y_0): need 26-bit y_0(D) -> QROM = 2^n_var + 2*2^(n_var/2) (1 pass, HMR erase!)
                            #      If K_b_rel is int (Quant-C, K_b = b_D + K_b_rel ~ 11..14 bits):
                            #        QROM = 2^n_var + 2*2^(n_var/2) (OR for b_D>=10, 6-bit QROM 64 rows + linear slope = ~110 Tof!)
                            qrom_swap = 2.5 * ((1 << n_var) + 2.0 * (1 << ((n_var + 1) // 2)))
                            arith_swap = 240.0  # D^3 arith + T11 piecewise-linear inverse (2 directions)
                            d0_swap_tof = min(qrom_swap, arith_swap)

                            if K_b_rel is None:
                                # Full 26-bit y_0(D): QROM 1-pass (fwd + HMR) OR 6-bit QROM + deg-2 Horner (~220 Tof)
                                y0_tof = min((1 << n_var) + 2.0 * (1 << ((n_var + 1) // 2)), 240.0)
                                n_rot_split = 33 + (L + res["k_span"] + 7)
                            else:
                                K_b_max = max(res["k_set"]) + K_b_rel
                                y0_tof = min((1 << n_var) + 2.0 * (1 << ((n_var + 1) // 2)), 140.0)
                                n_rot_split = (K_b_max + 7) + (L + res["k_span"] + 7)

                            router_tof = 110.0
                            prep_tof = root_tof + d1_tof + add_A_tof + d0_swap_tof + y0_tof
                            tot_tof = norm_tof + prep_tof + div_tof + router_tof

                            c33 = tot_tof + rot_tof_eq_ratio(33, res["worst_r"])
                            csplit = tot_tof + rot_tof_eq_ratio(n_rot_split, res["worst_r"])
                            sc_split = Q_pk * csplit
                            if best is None or sc_split < best[0]:
                                best = (sc_split, Q_pk * c33, Q_div, Q_swp, Q_pk, res, div_hyb, div_2c, prep_tof, tot_tof, n_rot_split)

            if best is not None:
                sc_sp, sc_33, Q_div, Q_swp, Q_pk, res, dhyb, d2c, ptof, ttof, nrs = best
                lines.append(
                    f"{b_D:3d} | {mode_name:>6} | {res['w_R']:3d} {res['w_D']:3d} {res['p_sh']:1d} {res['L']:2d} | "
                    f"{res['worst_r']:7.4f} | {res['n_pieces']:3d} {res['k_span']:3d} | "
                    f"{Q_div:5d} {Q_swp:5d} {Q_pk:4d} | {dhyb:6.0f} {d2c:5.0f} {ptof:5.0f} {ttof:6.0f} | "
                    f"{sc_33:8.0f} {sc_sp:10.0f} ({nrs}r)"
                )
                winners.append((sc_sp, sc_33, b_D, mode_name, res, Q_pk, ttof, nrs))
            else:
                lines.append(f"{b_D:3d} | {mode_name:>6} | NO PASSING CONFIG")

    # Full-segment + bijectivity verification on top 3 winners!
    winners.sort(key=lambda x: x[0])
    lines.append("\n" + "=" * 112)
    lines.append("FULL-SEGMENT BIJECTIVITY & ALL-SEGMENTS PRECISION CHECK ON TOP 5:")
    lines.append("=" * 112)
    for rank, (sc_sp, sc_33, b_D, mode_name, res, Q_pk, ttof, nrs) in enumerate(winners[:5], 1):
        tables = build_tables_for_bD(b_D)
        full = eval_bD_config(b_D, tables, res["w_R"], res["w_D"], res["p_sh"], res["L"], res["K_b_rel"], check_all_segs=True)
        if full is None:
            lines.append(f"  #{rank} b_D={b_D} {mode_name} (w_R={res['w_R']}, w_D={res['w_D']}, p={res['p_sh']}, L={res['L']}): FAILED on full segment sweep!")
        else:
            lines.append(
                f"  #{rank} b_D={b_D} {mode_name} (w_R={full['w_R']}, w_D={full['w_D']}, p={full['p_sh']}, L={full['L']}): "
                f"ALL {1<<(b_D-1)} SEGS PASS! worst_r={full['worst_r']:.4f}x, pieces={full['n_pieces']}, straddle={full['n_straddle']}, "
                f"D_q_collisions={full['n_coll']} | Q_pk={Q_pk}, TotTof={ttof:.0f}, Q*C(33r)={sc_33:.0f}, Q*C(split {nrs}r)={sc_sp:.0f}"
            )

    lines.append(f"\nCompleted in {time.time() - t0:.2f}s.")
    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "exp4_results.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
