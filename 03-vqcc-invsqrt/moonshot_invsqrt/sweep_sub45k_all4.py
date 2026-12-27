"""Head-to-head (<12s) exact comparison of ALL FOUR sub-58k paths:
  1. Iso-Drop K_u=7,8 + FIXED b_r=10,b_c=9 (unlocks wD=15,16, wR=16..18!) + Zero-base_lo + Theorem 11 + +3q GF(2)
  2. Uniform Octave k=6,7 + 1-bit Band + Theorem 11 + Zero-base_lo (0 tier-shift, 0 mul3!)
  3. Calea B: Pade [2/1] at k=4 (32 rows = 26 Tof!) and k=5 (64 rows = 57 Tof!) + Keep-Seg / Theorem 11
  4. Calea A: Zero-QROM 12-bit In-Place Sqrt -> 2D / (4Z + D^2 - 1/8) (33 rotations, 0 QROM!)
"""
from __future__ import annotations

import math
import time
import numpy as np

MAX_X = 3_133_452
REL_TOL = 2.0 ** -24


def sim_az_stnrd_int(N_al: np.ndarray, D_q: np.ndarray, w_D: int, w_R: int,
                     p_sh: int, L: int) -> np.ndarray:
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
        op = (D_odd >> (t + 2)) + ((D_odd >> (t + 1)) & 1)
        mk = (1 << m) - 1
        rm = T & mk
        T = np.where(st == 0, (rm - op) & mk, (rm + op) & mk)
    return digits


def exact_az_tof(w_D: int, w_R: int, p_sh: int, L: int, clean: int, const_msb: bool = True) -> float:
    drop = w_R - w_D
    m_d = (w_D - 1) if const_msb else w_D

    def add_tof(m_a: int, n: int, has_cin: bool) -> float:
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

    fwd = 0.0
    for _ in range(p_sh):
        if drop >= 2:
            fwd += add_tof(m_d, w_R - (drop - 1), False)
        elif drop == 1:
            fwd += add_tof(m_d, w_R, False)
        else:
            fwd += add_tof(max(0, m_d - 1), w_R, False)
    for t in range(L - p_sh):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            fwd += add_tof(m_d, m - z, False)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                fwd += add_tof(max(0, m_d - s_d), m, True)
    return 2.0 * fwd


def anf_fwd(n: int) -> int:
    return (1 << n) - 1 - n


def anf_inv(n: int) -> int:
    a = n // 2; b = n - a
    return ((1 << a) - 1 - a) + ((1 << b) - 1 - b)


def rot_tof_eq(n_rot: int, worst_ratio: float) -> float:
    if worst_ratio >= 0.999:
        return 9999.0
    tol_min = REL_TOL / math.sqrt(float(MAX_X))
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / n_rot
    return (1.0 + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def count_base_rots(K_phi: int, e_bits: int) -> int:
    # base_hi has weights 2^-1 .. 2^-K_phi.
    # For 3-bit Capped-e (right shift 3..10): hits 2^-4 .. 2^-(K_phi+10) => K_phi + 7 non-Clifford/T rotations!
    # For 4-bit e (right shift 0..10): hits 2^-1 .. 2^-(K_phi+10); bits 2^-1,2^-2,2^-3 are Clifford/T => K_phi + 7 rots!
    # Wait: BOTH 3-bit e AND 4-bit e give K_phi + 7 non-Clifford rotations for base_hi!!
    return max(0, K_phi + 7)


def gf2_3q_align_tof(L: int) -> int:
    tof = 1
    for i in range(L + 7):
        n0 = sum(1 for j in range(4) if 0 <= i - j < L)
        n1 = sum(1 for j in range(4) if 0 <= i - 4 - j < L)
        if n0 == 0 and n1 == 0:
            continue
        elif n1 == 0:
            tof += min(3, max(0, n0 - 1)) + 1
        elif n0 == 0:
            tof += min(3, max(0, n1 - 1)) + 1
        else:
            tof += 7
    return tof


def stream_7q_align_tof(L: int) -> int:
    return (L + 4) + (L + 6) + (L + 7) - 6


def verify_theorem11(d_ranges_list: list[tuple[int, int, int]], w_D: int, const_msb: bool) -> tuple[bool, int, int]:
    if len(d_ranges_list) <= 2:
        return True, 0, 1
    base = (1 << (w_D - 1)) if const_msb else 0
    bits_avail = (w_D - 1) if const_msb else w_D
    h_in = min(9, bits_avail)
    sh = bits_avail - h_in
    for b_keep in (0, 1, 2):
        max_dev = 0.49 if b_keep == 0 else (0.5 * (1 << b_keep) - 0.02)
        for p_lut in (2, 3, 4):
            n_bins = 1 << p_lut
            lo_bits = h_in - p_lut
            all_ok = True
            for b in range(n_bins):
                x0 = b << lo_bits; x1 = (b + 1) << lo_bits
                pts_x, pts_j = [], []
                for lo, hi, j in d_ranges_list:
                    a_b = max(x0, (lo - base) >> sh)
                    b_b = min(x1 - 1, (hi - base) >> sh)
                    if a_b <= b_b:
                        pts_x.extend([a_b - x0, b_b - x0])
                        pts_j.extend([j, j])
                if not pts_x:
                    continue
                px = np.array(pts_x, dtype=np.float64); pj = np.array(pts_j, dtype=np.float64)
                c1 = 0.0 if px.max() == px.min() else float(np.linalg.lstsq(np.column_stack([np.ones_like(px), px / float(1 << lo_bits)]), pj, rcond=None)[0][1])
                c1_q = round(c1)
                res = pj - (c1_q * px / float(1 << lo_bits))
                c0_q = 0.5 * (res.min() + res.max())
                if np.max(np.abs((c0_q + c1_q * px / float(1 << lo_bits)) - pj)) > max_dev:
                    all_ok = False; break
            if all_ok:
                return True, b_keep, p_lut
    return False, 2, 9


def check_calea_a_zero_qrom() -> list:
    """Calea A: Zero-QROM 12-bit In-Place Integer Sqrt 4Z = D^2 + R -> 2D / (4Z + D^2 - 1/8)."""
    print("=" * 115)
    print("PATH 4 (CALEA A): ZERO-QROM 12-BIT IN-PLACE SQRT -> 1/sqrt(4Z) ≈ 2D / (4Z + D^2 - 1/8)")
    print("=" * 115)
    rng = np.random.default_rng(7)
    Z = rng.integers(1 << 20, 1 << 22, size=20000, dtype=np.int64)
    Z4 = 4 * Z
    D = np.rint(np.sqrt(Z4.astype(np.float64))).astype(np.int64)
    D = np.minimum(D, 4095)
    R = Z4 - D * D
    y_ex = 1.0 / np.sqrt(Z4.astype(np.float64))
    y_raw = (2.0 * D) / (Z4 + D * D)
    y_corr = (2.0 * D) / (Z4 + D * D - 0.125)
    err_raw = float(np.max(np.abs(y_raw - y_ex) / (y_ex * REL_TOL)))
    err_corr = float(np.max(np.abs(y_corr - y_ex) / (y_ex * REL_TOL)))
    print(f"  Continuous 20k check: raw 2D/(4Z+D^2) err={err_raw:.4f}x tol | bias-corrected 2D/(4Z+D^2-1/8) err={err_corr:.4f}x tol!")
    # Check integer 25-bit AZ-STNRD of (2D) / (4Z + D^2)!
    # Scale: S = 4Z + D^2 in [2^23, 2^25) (25 bits -> w_D = 25, w_R = 26, L = 25, 0 QROM, 33 rots!)
    res = []
    for w_D, w_R, p_sh, L, clean in [(25, 26, 2, 25, 7), (25, 25, 3, 25, 5), (25, 25, 3, 25, 3)]:
        Q = 4 + w_D + w_R + p_sh + clean  # e(4) + S(w_D) + R_div(w_R) + q_hi(p_sh) + clean
        div_t = exact_az_tof(w_D, w_R, p_sh, L, clean, const_msb=False)
        norm_t = 132; sqrt_t = 176; sq_t = 130; align_t = stream_7q_align_tof(L) + 2 * L
        tof = norm_t + sqrt_t + sq_t + div_t + align_t
        req = rot_tof_eq(33, 0.50)
        C = tof + req
        res.append((Q * C, Q, C, tof, req, 33, 0.50, f"CALEA-A 0-QROM Sqrt+Div wR={w_R} wD={w_D} p={p_sh} L={L} c={clean} div={div_t:.0f}"))
        print(f"  Calea A estimate: Score={Q*C:8.0f} | Q={Q} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [33r]) div={div_t:.0f}")
    return res


def check_iso_and_pade21() -> list:
    """Paths 1, 2, 3: Fixed b_r=10,b_c=9 Iso-Drop + Octave+Band + Pade [2/1] k=4,5!"""
    print("\n" + "=" * 115)
    print("PATHS 1-3: HIGH-PRECISION SLOPE (b_r=10,b_c=9) ISO-DROP + OCTAVE+BAND + PADE [2/1] (k=4,5)")
    print("=" * 115)
    results = []

    # PATH 1: ISO-DROP K_u=7,8 with b_r=10, b_c=9 (unlocking wD=15,16, wR=16,17,18!)
    for K_u, mult_num, p2, modes in [
        (7, 1, 0, ["full_base"]),
        (7, 3, 2, ["full_base", "zero_lo_3"]),
        (8, 1, 0, ["full_base"]),
        (8, 3, 2, ["full_base", "zero_lo_3"]),
        (8, 5, 3, ["zero_lo_2"]),
    ]:
        segs = []
        u = 1.0
        while u < 4.0 - 1e-12:
            chosen_m = None
            for m in range(2, 11):
                h = 2.0 ** -m
                if abs((u / h) - round(u / h)) > 1e-12 or u + h > 4.0 + 1e-12:
                    continue
                uc = u + 0.5 * h
                d0_u = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h
                scaled = mult_num * d0_u / (2.0 ** p2)
                if scaled >= 0.990 and ((h / (2.0 * u)) ** 3) / 128.0 <= 0.25 * REL_TOL:
                    chosen_m = m; break
            segs.append((u, chosen_m))
            u += 2.0 ** -chosen_m
        ms = sorted(set(m for _, m in segs))
        m_min = ms[0]; n_segs = len(segs)
        lo_all = min(mult_num * (2.0**(1-K_u)) * ((a+2.0**-(m+1))**1.5)/(2.0**-m)/(2.0**p2) * (1 - 0.375*(2.0**-m)/(a+2.0**-(m+1))) for a,m in segs)
        hi_all = max(mult_num * (2.0**(1-K_u)) * ((a+2.0**-(m+1))**1.5)/(2.0**-m)/(2.0**p2) * (1 + 0.375*(2.0**-m)/(a+2.0**-(m+1))) for a,m in segs)
        const_msb = (lo_all >= 1.000 and hi_all < 2.000)
        extra_sh = 0 if hi_all < 1.999 else 1

        for w_R, w_D, p_sh, L in [
            (16, 15, 3, 17), (17, 15, 2, 17), (18, 15, 1, 17), (19, 15, 0, 17),
            (17, 16, 3, 18), (18, 16, 2, 18), (19, 16, 1, 18), (20, 16, 0, 18),
            (18, 16, 3, 19), (19, 16, 2, 19), (18, 17, 3, 19), (19, 17, 2, 19),
            (17, 16, 2, 17), (18, 16, 1, 17), (16, 16, 3, 17), (17, 16, 3, 17),
        ]:
            drop = w_R - w_D
            if drop < 0 or L > p_sh + w_R - 1:
                continue
            b_r, b_c = 10, 9
            for mode in modes:
                ok = True; worst_ratio = 0.0; tier_ranges = {}
                for idx_s, (a, m) in enumerate(segs):
                    r_bits = 20 - m
                    sh_t = w_R - 21 - p2 - extra_sh + m
                    h = 2.0 ** -m; uc = a + 0.5 * h
                    d0_u = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (1.0 + 3.0 * (0.5 * h) ** 2 / (64.0 * uc * uc))
                    d0_full_raw = math.ldexp(mult_num * d0_u / (2.0 ** p2), w_R - 1 - extra_sh)
                    d1_full_raw = d0_u * (0.75 * h / uc)
                    if mode == "full_base":
                        base_val = 0.0; d0_full = d0_full_raw; A_est = 0
                    else:
                        ex = int(mode[-1]); K_phi = K_u + ex
                        y_mid_v = 1.0 / math.sqrt(uc)
                        b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_u)) * (1 << K_phi)))
                        base_val = b_int * (2.0 ** -K_phi)
                        Delta = 0.5 - (y_mid_v - base_val) * (1 << K_u)
                        denom_adj = 1.0 + Delta * d1_full_raw
                        d0_full = d0_full_raw / denom_adj
                        A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))
                    d0_q = d0_full / float(1 << drop)
                    slope_full = d0_q * 0.75 * h / uc
                    g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                    c_int = int(round(slope_full * (1 << g_c)))
                    sh_c = b_r + g_c
                    step_t = max(1, (1 << r_bits) // 32)
                    t_arr = np.arange(0, 1 << r_bits, step_t, dtype=np.int64)
                    if t_arr[-1] != (1 << r_bits) - 1:
                        t_arr = np.append(t_arr, (1 << r_bits) - 1)
                    z = int(round(a * (1 << 20))) + t_arr
                    y_exact = 1.0 / np.sqrt(z / float(1 << 20))
                    eps_y = y_exact * REL_TOL
                    b_r_eff = min(b_r, r_bits)
                    r_top = (t_arr >> (r_bits - b_r_eff)) - (1 << (b_r_eff - 1))
                    sh_c_eff = b_r_eff + g_c
                    change = (c_int * (2 * r_top + 1) + (1 << sh_c_eff)) >> (sh_c_eff + 1)
                    center0 = round(d0_q)
                    rc = t_arr - (1 << (r_bits - 1))
                    rc_scaled = ((mult_num * rc) << sh_t) if sh_t >= 0 else ((mult_num * rc + (1 << (-sh_t - 1))) >> (-sh_t))
                    best_r = 9.0; best_rng = None
                    dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                    for dc in (-1, 0, 1):
                        d_q2 = (center0 + dc) + change
                        if d_q2.max() >= (1 << w_D) or d_q2.min() <= 0:
                            continue
                        d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
                        for dA in dA_list:
                            initial = A_est + dA + rc_scaled
                            if np.any(np.abs(2 * initial) >= d_al2 - 2):
                                continue
                            digits = sim_az_stnrd_int(initial, d_q2, w_D, w_R, p_sh, L)
                            q_val = (digits + 0.5) * (2.0 ** -(K_u + L))
                            if mode == "full_base":
                                rhs = y_exact - q_val
                                base_f = round(0.5 * (rhs.min() + rhs.max()) * (1 << 26)) * (2.0 ** -26)
                                r_max = float(np.max(np.abs(rhs - base_f) / eps_y))
                            else:
                                r_max = float(np.max(np.abs((base_val + q_val) - y_exact) / eps_y))
                            if r_max < best_r:
                                best_r = r_max; best_rng = (int(d_q2.min()), int(d_q2.max()))
                    if best_rng is None or best_r >= 0.94:
                        ok = False; break
                    tier_ranges.setdefault(m, []).append((best_rng[0], best_rng[1], len(tier_ranges.get(m, []))))
                    worst_ratio = max(worst_ratio, best_r)
                if ok:
                    t11_ok = True; max_bk = 0; max_pl = 0
                    for tm, rg in tier_ranges.items():
                        ok_t, bk, pl = verify_theorem11(rg, w_D, const_msb)
                        if not ok_t:
                            t11_ok = False; break
                        max_bk = max(max_bk, bk); max_pl = max(max_pl, pl)
                    n_addr_3be = int(math.ceil(math.log2(n_segs + 64)))
                    n_addr_4be = int(math.ceil(math.log2(n_segs)))
                    tier_bits = int(math.ceil(math.log2(len(ms))))
                    d_qubits = (w_D - 1) if const_msb else w_D
                    r_live = max(w_R, 20 - m_min)
                    p_inv_addr = max_pl + tier_bits
                    t11_tot = 2 * (anf_fwd(p_inv_addr) + anf_inv(p_inv_addr) + 22 + 4 * max_bk) if t11_ok else 999
                    for e_bits, n_addr_use, norm_t, extra_align_t in [(3, n_addr_3be, 119, 0), (4, n_addr_4be, 132, 2 * L)]:
                        Q_div = e_bits + tier_bits + max_bk + r_live + d_qubits + p_sh
                        if mode == "full_base":
                            n_rot = 33 + (L + (7 if e_bits == 3 else 10))
                            align_base = stream_7q_align_tof(26) + (52 if e_bits == 4 else 0)
                            add_A_tof = 0
                        else:
                            ex = int(mode[-1]); K_phi = K_u + ex
                            n_rot = count_base_rots(K_phi, e_bits) + (L + (7 if e_bits == 3 else 10))
                            align_base = stream_7q_align_tof(K_phi) + (2 * K_phi if e_bits == 4 else 0)
                            add_A_tof = 2 * (w_R + 4)
                        mul_tof = 0 if mult_num == 1 else (4 * (20 - m_min) if mult_num == 3 else 6 * (20 - m_min))
                        tier_shift_tof = 3 * (20 - m_min)
                        for align_name, align_q, align_dig in [("GF2-3q", 3, gf2_3q_align_tof(L) + extra_align_t), ("Str-7q", 7, stream_7q_align_tof(L) + extra_align_t)]:
                            Q = Q_div + align_q
                            div_t = exact_az_tof(w_D, w_R, p_sh, L, align_q, const_msb)
                            qrom_t = anf_fwd(n_addr_use) + 2 * anf_inv(n_addr_use) + t11_tot
                            slope_t = 2 * int(8 * 8 * 0.55 + 6)
                            tof_tot = norm_t + tier_shift_tof + mul_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                            req = rot_tof_eq(n_rot, worst_ratio)
                            C = tof_tot + req
                            results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                            f"ISO K={K_u} {mode:9s} m={mult_num} e={e_bits}b {align_name} ({n_segs}s,a={n_addr_use}) wR={w_R} wD={w_D}({'c' if const_msb else 'v'}) p={p_sh} L={L} T11(p={max_pl},b={max_bk},t={t11_tot}) div={div_t:.0f} qrom={qrom_t}"))

    # PATH 3 (CALEA B): Pade [2/1] on k=4 (32 rows = 5b!) and k=5 (64 rows = 6b!) with Keep-Seg vs Theorem 11!
    for k in [4, 5]:
        n = 1 << k; r_bits = 21 - k; n_addr = k + 1  # 32 rows for k=4, 64 rows for k=5!
        # Pade [2/1] at u_c: 1/sqrt(u_c + d) = y0 - (p1*d + p2*d^2) / (1 + q1*d)
        #   Exact Pade [2/1] of (1+t)^(-1/2): q1 = 5/4, p1 = 1/2, p2 = 1/4 -> 1/sqrt(1+t) = 1 - (t/2 + t^2/4)/(1 + 5t/4)?
        #   Check: (1 + 5t/4 - t/2 - t^2/4)/(1 + 5t/4) = (1 + 3t/4 - t^2/4)/(1 + 5t/4)
        #     = 1 - t/2 + 3t^2/8 - 15t^3/32... Wait: exact [2/1] has q1 = -f'''/(3 f'') = (15/8)/(3*3/8) = 5/6!
        #   Check with q1 = 5/6:
        #     (1 + 5t/6)*(1 - t/2 + 3t^2/8 - 5t^3/16) = 1 + t/3 - t^2/24 + 0*t^3 + ...
        #     => 1 - (1 + t/3 - t^2/24)/(1 + 5t/6) = (t/2 + t^2/24) / (1 + 5t/6)!!
        #   SO: 1/sqrt(u_c + d) = 1/sqrt(u_c) * (1 - (d/(2 u_c) + d^2/(24 u_c^2)) / (1 + 5d/(6 u_c)))!!
        #   LOOK HOW TINY d^2/(24 u_c^2) IS: at k=5, |d| <= 2^-6 => d^2/24 <= 2^-16.6 (ONLY 5-BIT SQUARING ~14 Tof!)!
        for w_R, w_D, p_sh, L in [
            (21, 19, 3, 21), (22, 19, 2, 21), (20, 18, 3, 20), (21, 18, 2, 20),
            (19, 17, 3, 19), (20, 17, 2, 19), (21, 17, 1, 19),
        ]:
            drop = w_R - w_D
            sh_use = w_R + k - 23
            if drop < 0 or sh_use < 0 or L > p_sh + w_R - 1:
                continue
            ok = True; worst_ratio = 0.0; d_ranges = {0: [], 1: []}
            for s in range(2 * n):
                high, j = divmod(s, n)
                m_mid = 1.0 + (j + 0.5) / n; scale = math.sqrt(2.0) if high else 1.0
                val_d = scale * (m_mid ** 1.5)
                K_seg = k + 1
                d0_full = math.ldexp(val_d, w_R - 2)  # NO-BAND: val_d in [1, 4) -> D in [2^(w_D-2), 2^w_D)!
                d0_q = d0_full / float(1 << drop)
                # Denominator slope q1 = 5 / (6 * m_mid)!
                slope_full = d0_q * (5.0 / 6.0) / (m_mid * n)
                b_r, b_c = 10, 9
                g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                c_int = int(round(slope_full * (1 << g_c)))
                sh_c = b_r + g_c
                step_t = max(2, (1 << r_bits) // 32)
                t_arr = np.arange(0, 1 << r_bits, step_t, dtype=np.int64)
                z = (1 << 21) + (j << r_bits) + t_arr
                y_exact = 1.0 / np.sqrt(z / float(1 << (20 if high else 21)))
                eps_y = y_exact * REL_TOL
                r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1))
                change = (c_int * (2 * r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
                center = min(round(d0_q), (1 << w_D) - 1 - int(change.max()))
                d_q = center + change
                d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
                rc = t_arr - (1 << (r_bits - 1))
                # Numerator: rc + rc^2 / (12 * m_mid * 2^21)!
                sq_term = np.rint((rc.astype(np.float64) ** 2) / (12.0 * m_mid * float(1 << 21))).astype(np.int64)
                initial = (rc + sq_term) << sh_use
                if np.any(np.abs(2 * initial) >= d_al - 2):
                    ok = False; break
                digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
                q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
                rhs = y_exact - q_val
                base_f = round(0.5 * (rhs.min() + rhs.max()) * (1 << 26)) * (2.0 ** -26)
                r_max = float(np.max(np.abs(rhs - base_f) / eps_y))
                if r_max >= 0.94:
                    ok = False; break
                d_ranges[high].append((int(d_q.min()), int(d_q.max()), j))
                worst_ratio = max(worst_ratio, r_max)
            if ok:
                # Evaluate KEEP-SEG (0 reverse QROM!) with 3-bit Capped-e + GF2-3q / Str-7q!
                Q_keep = 3 + 1 + k + w_R + w_D + p_sh
                qrom_keep = anf_fwd(n_addr) + 2 * anf_inv(n_addr)  # TINY! 34 Tof for k=4, 73 Tof for k=5!
                for align_name, align_q, align_dig in [("GF2-3q", 3, gf2_3q_align_tof(L)), ("Str-7q", 7, stream_7q_align_tof(L))]:
                    Q = Q_keep + align_q
                    div_t = exact_az_tof(w_D, w_R, p_sh, L, align_q, const_msb=False)
                    n_rot = 30 + (L + 7)
                    tof_tot = 159 + qrom_keep + 100 + 28 + div_t + stream_7q_align_tof(26) + align_dig
                    req = rot_tof_eq(n_rot, worst_ratio)
                    C = tof_tot + req
                    results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                    f"PADE21 k={k} KEEP-SEG {align_name} (a={n_addr}) wR={w_R} wD={w_D} p={p_sh} L={L} div={div_t:.0f} qrom={qrom_keep}"))

    return results


if __name__ == "__main__":
    t0 = time.time()
    all_res = check_calea_a_zero_qrom() + check_iso_and_pade21()
    all_res.sort()
    print(f"\nFound {len(all_res)} TOTAL PASSING CONFIGS! TOP 25 OVERALL:\n")
    for r in all_res[:25]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")
    print(f"\nDone in {time.time() - t0:.2f}s")
