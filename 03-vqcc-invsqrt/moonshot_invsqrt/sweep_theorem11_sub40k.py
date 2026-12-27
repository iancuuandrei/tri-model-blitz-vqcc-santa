"""Patched (<12s) exact sweep with:
  1. scaled >= 0.990 => extra_sh = 0 ALWAYS!
  2. EXACT algebraic identity for QUANT-C Zero-base_lo: divide (A, d0, d1) by (1 + Delta * d1_full)!
  3. Theorem 11 Analytic Linear Inverse (D_hi -> seg) + Theorem 7 (+3q GF2 Aligner) + Keep-Seg baseline!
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


def gf2_5q_align_tof(L: int) -> int:
    tof = 4
    for i in range(L + 7):
        active = sum(1 for j in range(8) if 0 <= i - j < L)
        if active >= 2:
            tof += min(7, active)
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
                x0 = b << lo_bits
                x1 = (b + 1) << lo_bits
                pts_x, pts_j = [], []
                for lo, hi, j in d_ranges_list:
                    a_b = max(x0, (lo - base) >> sh)
                    b_b = min(x1 - 1, (hi - base) >> sh)
                    if a_b <= b_b:
                        pts_x.extend([a_b - x0, b_b - x0])
                        pts_j.extend([j, j])
                if not pts_x:
                    continue
                px = np.array(pts_x, dtype=np.float64)
                pj = np.array(pts_j, dtype=np.float64)
                if px.max() == px.min():
                    c1 = 0.0
                else:
                    A = np.column_stack([np.ones_like(px), px / float(1 << lo_bits)])
                    _, c1 = np.linalg.lstsq(A, pj, rcond=None)[0]
                c1_q = round(c1)
                res = pj - (c1_q * px / float(1 << lo_bits))
                c0_q = 0.5 * (res.min() + res.max())
                err = np.max(np.abs((c0_q + c1_q * px / float(1 << lo_bits)) - pj))
                if err > max_dev:
                    all_ok = False
                    break
            if all_ok:
                return True, b_keep, p_lut
    return False, 2, 9


def run_sweep() -> None:
    print("=" * 118)
    print("PATCHED QUANT-C (EXACT 1+Delta*d1 IDENTITY!) + THEOREM 11 + AZ-STNRD + +3q GF(2) SUB-50K SWEEP")
    print("=" * 118)
    results = []

    for K_u, mult_num, p2, modes in [
        (7, 1, 0, ["full_base"]),
        (7, 3, 2, ["full_base", "zero_lo_3"]),
        (7, 5, 3, ["zero_lo_2", "zero_lo_3"]),
        (8, 1, 0, ["full_base"]),
        (8, 3, 2, ["full_base", "zero_lo_3"]),
        (8, 5, 3, ["zero_lo_2", "zero_lo_3"]),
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
                pade_err = ((h / (2.0 * u)) ** 3) / 128.0
                if scaled >= 0.990 and pade_err <= 0.25 * REL_TOL:
                    chosen_m = m
                    break
            segs.append((u, chosen_m))
            u += 2.0 ** -chosen_m
        ms = sorted(set(m for _, m in segs))
        m_min = ms[0]
        n_segs = len(segs)
        lo_all, hi_all = 9.0, 0.0
        for a, m in segs:
            h = 2.0 ** -m; uc = a + 0.5 * h
            sc_mid = mult_num * (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (2.0 ** p2)
            sp = sc_mid * 0.375 * h / uc
            lo_all = min(lo_all, sc_mid - sp)
            hi_all = max(hi_all, sc_mid + sp)
        const_msb = (lo_all >= 1.000 and hi_all < 2.000)
        extra_sh = 0 if hi_all < 1.999 else 1
        print(f"  ISO K_u={K_u} m={mult_num}/2^{p2}: {n_segs:3d}s m={ms} D_rng=[{lo_all:.4f},{hi_all:.4f}] const_msb={const_msb} ex_sh={extra_sh}")

        for w_R, w_D, p_sh, L, b_r, b_c in [
            (16, 15, 3, 17, 7, 7), (17, 15, 2, 17, 7, 7), (17, 15, 3, 17, 7, 7),
            (18, 15, 1, 17, 7, 7), (18, 15, 2, 17, 7, 7), (19, 15, 0, 17, 7, 7),
            (17, 16, 3, 18, 8, 7), (18, 16, 2, 18, 8, 7), (18, 16, 3, 18, 8, 7),
            (19, 16, 1, 18, 8, 7), (19, 16, 2, 18, 8, 7), (20, 16, 0, 18, 8, 7),
            (18, 17, 3, 19, 9, 8), (19, 17, 2, 19, 9, 8), (20, 17, 1, 19, 9, 8),
            (19, 17, 3, 18, 8, 8), (20, 17, 2, 18, 8, 8), (21, 17, 0, 19, 9, 8),
        ]:
            drop = w_R - w_D
            if drop < 0 or L > p_sh + w_R - 1:
                continue
            for mode in modes:
                ok = True
                worst_ratio = 0.0
                tier_ranges = {}
                for idx_s, (a, m) in enumerate(segs):
                    r_bits = 20 - m
                    sh_t = w_R - 21 - p2 - extra_sh + m
                    h = 2.0 ** -m; uc = a + 0.5 * h
                    d0_u = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (1.0 + 3.0 * (0.5 * h) ** 2 / (64.0 * uc * uc))
                    d0_full_raw = math.ldexp(mult_num * d0_u / (2.0 ** p2), w_R - 1 - extra_sh)
                    d1_full_raw = d0_u * (0.75 * h / uc)

                    if mode == "full_base":
                        Delta = 0.0
                        base_val = 0.0
                        denom_adj = 1.0
                        d0_full = d0_full_raw
                        A_est = 0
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

                    r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1))
                    change = (c_int * (2 * r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
                    center0 = round(d0_q)
                    rc = t_arr - (1 << (r_bits - 1))
                    rc_scaled = ((mult_num * rc) << sh_t) if sh_t >= 0 else ((mult_num * rc + (1 << (-sh_t - 1))) >> (-sh_t))

                    best_r = 9.0; best_rng = None
                    dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                    for dc in (-1, 0, 1):
                        d_q2 = (center0 + dc) + change
                        if d_q2.max() >= (1 << w_D) or d_q2.min() <= 0:
                            continue
                        if const_msb and d_q2.min() < (1 << (w_D - 1)):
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
                                best_r = r_max
                                best_rng = (int(d_q2.min()), int(d_q2.max()))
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

                    for e_bits, n_addr_use, norm_t, extra_align_t in [
                        (3, n_addr_3be, 119, 0),
                        (4, n_addr_4be, 132, 2 * L),
                    ]:
                        Q_div = e_bits + tier_bits + max_bk + r_live + d_qubits + p_sh
                        if mode == "full_base":
                            n_rot = (30 if e_bits == 3 else 33) + (L + (7 if e_bits == 3 else 10))
                            align_base = stream_7q_align_tof(26) + (52 if e_bits == 4 else 0)
                            add_A_tof = 0
                        else:
                            ex = int(mode[-1]); K_phi = K_u + ex
                            n_rot = (K_phi + (7 if e_bits == 3 else 10)) + (L + (7 if e_bits == 3 else 10))
                            align_base = stream_7q_align_tof(K_phi) + (2 * K_phi if e_bits == 4 else 0)
                            add_A_tof = 2 * (w_R + 4)
                        mul_tof = 0 if mult_num == 1 else (4 * (20 - m_min) if mult_num == 3 else 6 * (20 - m_min))
                        tier_shift_tof = 3 * (20 - m_min)
                        for align_name, align_q, align_dig in [
                            ("GF2-3q", 3, gf2_3q_align_tof(L) + extra_align_t),
                            ("GF2-5q", 5, gf2_5q_align_tof(L) + extra_align_t),
                            ("Str-7q", 7, stream_7q_align_tof(L) + extra_align_t),
                        ]:
                            clean = align_q
                            Q = Q_div + align_q
                            div_t = exact_az_tof(w_D, w_R, p_sh, L, clean, const_msb)
                            qrom_t = anf_fwd(n_addr_use) + 2 * anf_inv(n_addr_use) + t11_tot
                            slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                            tof_tot = norm_t + tier_shift_tof + mul_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                            req = rot_tof_eq(n_rot, worst_ratio)
                            C = tof_tot + req
                            results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                            f"K={K_u} {mode:9s} m={mult_num} e={e_bits}b {align_name} ({n_segs}s,a={n_addr_use}) wR={w_R}(rl={r_live}) wD={w_D}({'c' if const_msb else 'v'}) p={p_sh} L={L} T11(p={max_pl},b={max_bk},t={t11_tot}) div={div_t:.0f} qrom={qrom_t}"))

    results.sort()
    print(f"\nFound {len(results)} PASSING configs! TOP 30 BY SCORE = Q * C:\n")
    for r in results[:30]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    run_sweep()
    print(f"\nDone in {time.time() - t0:.2f}s")
