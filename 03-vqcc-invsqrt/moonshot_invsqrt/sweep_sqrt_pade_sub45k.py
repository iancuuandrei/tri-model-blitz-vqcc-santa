"""Fast (<10s) exact sweep of Theorem 16:
  b_D-bit In-Place Integer Sqrt (x_norm = S*D^2 + R, R_c = R - S*D)
  + Pade [1/1] 1/sqrt(x_norm/2^20) = y0(D) - R_c / (D_0(D) + D_1(D)*R_c)
  + AZ-STNRD + Exact Quant-C Zero-base_lo + (e += band) + Theorem 11 Analytic Inverse + +3q GF(2)!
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


def run_sqrt_pade_sweep() -> None:
    print("=" * 118)
    print("THEOREM 16: b_D-BIT IN-PLACE INTEGER SQRT (x = S*D^2 + R) + PADE [1/1] + AZ-STNRD + ZERO-base_lo + T11!")
    print("=" * 118)
    results = []

    for b_D in [8, 9]:
        n_D = 1 << (b_D - 1)  # 128 for b_D=8, 256 for b_D=9
        D_min = n_D           # 128 or 256
        s_sq = 11 - b_D       # 3 for b_D=8 (S=64), 2 for b_D=9 (S=16)
        S = 1 << (2 * s_sq)
        r_signed_bits = 22 - b_D + 1  # |R_c| <= S * 2^b_D = 2^(22 - b_D) => needs (22-b_D+1) signed bits (15 for bD=8, 14 for bD=9!)

        print(f"\n--- b_D={b_D} (D in [{D_min}, {2*D_min}), {n_D} rows = {b_D-1}b QROM, S={S}, R_c={r_signed_bits}b signed) ---")

        for w_R, w_D, p_sh, L in [
            (15, 14, 3, 16), (16, 14, 2, 16), (16, 15, 2, 16), (16, 15, 3, 17),
            (17, 15, 2, 17), (17, 15, 3, 17), (18, 15, 1, 17), (18, 15, 0, 17),
            (16, 16, 3, 17), (17, 16, 2, 17), (17, 16, 3, 18), (18, 16, 2, 18),
            (19, 16, 1, 18), (19, 16, 0, 18), (18, 17, 3, 18), (19, 17, 2, 18),
            (19, 17, 2, 19), (18, 17, 3, 19), (20, 17, 0, 19), (20, 16, 0, 18),
        ]:
            drop = w_R - w_D
            if drop < 0 or L > p_sh + w_R - 1 or w_R < r_signed_bits:
                continue
            for mode in ["full_base", "zero_lo_2", "zero_lo_3"]:
                ok = True
                worst_ratio = 0.0
                d_ranges = {}
                max_sh_r = 0
                k_set = set()
                for j in range(n_D):
                    D = D_min + j
                    x_lo = S * D * D
                    x_hi = S * (D + 1) * (D + 1) - 1
                    x_mid = S * (D * D + D)
                    u_c = x_mid / float(1 << 20)
                    h_half = (S * D) / float(1 << 20)

                    if mode == "full_base":
                        K_seg = (b_D - 1) + (1 if u_c >= 2.02 else 0)
                    elif mode == "zero_lo_3":
                        hd = 0.5 * h_half / (u_c ** 1.5)
                        K_seg = int(math.floor(-math.log2(hd / 0.42)))
                    else:
                        hd = 0.5 * h_half / (u_c ** 1.5)
                        K_seg = int(math.floor(-math.log2(hd / 0.35)))
                    k_set.add(K_seg)

                    base_d = (2.0 ** (21 - K_seg)) * (u_c ** 1.5) / (1.0 + 3.0 * h_half * h_half / (64.0 * u_c * u_c))
                    sh_r = int(math.floor(math.log2((1 << (w_R - 1)) / base_d))) + 1
                    if base_d * (2.0 ** sh_r) >= (1 << w_R) * 0.996:
                        sh_r -= 1
                    if sh_r < 0:
                        ok = False; break
                    d0_full_raw = base_d * (2.0 ** sh_r)
                    d1_full_raw = d0_full_raw * (0.75 / u_c) / float(1 << (20 + sh_r))

                    if mode == "full_base":
                        base_val = 0.0; d0_full = d0_full_raw; A_est = 0
                    else:
                        ex = int(mode[-1]); K_phi = K_seg + ex
                        y_mid_v = 1.0 / math.sqrt(u_c)
                        b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_seg)) * (1 << K_phi)))
                        base_val = b_int * (2.0 ** -K_phi)
                        Delta = 0.5 - (y_mid_v - base_val) * (1 << K_seg)
                        denom_adj = 1.0 + Delta * d1_full_raw
                        d0_full = d0_full_raw / denom_adj
                        A_est = int(round((Delta * d0_full_raw) / denom_adj + (0.5 if p_sh > 0 else 0.0)))

                    d0_q = d0_full / float(1 << drop)
                    if d0_q < (1 << (w_D - 2)) or d0_q >= (1 << w_D):
                        ok = False; break
                    max_sh_r = max(max_sh_r, sh_r)

                    rc_arr = np.linspace(-S * D, S * D + S - 1, 33).round().astype(np.int64)
                    z_arr = x_mid + rc_arr
                    y_exact = 1.0 / np.sqrt(z_arr / float(1 << 20))
                    eps_y = y_exact * REL_TOL

                    sh_top = max(0, r_signed_bits - 9)
                    r_top = rc_arr >> sh_top
                    slope_unit = d0_q * (0.75 / u_c) * (float(1 << sh_top) / float(1 << 20))
                    g_c = max(0, 8 - int(math.floor(math.log2(max(1e-9, abs(slope_unit))))))
                    c_int = int(round(slope_unit * (1 << g_c)))
                    change = (c_int * r_top + (1 << (g_c - 1))) >> g_c if g_c > 0 else (c_int * r_top)

                    center0 = round(d0_q)
                    best_r = 9.0; best_rng = None
                    dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                    for dc in (-1, 0, 1):
                        d_q2 = (center0 + dc) + change
                        if d_q2.max() >= (1 << w_D) or d_q2.min() <= 0:
                            continue
                        d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
                        for dA in dA_list:
                            initial = A_est + dA + (rc_arr << sh_r)
                            if np.any(np.abs(2 * initial) >= d_al2 - 2):
                                continue
                            digits = sim_az_stnrd_int(initial, d_q2, w_D, w_R, p_sh, L)
                            q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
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
                    d_ranges.setdefault((K_seg, sh_r), []).append((best_rng[0], best_rng[1], len(d_ranges.get((K_seg, sh_r), []))))
                    worst_ratio = max(worst_ratio, best_r)

                if ok:
                    all_lo = min(lo for rg in d_ranges.values() for lo, _, _ in rg)
                    const_msb = (all_lo >= (1 << (w_D - 1)))
                    n_groups = len(d_ranges)
                    grp_bits = max(1, int(math.ceil(math.log2(n_groups))))
                    t11_ok = True; max_bk = 0; max_pl = 0
                    for key, rg in d_ranges.items():
                        ok_t, bk, pl = verify_theorem11(rg, w_D, const_msb)
                        if not ok_t:
                            t11_ok = False; break
                        max_bk = max(max_bk, bk); max_pl = max(max_pl, pl)

                    n_addr = b_D - 1
                    d_qubits = (w_D - 1) if const_msb else w_D
                    sqrt_tof = 2 * ((b_D - 1) * (b_D + 1) // 2 + b_D)
                    sh_r_tof = 2 * (max_sh_r * r_signed_bits) if max_sh_r > 0 else 0
                    k_span = max(k_set) - min(k_set)
                    for inv_mode in ["T11", "KEEP_D"]:
                        if inv_mode == "T11" and not t11_ok:
                            continue
                        if inv_mode == "T11":
                            extra_d_q = grp_bits + max_bk
                            p_inv_addr = max_pl + grp_bits
                            qrom_t = anf_fwd(n_addr) + 2 * anf_inv(n_addr) + 2 * (anf_fwd(p_inv_addr) + anf_inv(p_inv_addr) + 20 + 4 * max_bk)
                        else:
                            extra_d_q = n_addr
                            qrom_t = anf_fwd(n_addr) + 2 * anf_inv(n_addr)

                        for e_bits, norm_t, extra_align_t in [(4, 132, 2 * L), (3, 119, 0)]:
                            if e_bits == 3:
                                na_e = int(math.ceil(math.log2(n_D + 64)))
                                qrom_use = qrom_t - (anf_fwd(n_addr) + 2 * anf_inv(n_addr)) + (anf_fwd(na_e) + 2 * anf_inv(na_e))
                            else:
                                qrom_use = qrom_t
                            Q_div = e_bits + extra_d_q + w_R + d_qubits + p_sh
                            if mode == "full_base":
                                n_rot = 33 + (L + k_span + (7 if e_bits == 3 else 10))
                                align_base = stream_7q_align_tof(26) + (52 if e_bits == 4 else 0)
                                add_A_tof = 0
                            else:
                                ex = int(mode[-1]); K_phi_max = max(k_set) + ex
                                n_rot = (K_phi_max + 7) + (L + k_span + (7 if e_bits == 3 else 10))
                                align_base = stream_7q_align_tof(K_phi_max) + (2 * K_phi_max if e_bits == 4 else 0)
                                add_A_tof = 2 * (w_R + 4)
                            for align_name, align_q, align_dig in [
                                ("GF2-3q", 3, gf2_3q_align_tof(L) + extra_align_t + 6),
                                ("Str-7q", 7, stream_7q_align_tof(L) + extra_align_t + 6),
                            ]:
                                Q = Q_div + align_q
                                div_t = exact_az_tof(w_D, w_R, p_sh, L, align_q, const_msb)
                                slope_t = 2 * int(8 * 7 * 0.55 + 6)
                                tof_tot = norm_t + sqrt_tof + sh_r_tof + qrom_use + slope_t + add_A_tof + div_t + align_base + align_dig
                                req = rot_tof_eq(n_rot, worst_ratio)
                                C = tof_tot + req
                                results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                                f"SQRT bD={b_D} {mode:9s} {inv_mode:6s} e={e_bits}b {align_name} wR={w_R} wD={w_D}({'c' if const_msb else 'v'}) p={p_sh} L={L} K={sorted(k_set)} grp={n_groups} div={div_t:.0f} qrom={qrom_use}"))

    results.sort()
    print(f"\nFound {len(results)} PASSING SQRT+PADE CONFIGS! TOP 30 BY SCORE = Q * C:\n")
    for r in results[:30]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    run_sqrt_pade_sweep()
    print(f"\nDone in {time.time() - t0:.2f}s")
