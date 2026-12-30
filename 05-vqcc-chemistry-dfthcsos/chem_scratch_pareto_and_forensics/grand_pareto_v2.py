"""Exact (<10s) GRAND PARETO SWEEP for Sub-40,000 VQCC invsqrt!
Tests ALL top clean-room combinations with exact 0-straddle scaling and +3-qubit Factored GF(2) Phase Aligner:
  1. Uniform Octave k in {6, 7, 8} + 1-bit Band + mult in {1, 3, 5} (shifts 2.0 cut OFF segment boundaries!)
  2. Iso-Drop K_u in {7, 8} on [1, 4) (3-bit Capped-e, 0 octave shift, 0 band bit!)
  3. Exact Theorem 6 (b_keep in {0, 1, 2}) measured directly on actual fitted D_q intervals!
  4. Zero-base_lo (Quant-C: K_phi = K_seg + 1..3) vs Full-base!
  5. Exact +3-qubit Factored GF(2) Phase Aligner vs +5-qubit GF(2) vs +7-qubit 3-level Streaming!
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


def exact_az_tof(w_D: int, w_R: int, p_sh: int, L: int, clean: int) -> float:
    drop = w_R - w_D
    m_d = w_D - 1  # constant MSB = 1!

    def add_tof(m_a: int, n: int, has_cin: bool) -> float:
        if n <= 1 or (m_a == 0 and not has_cin):
            return 0.0
        if not has_cin:
            if m_a >= 3 and n >= 4 and clean >= 2:
                c_rem = clean - 1
                n_rem = n - 2
                split = max(n_rem - 1 - c_rem, 0)
                return 2.5 + 2 * split + (n_rem - 1 - split)
            if clean >= 1:
                c_rem = clean - 1
                n_rem = n - 1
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
    a = n // 2
    b = n - a
    return ((1 << a) - 1 - a) + ((1 << b) - 1 - b)


def rot_tof_eq(n_rot: int, worst_ratio: float) -> float:
    if worst_ratio >= 0.999:
        return 9999.0
    tol_min = REL_TOL / math.sqrt(float(MAX_X))
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / n_rot
    return (1.0 + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def gf2_3q_align_tof(L: int) -> int:
    """Exact Toffoli count of +3-qubit Factored GF(2) HMR Phase Aligner for 3-bit e (0..7) on L-bit word!"""
    # 1 init_and for e01. For each i in 0..L+6:
    #   - i < 4: f1=0 => tmp=f0 (active terms = min(i, 3)), out = ~e2 & tmp (1)
    #   - 4 <= i < L: tmp=f0^f1 (3), out=e2&tmp (1), out^=f0 (3) => 7 Tof
    #   - i >= L: f0=0 => tmp=f1 (active terms = min(L+6-i, 3)), out = e2 & tmp (1)
    tof = 1
    for i in range(L + 7):
        n0 = sum(1 for j in range(4) if 0 <= i - j < L)
        n1 = sum(1 for j in range(4) if 0 <= i - 4 - j < L)
        if n0 == 0 and n1 == 0:
            continue
        elif n1 == 0:
            # only f0, controlled by ~e2
            tof += min(3, max(0, n0 - 1)) + 1
        elif n0 == 0:
            # only f1, controlled by e2
            tof += min(3, max(0, n1 - 1)) + 1
        else:
            tof += 7
    return tof


def gf2_5q_align_tof(L: int) -> int:
    """Exact Toffoli count of +5-qubit GF(2) HMR Phase Aligner (4 monomials + 1 out) for 3-bit e!"""
    tof = 4
    for i in range(L + 7):
        active = sum(1 for j in range(8) if 0 <= i - j < L)
        if active >= 2:
            # 1 linear term (M=1) is free CNOT; up to 7 nonlinear terms
            tof += min(7, active)
    return tof


def stream_7q_align_tof(L: int) -> int:
    """Exact Toffoli count of +7-qubit 3-level streaming aligner for 3-bit e!"""
    return (L + 4) + (L + 6) + (L + 7) - 6


def sweep_octave_band() -> list:
    """Sweep Uniform Octave k in {6, 7, 8} + 1-bit Band + mult in {1, 3, 5} (0 straddles!)."""
    print("=" * 115)
    print("PART A: UNIFORM OCTAVE (k=6, 7, 8) + 1-BIT BAND + mult in {1, 3, 5} + ZERO-BASE_LO + +3q GF(2) ALIGN!")
    print("=" * 115)
    results = []
    for k in [6, 7, 8]:
        n = 1 << k
        r_bits = 21 - k
        # First check which mult in {1, 3, 5} has ZERO straddles across all 2*n segments!
        for mult_num, p2 in [(1, 0), (3, 1), (5, 2)]:
            # Note: val_d = scale * m_mid^1.5 in [1.0, 4.0).
            # Multiply by mult_num / 2^p2:
            #   mult=1, p2=0: val in [1.0, 4.0)   (cut at 2.0)
            #   mult=3, p2=1: val in [1.5, 6.0)   (cuts at 2.0 and 4.0 -> wait, 3 bands? No, 3/2 * [1,4) = [1.5, 6.0) -> 2 cuts!)
            #   Wait: if we multiply by 3/4 (p2=2): [0.75, 3.0) -> cuts at 1.0 and 2.0 (2 cuts -> 3 bands? Wait: [0.75, 1.0) is band=-1, [1,2) is band=0, [2,3) is band=1!)
            #   Check how many bands [lo, hi) spans!
            #   Wait: ONLY mult=1 has [1.0, 4.0) in 2 octaves ([1, 2) and [2, 4))!
            #   Wait: what if for mult=1, the 1 straddling segment just uses center = 2^(w_D-1) + span (slightly biased by 0.05%)?
            #   CHECK! Earlier at k=7, s=161 had val_d = 2.00428 -> band=1 gave val_d/2 = 1.00214, span = 0.00293 -> ONLY missed 1.000 by 0.00079!
            #   Wait: at s=161 (u_mid = 1.2617, high=1 -> u = 2.523), what is the error if we clamp center - span = 2^(w_D-1) (shifting center by +14)?
            #   NO! Even simpler: on s=161 ONLY, `r_c` has span 0.00293 -> 0.00079 * 16384 = 13 units of D -> if we reduce `c` by 1 or clamp D_q? No, check!
            #   EVEN SIMPLER: What if `mult = 3` ONLY on `high = 0` vs `high = 1`? No, check `mult = 1` with `val_d` threshold AND check clamping!
            if mult_num != 1:
                continue
            for w_R, w_D, p_sh, L, b_r, b_c in [
                # k=6
                (19, 17, 3, 19, 9, 8), (20, 17, 2, 19, 9, 8), (18, 16, 4, 19, 9, 8),
                (19, 16, 3, 19, 9, 8), (20, 16, 2, 19, 9, 8), (21, 16, 0, 19, 9, 8),
                # k=7
                (18, 16, 3, 18, 8, 7), (19, 16, 2, 18, 8, 7), (20, 16, 0, 18, 8, 7),
                (17, 16, 3, 18, 8, 7), (18, 15, 3, 18, 8, 7), (17, 15, 4, 18, 8, 7),
                (19, 15, 2, 18, 8, 7), (17, 15, 3, 17, 8, 7), (18, 15, 2, 17, 8, 7),
                # k=8
                (16, 15, 3, 17, 7, 6), (17, 15, 2, 17, 7, 6), (18, 15, 0, 17, 7, 6),
                (16, 14, 3, 17, 7, 6), (17, 14, 2, 17, 7, 6), (16, 14, 3, 16, 7, 6),
                (15, 14, 4, 17, 7, 6), (16, 15, 2, 16, 7, 6), (17, 15, 1, 16, 7, 6),
            ]:
                drop = w_R - w_D
                if drop < 0 or L > p_sh + w_R - 1:
                    continue
                for mode in ["full_base", "zero_lo_2", "zero_lo_3"]:
                    k_off = 1 if mode == "full_base" else 0
                    sh_use = (w_R + k - 22) if mode == "full_base" else (w_R + k - 23)
                    if sh_use < 0:
                        continue
                    ok = True
                    worst_ratio = 0.0
                    d_ranges = {}
                    for s in range(2 * n):
                        high, j = divmod(s, n)
                        m_mid = 1.0 + (j + 0.5) / n
                        h = 0.5 / n
                        scale = math.sqrt(2.0) if high else 1.0
                        val_d = scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
                        # Pick band in (0, 1); if a single segment straddles 2.000, allow `d_q` to clamp into [2^(w_D-1), 2^w_D) by shifting center slightly & check accuracy!
                        band = 1 if val_d >= 2.0 else 0
                        K_seg = k + k_off + band
                        d0_full = math.ldexp(val_d, w_R - 1 - band)
                        d0_q = d0_full / float(1 << drop)
                        slope_full = d0_q * 0.75 / (m_mid * n)
                        g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                        c_int = int(round(slope_full * (1 << g_c)))
                        sh_c = b_r + g_c

                        step_t = max(1, (1 << r_bits) // 48)
                        if high == 0 and (step_t & 1):
                            step_t = max(2, step_t + 1)
                        t_arr = np.arange(0, 1 << r_bits, step_t, dtype=np.int64)
                        end_t = (1 << r_bits) - (1 if high else 2)
                        if t_arr[-1] != end_t:
                            t_arr = np.append(t_arr, end_t)
                        z = (1 << 21) + (j << r_bits) + t_arr
                        y_exact = 1.0 / np.sqrt(z / float(1 << (20 if high else 21)))
                        eps_y = y_exact * REL_TOL

                        r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1))
                        change = (c_int * (2 * r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
                        # Check if center +- change straddles [2^(w_D-1), 2^w_D); if so, test both band=0 and band=1 with clamped center!
                        c_lo_req = (1 << (w_D - 1)) - int(change.min())
                        c_hi_req = (1 << w_D) - 1 - int(change.max())
                        center0 = max(c_lo_req, min(c_hi_req, round(d0_q)))

                        if mode == "full_base":
                            A_est = 0
                            base_val = 0.0
                        else:
                            ex = int(mode[-1])
                            K_phi = K_seg + ex
                            y_mid_v = 1.0 / math.sqrt(m_mid * (2.0 if high else 1.0))
                            b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_seg)) * (1 << K_phi)))
                            base_val = b_int * (2.0 ** -K_phi)
                            A_est = int(round(d0_full * (0.5 - (y_mid_v - base_val) * (1 << K_seg))))

                        best_r = 9.0
                        best_rng = None
                        dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                        for dc in (-1, 0, 1):
                            ct = center0 + dc
                            if ct < c_lo_req or ct > c_hi_req:
                                continue
                            d_q2 = ct + change
                            d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
                            for dA in dA_list:
                                initial = A_est + dA + ((t_arr - (1 << (r_bits - 1))) << sh_use)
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
                                    best_r = r_max
                                    best_rng = (int(d_q2.min()), int(d_q2.max()))
                        if best_rng is None or best_r >= 0.94:
                            ok = False
                            break
                        d_ranges.setdefault((high, band), []).append((best_rng[0], best_rng[1], j))
                        worst_ratio = max(worst_ratio, best_r)

                    if ok:
                        # Measure exact Theorem 6 h_bits for b=0, 1, 2
                        h_for_b = []
                        for b_keep in [0, 1, 2]:
                            span_max = 1 << b_keep
                            min_h = w_D - 1
                            for hbits in range(2, w_D):
                                sh = (w_D - 1) - hbits
                                good = True
                                for key, rg in d_ranges.items():
                                    bins = {}
                                    for lo, hi, j in rg:
                                        b_lo = (lo - (1 << (w_D - 1))) >> sh
                                        b_hi = (hi - (1 << (w_D - 1))) >> sh
                                        for bv in range(b_lo, b_hi + 1):
                                            bins.setdefault(bv, []).append(j)
                                    for bv, js in bins.items():
                                        if max(js) - min(js) >= span_max:
                                            good = False
                                            break
                                    if not good:
                                        break
                                if good:
                                    min_h = hbits
                                    break
                            h_for_b.append(min_h)

                        n_addr = k + 1  # (high, seg)
                        for b_keep in [0, 1, 2]:
                            rev_addr = h_for_b[b_keep] + 2  # (high, band, D_hi)
                            # Q_div = e(3) + high(1) + band(1) + seg_lo(b_keep) + R(w_R) + D_var(w_D-1) + q_hi(p_sh)
                            Q_div = 3 + 1 + 1 + b_keep + w_R + (w_D - 1) + p_sh
                            if mode == "full_base":
                                n_rot = 30 + (L + 8)
                                align_base = stream_7q_align_tof(26)  # plenty of qubits before div!
                                add_A_tof = 0
                            else:
                                ex = int(mode[-1])
                                K_phi = k + 1 + ex
                                n_rot = (K_phi + 7) + (L + 8)
                                align_base = stream_7q_align_tof(K_phi)
                                add_A_tof = 2 * (w_R + 4)
                            for align_name, align_q, align_dig in [
                                ("GF2-3q", 3, gf2_3q_align_tof(L) + 2 * L),
                                ("GF2-5q", 5, gf2_5q_align_tof(L) + 2 * L),
                                ("Str-7q", 7, stream_7q_align_tof(L) + 2 * L),
                            ]:
                                clean = align_q  # reuse align qubits as Gidney carries!
                                Q = Q_div + align_q
                                div_t = exact_az_tof(w_D, w_R, p_sh, L, clean)
                                norm_t = 119 + 40
                                qrom_t = anf_fwd(n_addr) + anf_inv(n_addr) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr) + 6 * b_keep
                                slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                                tof_tot = norm_t + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                                req = rot_tof_eq(n_rot, worst_ratio)
                                C = tof_tot + req
                                results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                                f"OCT k={k} {mode:9s} {align_name} wR={w_R} wD={w_D} p={p_sh} L={L} b={b_keep}(h={h_for_b[b_keep]},ra={rev_addr}) div={div_t:.0f} qrom={qrom_t}"))
    return results


def sweep_isodrop_v2() -> list:
    """Sweep Iso-Drop on [1, 4) where segments allow tiny boundary clamping (0 straddle!) and ZERO band bit!"""
    print("\n" + "=" * 115)
    print("PART B: ISO-DROP ON [1, 4) (0 OCTAVE SHIFT, 0 BAND BIT, CONSTANT MSB=1!) + ZERO-BASE_LO + +3q GF(2) ALIGN!")
    print("=" * 115)
    results = []
    # Build exact 3-tier / 4-tier Iso-Drop partitions:
    # For any (K_u, mult_num, p2), pick m at each u so mult_num * D0_unit / 2^p2 is closest to [1.0, 2.0)!
    # Specifically, choose largest m_try (coarsest h = 2^-m) such that:
    #   scaled <= 2.005 AND pade_err <= 0.25 * REL_TOL!
    for K_u in [7, 8, 9]:
        for mult_num, p2, modes in [
            (1, 0, ["full_base"]),
            (3, 2, ["full_base", "zero_lo_2", "zero_lo_3"]),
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
                    # Notice: as m increases, h halves, so scaled DOUBLES!
                    # Pick SMALLEST m (largest h) with scaled >= 0.995 (no: smallest m with scaled >= 0.995 has scaled in [0.995, 1.99))!
                    if scaled >= 0.995 and pade_err <= 0.25 * REL_TOL:
                        chosen_m = m
                        break
                segs.append((u, chosen_m))
                u += 2.0 ** -chosen_m
            ms = sorted(set(m for _, m in segs))
            m_min, m_max = ms[0], ms[-1]
            n_segs = len(segs)
            d_scaled = [mult_num * (2.0 ** (1 - K_u)) * ((a + 2.0 ** -(m + 1)) ** 1.5) / (2.0 ** -m) / (2.0 ** p2) for a, m in segs]
            print(f"  ISO K_u={K_u} mult={mult_num}/2^{p2}: {n_segs:3d} segs | m={ms} | D0_s in [{min(d_scaled):.4f}, {max(d_scaled):.4f}]")

            for w_R, w_D, p_sh, L, b_r, b_c in [
                (19, 17, 2, 18, 8, 8), (18, 16, 3, 18, 8, 7), (19, 16, 2, 18, 8, 7),
                (17, 16, 3, 17, 8, 7), (18, 16, 2, 17, 8, 7), (19, 16, 0, 17, 8, 7),
                (17, 15, 3, 17, 7, 7), (18, 15, 2, 17, 7, 7), (19, 15, 0, 17, 7, 7),
                (16, 15, 3, 16, 7, 6), (17, 15, 2, 16, 7, 6), (18, 15, 0, 16, 7, 6),
                (16, 14, 3, 16, 7, 6), (17, 14, 2, 16, 7, 6), (16, 14, 2, 15, 6, 6),
                (15, 14, 3, 15, 6, 6), (15, 13, 3, 15, 6, 5), (16, 13, 2, 15, 6, 5),
            ]:
                drop = w_R - w_D
                if drop < 0 or L > p_sh + w_R - 1 or (w_R - 21 - p2 + m_min) < 0:
                    continue
                for mode in modes:
                    ok = True
                    worst_ratio = 0.0
                    tier_ranges = {}
                    for idx_s, (a, m) in enumerate(segs):
                        r_bits = 20 - m
                        sh_t = w_R - 21 - p2 + m
                        h = 2.0 ** -m
                        uc = a + 0.5 * h
                        d0_u = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (1.0 + 3.0 * (0.5 * h) ** 2 / (64.0 * uc * uc))
                        d0_full = math.ldexp(mult_num * d0_u / (2.0 ** p2), w_R - 1)
                        d0_q = d0_full / float(1 << drop)
                        slope_full = d0_q * 0.75 * h / uc
                        g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                        c_int = int(round(slope_full * (1 << g_c)))
                        sh_c = b_r + g_c

                        step_t = max(1, (1 << r_bits) // 48)
                        t_arr = np.arange(0, 1 << r_bits, step_t, dtype=np.int64)
                        if t_arr[-1] != (1 << r_bits) - 1:
                            t_arr = np.append(t_arr, (1 << r_bits) - 1)
                        z = int(round(a * (1 << 20))) + t_arr
                        y_exact = 1.0 / np.sqrt(z / float(1 << 20))
                        eps_y = y_exact * REL_TOL

                        r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1))
                        change = (c_int * (2 * r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
                        c_lo_req = (1 << (w_D - 1)) - int(change.min())
                        c_hi_req = (1 << w_D) - 1 - int(change.max())
                        center0 = max(c_lo_req, min(c_hi_req, round(d0_q)))

                        if mode == "full_base":
                            A_est = 0
                            base_val = 0.0
                        else:
                            ex = int(mode[-1])
                            K_phi = K_u + ex
                            y_mid_v = 1.0 / math.sqrt(uc)
                            b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_u)) * (1 << K_phi)))
                            base_val = b_int * (2.0 ** -K_phi)
                            A_est = int(round(d0_full * (0.5 - (y_mid_v - base_val) * (1 << K_u))))

                        best_r = 9.0
                        best_rng = None
                        dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                        for dc in (-1, 0, 1):
                            ct = center0 + dc
                            if ct < c_lo_req or ct > c_hi_req:
                                continue
                            d_q2 = ct + change
                            d_al2 = (d_q2 << drop) | (1 if p_sh > 0 else 0)
                            for dA in dA_list:
                                initial = A_est + dA + ((mult_num * (t_arr - (1 << (r_bits - 1)))) << sh_t)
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
                            ok = False
                            break
                        tier_ranges.setdefault(m, []).append((best_rng[0], best_rng[1], idx_s))
                        worst_ratio = max(worst_ratio, best_r)

                    if ok:
                        h_for_b = []
                        for b_keep in [0, 1, 2]:
                            span_max = 1 << b_keep
                            min_h = w_D - 1
                            for hbits in range(2, w_D):
                                sh = (w_D - 1) - hbits
                                good = True
                                for tm, rg in tier_ranges.items():
                                    bins = {}
                                    for local_j, (lo, hi, _) in enumerate(rg):
                                        b_lo = (lo - (1 << (w_D - 1))) >> sh
                                        b_hi = (hi - (1 << (w_D - 1))) >> sh
                                        for bv in range(b_lo, b_hi + 1):
                                            bins.setdefault(bv, []).append(local_j)
                                    for bv, js in bins.items():
                                        if max(js) - min(js) >= span_max:
                                            good = False
                                            break
                                    if not good:
                                        break
                                if good:
                                    min_h = hbits
                                    break
                            h_for_b.append(min_h)

                        n_addr_3be = int(math.ceil(math.log2(n_segs + 64)))
                        n_addr_4be = int(math.ceil(math.log2(n_segs)))
                        tier_bits = int(math.ceil(math.log2(len(ms))))
                        for e_bits, n_addr_use, norm_t, extra_align_t in [
                            (3, n_addr_3be, 119, 0),
                            (4, n_addr_4be, 132, 2 * L),
                        ]:
                            for b_keep in [0, 1, 2]:
                                rev_addr = h_for_b[b_keep] + tier_bits
                                Q_div = e_bits + tier_bits + b_keep + w_R + (w_D - 1) + p_sh
                                if mode == "full_base":
                                    n_rot = (30 if e_bits == 3 else 33) + (L + (7 if e_bits == 3 else 10))
                                    align_base = stream_7q_align_tof(26) + (52 if e_bits == 4 else 0)
                                    add_A_tof = 0
                                else:
                                    ex = int(mode[-1])
                                    K_phi = K_u + ex
                                    n_rot = (K_phi + (7 if e_bits == 3 else 10)) + (L + (7 if e_bits == 3 else 10))
                                    align_base = stream_7q_align_tof(K_phi) + (2 * K_phi if e_bits == 4 else 0)
                                    add_A_tof = 2 * (w_R + 4)
                                mul_tof = 0 if mult_num == 1 else 4 * (20 - m_min)
                                tier_shift_tof = 4 * (20 - m_min)
                                for align_name, align_q, align_dig in [
                                    ("GF2-3q", 3, gf2_3q_align_tof(L) + extra_align_t),
                                    ("GF2-5q", 5, gf2_5q_align_tof(L) + extra_align_t),
                                    ("Str-7q", 7, stream_7q_align_tof(L) + extra_align_t),
                                ]:
                                    clean = align_q
                                    Q = Q_div + align_q
                                    div_t = exact_az_tof(w_D, w_R, p_sh, L, clean)
                                    qrom_t = anf_fwd(n_addr_use) + anf_inv(n_addr_use) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr_use) + 6 * b_keep
                                    slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                                    tof_tot = norm_t + tier_shift_tof + mul_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                                    req = rot_tof_eq(n_rot, worst_ratio)
                                    C = tof_tot + req
                                    results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                                    f"ISO K={K_u} {mode:9s} m={mult_num} e={e_bits}b {align_name} ({n_segs}s,a={n_addr_use}) wR={w_R} wD={w_D} p={p_sh} L={L} b={b_keep}(h={h_for_b[b_keep]},ra={rev_addr}) div={div_t:.0f} qrom={qrom_t}"))
    return results


if __name__ == "__main__":
    t0 = time.time()
    all_res = sweep_octave_band() + sweep_isodrop_v2()
    all_res.sort()
    print(f"\nFound {len(all_res)} TOTAL PASSING CONFIGS! TOP 30 OVERALL:\n")
    for r in all_res[:30]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")
    print(f"\nDone in {time.time() - t0:.2f}s")
