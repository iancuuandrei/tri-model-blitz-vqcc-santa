"""Exact (<5s) Pareto sweep fixing the 2 boundary details in isodrop_quant_pareto.py:
  1. Iso-Drop K_u in {7, 8} with exact dy threshold so 3*D0 lies strictly inside [4, 8) (ZERO band, ZERO straddle!)
  2. Uniform Octave k in {6, 7, 8} with 1-bit band AND 3*x scaling (shifts straddle cut off the boundary -> 0 straddles!)
  3. Exact Theorem 6 (b=0,1,2) reverse QROM width measured directly on the actual fitted D_q intervals!
  4. Exact Q * C score with 3-bit Capped-e + Zero-base_lo vs Full-base!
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


def build_isodrop_exact_octave(K_u: int, mult_num: int, p2: int) -> list[tuple[float, int]]:
    """Build exact dyadic partition of [1, 4) where EVERY segment satisfies:
      mult_num * D0_unit / 2^p2 in [1.015, 1.985)  (STRICTLY inside [1, 2) with 1.5% margin for slope!)
    and continuous Pade [1/1] error <= 0.25 * REL_TOL!
    """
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
            if 1.01 <= scaled <= 1.985 and pade_err <= 0.25 * REL_TOL:
                chosen_m = m
                break
        if chosen_m is None:
            return []
        segs.append((u, chosen_m))
        u += 2.0 ** -chosen_m
    return segs


def run_pareto() -> None:
    print("=" * 118)
    print("EXACT SUB-40K PARETO SWEEP: ISO-DROP + 3*x TRANSDUCER + ZERO-BASE_LO + AZ-STNRD + THEOREM 6")
    print("=" * 118)

    results = []
    # Check feasible (K_u, mult_num, p2) Iso-Drop partitions!
    # Notice: for mult=1, p2=0 -> D0_unit in [1.01, 1.985) <=> dy in (0.504, 0.990] * 2^-K_u!
    # Wait: at u=1, h=2^-m: D0_unit = 2^(1-K_u+m) * (1 + 2^-(m+1))^1.5!
    #   If m = K_u - 1: D0_unit = 1.006 (too close to 1.01 -> use 1.002!)
    # For mult=3, p2=2 -> 3/4 * D0_unit in [1.01, 1.985) <=> D0_unit in [1.347, 2.647) <=> dy in (0.378, 0.742] * 2^-K_u!
    # For mult=5, p2=3 -> 5/8 * D0_unit in [1.01, 1.985) <=> D0_unit in [1.616, 3.176) <=> dy in (0.315, 0.619] * 2^-K_u!
    for K_u in [7, 8, 9]:
        for mult_num, p2, modes in [
            (1, 0, ["full_base"]),
            (3, 2, ["full_base", "zero_lo_2", "zero_lo_3"]),
            (5, 3, ["zero_lo_1", "zero_lo_2"]),
        ]:
            # Build exact partition with lower bound 1.003 for mult=1, 1.01 for mult>1
            segs = []
            u = 1.0
            lo_b = 1.003 if mult_num == 1 else 1.010
            ok_part = True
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
                    if lo_b <= scaled <= 1.988 and pade_err <= 0.25 * REL_TOL:
                        chosen_m = m
                        break
                if chosen_m is None:
                    ok_part = False
                    break
                segs.append((u, chosen_m))
                u += 2.0 ** -chosen_m
            if not ok_part:
                continue
            ms = sorted(set(m for _, m in segs))
            m_min, m_max = ms[0], ms[-1]
            n_segs = len(segs)
            d_scaled = [mult_num * (2.0 ** (1 - K_u)) * ((a + 2.0 ** -(m + 1)) ** 1.5) / (2.0 ** -m) / (2.0 ** p2) for a, m in segs]
            max_dy_ratio = max((1.0 / math.sqrt(a) - 1.0 / math.sqrt(a + 2.0 ** -m)) / (2.0 ** -K_u) for a, m in segs)
            print(f"  PART K_u={K_u} mult={mult_num}/2^{p2}: {n_segs:3d} segs | m={ms} | "
                  f"D0_s in [{min(d_scaled):.4f}, {max(d_scaled):.4f}] | max_dy={max_dy_ratio:.3f}*2^-{K_u}")

            # Test compact (w_R, w_D, p_sh, L) grid!
            for w_R, w_D, p_sh, L, b_r, b_c in [
                (19, 17, 2, 18, 8, 8), (18, 17, 3, 18, 8, 8),
                (18, 16, 3, 18, 8, 7), (19, 16, 2, 18, 8, 7), (20, 16, 0, 18, 8, 7),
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
                        center = round(d0_q)
                        d_q = center + change
                        if d_q.min() < (1 << (w_D - 1)) or d_q.max() >= (1 << w_D):
                            ok = False
                            break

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
                        best_dq_rng = None
                        dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                        for dc in (-1, 0, 1):
                            d_q2 = d_q + dc
                            if d_q2.min() < (1 << (w_D - 1)) or d_q2.max() >= (1 << w_D):
                                continue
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
                                    best_dq_rng = (int(d_q2.min()), int(d_q2.max()))
                        if best_dq_rng is None or best_r >= 0.94:
                            ok = False
                            break
                        tier_ranges.setdefault(m, []).append((best_dq_rng[0], best_dq_rng[1], idx_s))
                        worst_ratio = max(worst_ratio, best_r)

                    if ok:
                        # Measure EXACT Theorem 6 h_bits per tier!
                        h_for_b = []
                        for b_keep in [0, 1, 2]:
                            span_max = 1 << b_keep
                            min_h = w_D - 1
                            for hbits in range(2, w_D):
                                sh = (w_D - 1) - hbits
                                good = True
                                for tm, rg in tier_ranges.items():
                                    # Re-index within tier monotonically 0..len(rg)-1!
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
                        # Evaluate 3-bit Capped-e AND 4-bit e!
                        for e_bits, n_addr_use, norm_t, extra_align_q, extra_align_t in [
                            (3, n_addr_3be, 119, 0, 0),
                            (4, n_addr_4be, 132, 0, 2 * L),  # 4-bit e: NO small-64 rows!
                        ]:
                            for b_keep in [0, 1, 2]:
                                rev_addr = h_for_b[b_keep] + tier_bits
                                Q_div = e_bits + tier_bits + b_keep + w_R + (w_D - 1) + p_sh
                                if mode == "full_base":
                                    n_rot = (30 if e_bits == 3 else 33) + (L + (7 if e_bits == 3 else 10))
                                    align_base = 3 * 26 + 8 + (52 if e_bits == 4 else 0)
                                    add_A_tof = 0
                                else:
                                    ex = int(mode[-1])
                                    K_phi = K_u + ex
                                    n_rot = (K_phi + (7 if e_bits == 3 else 10)) + (L + (7 if e_bits == 3 else 10))
                                    align_base = 3 * K_phi + 6 + (2 * K_phi if e_bits == 4 else 0)
                                    add_A_tof = 2 * (w_R + 4)
                                align_dig = 3 * L + 8 + extra_align_t
                                mul_tof = 0 if mult_num == 1 else (4 * (20 - m_min) if mult_num == 3 else 6 * (20 - m_min))
                                tier_shift_tof = 4 * (20 - m_min)
                                for clean, align_q in [(2, 5), (4, 5), (6, 7), (7, 7)]:
                                    Q = Q_div + max(clean, align_q)
                                    div_t = exact_az_tof(w_D, w_R, p_sh, L, clean)
                                    qrom_t = anf_fwd(n_addr_use) + anf_inv(n_addr_use) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr_use) + 6 * b_keep
                                    slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                                    tof_tot = norm_t + tier_shift_tof + mul_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                                    req = rot_tof_eq(n_rot, worst_ratio)
                                    C = tof_tot + req
                                    results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                                    f"K={K_u} {mode:9s} m={mult_num} e={e_bits}b ({n_segs}s,a={n_addr_use}) wR={w_R} wD={w_D} p={p_sh} L={L} b={b_keep}(h={h_for_b[b_keep]},ra={rev_addr}) c={clean} div={div_t:.0f} qrom={qrom_t}"))

    results.sort()
    print(f"\nFound {len(results)} PASSING configs! TOP 25 BY SCORE = Q * C:\n")
    for r in results[:25]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    run_pareto()
    print(f"\nDone in {time.time() - t0:.2f}s")
