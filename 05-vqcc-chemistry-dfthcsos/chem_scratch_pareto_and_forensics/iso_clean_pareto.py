"""Fast (<5s) exact diagnostic + Pareto table for ISO-DROP & OCTAVE-BAND AZ-STNRD (NO clamping bug!)."""
from __future__ import annotations

import math
import time
import numpy as np

from grand_pareto_v2 import (
    MAX_X, REL_TOL, sim_az_stnrd_int, exact_az_tof,
    anf_fwd, anf_inv, rot_tof_eq, gf2_3q_align_tof, gf2_5q_align_tof, stream_7q_align_tof,
)


def exact_az_tof_var(w_D: int, w_R: int, p_sh: int, L: int, clean: int, const_msb: bool) -> float:
    if const_msb:
        return exact_az_tof(w_D, w_R, p_sh, L, clean)
    drop = w_R - w_D
    m_d = w_D  # no constant MSB!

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


def run_clean() -> None:
    print("=" * 118)
    print("CLEAN NO-CLAMP ISO-DROP + QUANT-C + AZ-STNRD + +3q GF(2) ALIGNER PARETO SWEEP")
    print("=" * 118)
    results = []

    for K_u in [7, 8, 9]:
        for mult_num, p2, modes in [
            (1, 0, ["full_base"]),
            (3, 2, ["full_base", "zero_lo_2", "zero_lo_3"]),
            (5, 3, ["zero_lo_2"]),
        ]:
            # Build Iso-Drop partition with threshold 1.003 (so NO segment underflows 1.000; check max!)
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
            m_min, m_max = ms[0], ms[-1]
            n_segs = len(segs)
            # Check exact scaled min & max including slope span!
            lo_all, hi_all = 9.0, 0.0
            for a, m in segs:
                h = 2.0 ** -m; uc = a + 0.5 * h
                sc_mid = mult_num * (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (2.0 ** p2)
                sp = sc_mid * 0.375 * h / uc
                lo_all = min(lo_all, sc_mid - sp)
                hi_all = max(hi_all, sc_mid + sp)
            # If lo_all >= 1.0 and hi_all < 2.0 => const_msb = True (0 extra bits)!
            # Otherwise shift d0_full right by 1? Wait: if lo_all >= 0.98 and hi_all < 2.04, just scale down by 0.5?
            # No! In binary, `w_D` without const_msb can hold [0.98, 2.04) * 2^(w_D-2) (just +1 bit to w_D and w_R)!
            # Even better: check if mult=1/3/5 with threshold=1.005 gives [1.0, 2.0) directly!
            const_msb = (lo_all >= 1.000 and hi_all < 2.000)
            extra_sh = 0 if hi_all < 2.000 else 1  # if hi_all >= 2.0, shift D_al down by 1 (uses 1 more bit in w_R, w_D)
            print(f"  ISO K_u={K_u} m={mult_num}/2^{p2}: {n_segs:3d}s m={ms} D_rng=[{lo_all:.4f},{hi_all:.4f}] const_msb={const_msb}")

            for w_R, w_D, p_sh, L, b_r, b_c in [
                (19, 17, 2, 18, 9, 8), (18, 17, 3, 18, 9, 8), (19, 17, 3, 19, 9, 8),
                (18, 16, 3, 18, 8, 8), (19, 16, 2, 18, 8, 8), (20, 16, 0, 18, 8, 8),
                (17, 16, 3, 17, 8, 8), (18, 16, 2, 17, 8, 8), (19, 16, 0, 17, 8, 8),
                (17, 15, 3, 17, 8, 7), (18, 15, 2, 17, 8, 7), (19, 15, 0, 17, 8, 7),
                (16, 15, 3, 16, 7, 7), (17, 15, 2, 16, 7, 7), (18, 15, 0, 16, 7, 7),
                (16, 14, 3, 16, 7, 6), (17, 14, 2, 16, 7, 6),
                (15, 14, 3, 15, 7, 6), (16, 14, 2, 15, 7, 6), (17, 14, 0, 15, 7, 6),
            ]:
                drop = w_R - w_D
                sh_off = w_R - 21 - p2 - extra_sh + m_min
                if drop < 0 or L > p_sh + w_R - 1 or sh_off < 0:
                    continue
                for mode in modes:
                    ok = True
                    worst_ratio = 0.0
                    tier_ranges = {}
                    for idx_s, (a, m) in enumerate(segs):
                        r_bits = 20 - m
                        sh_t = w_R - 21 - p2 - extra_sh + m
                        h = 2.0 ** -m
                        uc = a + 0.5 * h
                        d0_u = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h / (1.0 + 3.0 * (0.5 * h) ** 2 / (64.0 * uc * uc))
                        d0_full = math.ldexp(mult_num * d0_u / (2.0 ** p2), w_R - 1 - extra_sh)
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
                            d_q2 = (center0 + dc) + change
                            if d_q2.max() >= (1 << w_D) or d_q2.min() <= 0:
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
                            min_h = w_D
                            for hbits in range(2, w_D + 1):
                                sh = w_D - hbits
                                good = True
                                for tm, rg in tier_ranges.items():
                                    bins = {}
                                    for local_j, (lo, hi, _) in enumerate(rg):
                                        for bv in range(lo >> sh, (hi >> sh) + 1):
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
                        d_qubits = (w_D - 1) if const_msb else w_D
                        for e_bits, n_addr_use, norm_t, extra_align_t in [
                            (3, n_addr_3be, 119, 0),
                            (4, n_addr_4be, 132, 2 * L),
                        ]:
                            for b_keep in [0, 1, 2]:
                                rev_addr = h_for_b[b_keep] + tier_bits
                                Q_div = e_bits + tier_bits + b_keep + w_R + d_qubits + p_sh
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
                                mul_tof = 0 if mult_num == 1 else (4 * (20 - m_min) if mult_num == 3 else 6 * (20 - m_min))
                                tier_shift_tof = 4 * (20 - m_min)
                                for align_name, align_q, align_dig in [
                                    ("GF2-3q", 3, gf2_3q_align_tof(L) + extra_align_t),
                                    ("GF2-5q", 5, gf2_5q_align_tof(L) + extra_align_t),
                                    ("Str-7q", 7, stream_7q_align_tof(L) + extra_align_t),
                                ]:
                                    clean = align_q
                                    Q = Q_div + align_q
                                    div_t = exact_az_tof_var(w_D, w_R, p_sh, L, clean, const_msb)
                                    qrom_t = anf_fwd(n_addr_use) + anf_inv(n_addr_use) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr_use) + 6 * b_keep
                                    slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                                    tof_tot = norm_t + tier_shift_tof + mul_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                                    req = rot_tof_eq(n_rot, worst_ratio)
                                    C = tof_tot + req
                                    results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                                    f"ISO K={K_u} {mode:9s} m={mult_num} e={e_bits}b {align_name} ({n_segs}s,a={n_addr_use}) wR={w_R} wD={w_D}({'c' if const_msb else 'v'}) p={p_sh} L={L} b={b_keep}(h={h_for_b[b_keep]},ra={rev_addr}) div={div_t:.0f} qrom={qrom_t}"))

    results.sort()
    print(f"\nFound {len(results)} PASSING ISO-DROP configs! TOP 25 BY SCORE = Q * C:\n")
    for r in results[:25]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    run_clean()
    print(f"\nDone in {time.time() - t0:.2f}s")
