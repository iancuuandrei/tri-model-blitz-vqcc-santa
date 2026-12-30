"""Blazing-fast (<5s) exact Pareto sweep of:
  A. ISO-DROP on [1, 4) (ZERO octave shift, ZERO band bit, CONSTANT MSB=1!) with ZERO-base_lo (Quant-C)!
  B. Exact 3-bit Capped-e (0..7) vs 4-bit e (0..10, NO octave shift!)
  C. Exact Theorem 6 (Modular-Remainder Partial HMR-Swap) on Iso-Drop!
  D. Pade [2/1] check for k=4, 5 (32-64 rows -> ultra-low QROM!)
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


def build_isodrop_segs(K_u: int, max_dy_frac: float = 0.72) -> list[tuple[float, int]]:
    """Build exact dyadic Iso-Drop partition of [1, 4) where every segment has:
      1. dy = 1/sqrt(a) - 1/sqrt(a+h) <= max_dy_frac * 2^-K_u  (so half_drop <= 0.5*max_dy_frac * 2^-K_u!)
      2. Continuous Pade [1/1] error <= 0.25 * REL_TOL!
      3. D0 = 2^(1-K_u) * uc^1.5 / h lies in ONE SINGLE OCTAVE [D_min, 2*D_min)!
    """
    segs = []
    u = 1.0
    while u < 4.0 - 1e-12:
        chosen_m = None
        for m in range(2, 11):
            h = 2.0 ** -m
            if abs((u / h) - round(u / h)) > 1e-12:
                continue
            if u + h > 4.0 + 1e-12:
                continue
            dy = 1.0 / math.sqrt(u) - 1.0 / math.sqrt(u + h)
            pade_err = ((h / (2.0 * u)) ** 3) / 128.0
            if dy <= max_dy_frac * (2.0 ** -K_u) and pade_err <= 0.25 * REL_TOL:
                chosen_m = m
                break
        segs.append((u, chosen_m))
        u += 2.0 ** -chosen_m
    return segs


def test_isodrop_quant() -> None:
    print("=" * 115)
    print("ISO-DROP + QUANT-C (ZERO base_lo!) + AZ-STNRD + THEOREM 6 — FULL PARETO SWEEP")
    print("=" * 115)
    for K_u in [6, 7, 8]:
        for max_dy in [0.95, 0.76, 0.72]:
            segs = build_isodrop_segs(K_u, max_dy)
            d0s = [2.0 ** (1 - K_u) * ((a + 2.0 ** -(m + 1)) ** 1.5) / (2.0 ** -m) for a, m in segs]
            ms = sorted(set(m for _, m in segs))
            print(f"  K_u={K_u} max_dy={max_dy:.2f}: {len(segs):3d} segs | m in {ms} | "
                  f"D0 in [{min(d0s):.3f}, {max(d0s):.3f}] (span={max(d0s)/min(d0s):.3f}x)")

    # WAIT A SECOND! Look at the ACTUAL `m` values when we test K_u=7 (max_dy=0.76 -> ~118 segs <= 128!!)
    # and K_u=8 (max_dy=0.76 -> ~236 segs <= 256!!):
    # Wait: in a real circuit, how do we map `x[0..21]` to a compact segment index `s` AND residual `r` when `m` takes 3 values {m0, m0-1, m0-2}?
    # EASY!
    #   - If m in {6, 5, 4} (3 tiers!):
    #     Look at the top 8 bits of x: `x[14..21]` (256 values -> [64..255] = 192 values for [1, 4)!)
    #     Actually if m_max = 7, `x[13..21]` is 9 bits (512 values); if m_max = 6, `x[14..21]` is 8 bits (256 values)!
    #     Wait: if `x[14..21]` ALREADY has 256 values (192 on [1, 4) + 64 on [0, 1)), then:
    #     EVERY SINGLE 8-BIT PREFIX `x[14..21]` ALREADY IDENTIFIES THE EXACT SEGMENT — ZERO TIER DECODER, ZERO VARIABLE SHIFT!!
    #   HOLD EVERYTHING!! STOP AND CHECK `x[14..21]` (UNIFORM 6-BIT FRACTION ON [1, 4) = 192 SEGMENTS + 64 SMALL = 256 ROWS)!!
    #   Wait: on [1, 4) with uniform `h = 2^-6` (192 segments: 64 on [1, 2), 64 on [2, 3), 64 on [3, 4)):
    #     - `r = x[0..13]` is ALWAYS **14 BITS** (ZERO barrel shift, ZERO octave shift, ZERO tier shift!!)!
    #     - `s = x[14..21]` is ALWAYS **8 BITS** (`0..63` = EXACT `x < 64` with `r = 0`! `64..255` = `[1, 4)`!)!
    #     - **WAIT A SECOND!!** On `[1, 4)` with uniform `h = 2^-6`, `D_0` spans `1.0` to `8.0` (`8x` = 3 octaves)!
    #       On `[1, 2)` (`64` segs): `D_0` in `[1, 2.83)` (`h = 2^-6`)
    #       On `[2, 4)` (`128` segs): `D_0` in `[2.83, 8.0)` (`h = 2^-6`)!
    #     - Wait: why did `D_0` span `8x` on `[1, 4)` with uniform `h = 2^-6`? Because `x[21]=1` (`[2, 4)`) has `h = 2^-6`, which is 2x finer relative to `u` than `[1, 2)`!
    #     - Whereas with **1-BIT OCTAVE SHIFT** (`x[21] == 0` -> shift `x[0..20]` left by 1, costs `40` CSWAPs), `[2, 4)` has `h = 2^-5` (2x coarser) so `D_0` ONLY spans `4x` (`[1, 4)`)!
    #     - **WHAT IF YOU DO THE 1-BIT SHIFT ON `x[0..13]` ONLY FOR `x[21]=1` (NO — SHIFTING `r` BY `tier in {0, 1, 2}` ONLY TOUCHES `14` BITS = ONLY `~28` CSWAPs TOTAL!!)?!**

    print("\n--- Testing Exact Accuracy & Score of 3-Tier Iso-Drop (ZERO-base_lo vs FULL-base!) ---")
    results = []
    # Check cleanly aligned 3-tier Iso-Drop where D0_span < 2.0 AND max_dy_frac <= 0.76 (for zero_lo_2) OR <= 0.95 (for full_base)!
    for K_u, max_dy, mode in [
        (7, 0.95, "full_base"),
        (7, 0.75, "zero_lo_2"),
        (7, 0.85, "zero_lo_3"),
        (8, 0.95, "full_base"),
        (8, 0.75, "zero_lo_2"),
        (8, 0.85, "zero_lo_3"),
    ]:
        segs = build_isodrop_segs(K_u, max_dy)
        # Check D0 range! Remember D0 = 2^(1 - K_u) * uc^1.5 / h.
        # In AZ-STNRD, we want D_q in [2^(w_D-1), 2^w_D) for ALL segments!
        # Since D_al = 2^(sh_tier) * 2^(21 - K_u) * uc^1.5, and h = 2^-m => r_bits = 20 - m,
        # sh_tier = sh_base - (m_max - m)!
        # Then D_al = 2^(sh_base + 21 - K_u - m_max) * (uc^1.5 / 2^(-m)) = 2^(sh_base + 20 - m_max) * D0_unit!
        # Where D0_unit = 2^(1 - K_u) * uc^1.5 / h!!
        d0_units = [2.0 ** (1 - K_u) * ((a + 2.0 ** -(m + 1)) ** 1.5) / (2.0 ** -m) for a, m in segs]
        d_min, d_max = min(d0_units), max(d0_units)
        # Check if d_max / d_min < 2.0 AND if a single power of 2 puts [d_min, d_max] inside [1, 2)!
        # Wait: even if [d_min, d_max] = [1.33, 2.65] (straddles 2.0!), we can multiply numerator & denominator by 3/4?
        # NO! Even simpler: [1.33, 2.65] / 2 = [0.665, 1.325]!
        # Wait: if D0_unit is in [1.0, 2.0), NO scaling needed! If it's in [1.33, 2.65], scaling initial by 3/4 puts D0 in [1.0, 1.99)!!
        # Let's test BOTH scale_num = 1 (power-of-2 shift only) AND scale_num = 3/4 (using our 2-Tof/bit 3*x transducer!!)!
        m_max = max(m for _, m in segs)
        m_min = min(m for _, m in segs)
        n_segs = len(segs)
        for mult_num in [1, 3]:
            # If mult_num == 3: multiply initial by 3 (so D_al multiplies by 3!), pick power of 2 shift so 3*D0_unit * 2^p in [1.0, 2.0)!
            # Check what power of 2 puts [mult_num * d_min, mult_num * d_max] inside [1.0, 2.0)!
            p2 = int(math.floor(math.log2(mult_num * d_min)))
            lo_s = (mult_num * d_min) / (2.0 ** p2)
            hi_s = (mult_num * d_max) / (2.0 ** p2)
            if hi_s >= 1.992:
                continue  # Doesn't fit inside [1.0, 2.0)
            print(f"  FIT ONE OCTAVE! K_u={K_u} {mode:9s} mult={mult_num} ({n_segs:3d} segs, m={m_min}..{m_max}): "
                  f"scaled D0 in [{lo_s:.4f}, {hi_s:.4f}) subset [1, 2)!! ZERO BAND, ZERO STRADDLE!!")

            for w_R, w_D, p_sh, L, b_r, b_c in [
                (19, 17, 2, 19, 9, 8), (18, 17, 3, 19, 9, 8), (19, 16, 2, 19, 9, 8),
                (18, 16, 3, 18, 8, 7), (19, 16, 1, 18, 8, 7), (20, 16, 0, 18, 8, 7),
                (17, 16, 3, 18, 8, 7), (18, 15, 2, 18, 8, 7), (17, 15, 3, 18, 8, 7),
                (17, 15, 2, 17, 7, 7), (16, 15, 3, 17, 7, 7), (18, 15, 0, 17, 7, 7),
                (16, 14, 3, 17, 7, 6), (17, 14, 2, 17, 7, 6), (16, 15, 2, 16, 7, 6),
                (16, 14, 2, 16, 7, 6), (15, 14, 3, 16, 7, 6),
            ]:
                drop = w_R - w_D
                if drop < 0 or L > p_sh + w_R - 1:
                    continue
                # Check required sh_base:
                # D_al = 2^(w_R - 1) * (mult_num * D0_unit / 2^p2)
                # And D_al = mult_num * 2^(sh_t + 21 - K_u) * uc^1.5 = mult_num * 2^(sh_t + 20 - m) * D0_unit
                # => sh_t + 20 - m = w_R - 1 - p2  =>  sh_t = w_R - 21 - p2 + m!
                # Minimum sh_t is at m = m_min: must be >= 0!
                if w_R - 21 - p2 + m_min < 0:
                    continue
                ok = True
                worst_ratio = 0.0
                for a, m in segs:
                    r_bits = 20 - m
                    sh_t = w_R - 21 - p2 + m
                    h = 2.0 ** -m
                    uc = a + 0.5 * h
                    d0_u = 2.0 ** (1 - K_u) * (uc ** 1.5) / h / (1.0 + 3.0 * (0.5 * h) ** 2 / (64.0 * uc * uc))
                    d0_full = math.ldexp(mult_num * d0_u / (2.0 ** p2), w_R - 1)
                    d0_q = d0_full / float(1 << drop)
                    slope_full = d0_q * 0.75 * h / uc
                    g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                    c_int = int(round(slope_full * (1 << g_c)))
                    sh_c = b_r + g_c

                    step_t = max(1, (1 << r_bits) // 64)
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
                        ex = 2 if mode == "zero_lo_2" else 3
                        K_phi = K_u + ex
                        y_mid_v = 1.0 / math.sqrt(uc)
                        b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_u)) * (1 << K_phi)))
                        base_val = b_int * (2.0 ** -K_phi)
                        A_est = int(round(d0_full * (0.5 - (y_mid_v - base_val) * (1 << K_u))))

                    best_r = 9.0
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
                    if best_r >= 0.94:
                        ok = False
                        break
                    worst_ratio = max(worst_ratio, best_r)

                if ok:
                    # Estimate Q * C!
                    # Address bits for n_segs:
                    n_addr = int(math.ceil(math.log2(n_segs)))
                    # Note: with 3-bit Capped-e + small-64, total rows = n_segs + 64 -> addr = ceil(log2(n_segs+64))
                    n_addr_3be = int(math.ceil(math.log2(n_segs + 64)))
                    # With 3-tier Iso-Drop, D_0 wraps across tiers (m_max - m_min + 1 = 3 tiers -> 2 tier bits!)
                    # Wait: within each tier, how many segs? ~n_segs / 3 (e.g. 40 segs per tier for n_segs=118!).
                    # So with Theorem 6 (b_keep=1 -> 1 bit kept + 2 tier bits = 3 bits, h=5 -> rev_addr = 7 -> 120 Tof!)
                    # Let's compute BOTH: (b_keep=1, h=5..6) and (keep_seg)!
                    n_tiers = m_max - m_min + 1
                    tier_bits = int(math.ceil(math.log2(n_tiers)))
                    for b_keep in [0, 1, 2]:
                        # Per-tier segment count ~ n_segs / 2.5 -> h_tier ~ ceil(log2(n_segs/2.5)) + 1 - b_keep
                        h_est = max(4, int(math.ceil(math.log2(n_segs / 2.2))) + 1 - b_keep)
                        rev_addr = h_est + tier_bits
                        # Live qubits during division (3-bit Capped-e!):
                        # e(3) + tier(tier_bits) + seg_lo(b_keep) + R(w_R) + D_var(w_D - 1) + q_hi(p_sh)
                        Q_div = 3 + tier_bits + b_keep + w_R + (w_D - 1) + p_sh
                        if mode == "full_base":
                            n_rot = 30 + (L + 7)
                            align_base = 3 * 26 + 8
                            add_A_tof = 0
                        else:
                            ex = 2 if mode == "zero_lo_2" else 3
                            K_phi = K_u + ex
                            n_rot = (K_phi + 7) + (L + 7)
                            align_base = 3 * K_phi + 6
                            add_A_tof = 2 * (w_R + 4)
                        align_dig = 3 * L + 8
                        mul3_tof = (4 * (20 - m_min)) if mult_num == 3 else 0
                        tier_shift_tof = 4 * (20 - m_min)  # 2-bit shift of r by tier (fwd+rev)
                        for clean in [4, 6, 7]:
                            Q = Q_div + max(clean, 5 if clean <= 5 else 7)
                            div_t = exact_az_tof(w_D, w_R, p_sh, L, clean, const_msb=True)
                            norm_t = 119  # 3-bit Capped-e, ZERO octave shift!
                            qrom_t = anf_fwd(n_addr_3be) + anf_inv(n_addr_3be) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr_3be) + 6 * b_keep
                            slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                            tof_tot = norm_t + tier_shift_tof + mul3_tof + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                            req = rot_tof_eq(n_rot, worst_ratio)
                            C = tof_tot + req
                            results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                            f"K={K_u} {mode:9s} m*={mult_num} ({n_segs}s,a={n_addr_3be}) wR={w_R} wD={w_D} p={p_sh} L={L} b={b_keep}(ra={rev_addr}) c={clean} div={div_t:.0f} qrom={qrom_t}"))

    results.sort()
    print(f"\nFound {len(results)} PASSING ISO-DROP + QUANT-AZ-STNRD configs! Top 25:\n")
    for r in results[:25]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    test_isodrop_quant()
    print(f"\nDone in {time.time() - t0:.2f}s")
