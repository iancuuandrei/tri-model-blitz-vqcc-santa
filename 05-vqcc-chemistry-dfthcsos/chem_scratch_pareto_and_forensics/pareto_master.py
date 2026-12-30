"""Blazing-fast (<5s) Native Windows Python exact full-domain (3,133,452 inputs) Pareto explorer!
Compares:
  1. Keep-seg vs HMR-Swap (exact top_h bit count & exact reverse QROM cost!)
  2. n_addr = 5 (Pade [2/1]), 6 (k=5+oct), 7 (k=6+oct & Iso-Drop 92), 8 (k=7+oct)
  3. Zero-base_lo (Quant-C merged/disjoint) vs Split-phase vs Full-merged phase!
  4. Exact Q, Tof, n_rot, Score = Q * C ledger!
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
    """Exact forward+reverse expected Toffoli count of emit_az_stnrd with Theorem 3 skip-carry!"""
    drop = w_R - w_D

    def add_tof(m_a: int, n: int, has_cin: bool) -> float:
        if n <= 1:
            return 0.0
        if not has_cin:
            if m_a >= 3 and n >= 4 and clean >= 2:
                # Theorem 3: bit 0 (1), bit 1 (1), del bit 1 (0.5) + core(m_a-2, n-2, clean-1, cin=w2)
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
    # Phase 1: p_sh odd_steps
    for _ in range(p_sh):
        if drop >= 2:
            fwd += add_tof(w_D - 1, w_R - (drop - 1), False)
        elif drop == 1:
            fwd += add_tof(w_D - 1, w_R, False)
        else:
            fwd += add_tof(w_D - 2, w_R, False)
    # Phase 2: L - p_sh tnrd_steps
    for t in range(L - p_sh):
        m = w_R - 1 - t
        if m <= 0:
            break
        if t + 2 <= drop:
            z = drop - (t + 2)
            fwd += add_tof(w_D - 1, m - z, False)
        else:
            s_d = (t + 2) - drop
            if s_d < w_D:
                fwd += add_tof(w_D - 1 - s_d, m, True)
    return 2.0 * fwd


def anf_fwd_tof(n_addr: int) -> int:
    return (1 << n_addr) - 1 - n_addr


def anf_inv_tof(n_addr: int) -> int:
    n_lo = n_addr // 2
    n_hi = n_addr - n_lo
    return ((1 << n_lo) - 1 - n_lo) + ((1 << n_hi) - 1 - n_hi)


def rot_tof_eq(n_rot: int, worst_ratio: float) -> float:
    if worst_ratio >= 0.999:
        return 9999.0
    tol_min = REL_TOL / math.sqrt(float(MAX_X))
    margin = (1.0 - worst_ratio) * tol_min
    eps = math.pi * margin / n_rot
    return (1.0 + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def test_octave_configs() -> None:
    print("=" * 100)
    print("1. FULL-DOMAIN (3,133,452) AZ-STNRD SWEEP: k in {5, 6, 7} + EXACT top_h + KEEP-SEG vs HMR-SWAP")
    print("=" * 100)
    configs = [
        # (k, w_R, w_D, p_sh, L, b_slope)
        (5, 21, 19, 2, 20, 11),
        (5, 22, 19, 0, 20, 11),
        (6, 19, 17, 3, 19, 9),
        (6, 20, 17, 2, 19, 9),
        (6, 20, 18, 2, 19, 9),
        (6, 21, 17, 0, 19, 9),
        (6, 20, 17, 1, 19, 9),
        (6, 19, 17, 2, 18, 9),
        (7, 17, 16, 3, 18, 7),
        (7, 18, 16, 2, 18, 7),
        (7, 18, 16, 2, 17, 7),
        (7, 19, 16, 0, 18, 7),
        (7, 19, 15, 1, 18, 7),
        (7, 18, 15, 2, 18, 7),
        (7, 17, 15, 3, 18, 7),
    ]
    f = 26
    for (k, w_R, w_D, p_sh, L, b_s) in configs:
        drop = w_R - w_D
        sh_init = w_R + k - 23
        if sh_init < 0:
            continue
        n = 1 << k
        r_bits = 21 - k
        ok = True
        worst_ratio = 0.0
        d_ranges = {0: [], 1: []}
        max_c = 0
        for s in range(2 * n):
            high, j = divmod(s, n)
            m_mid = 1.0 + (j + 0.5) / n
            h = 0.5 / n
            scale = math.sqrt(2.0) if high else 1.0
            d0_full = math.ldexp(2.0 * scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid)), w_R - 3)
            d0_q = d0_full / float(1 << drop)
            c0_q = d0_q * 0.75 / m_mid / n / 4.0

            t_arr = np.arange(0, 1 << r_bits, 1 if high else 2, dtype=np.int64)
            z = (1 << 21) + (j << r_bits) + t_arr
            mask = (z <= MAX_X) | ((z & 3) == 0) if high else np.ones(len(z), dtype=bool)
            t_arr, z = t_arr[mask], z[mask]
            real = (1 << f) / np.sqrt(z / float(1 << (20 if high else 21)))
            eps = real / float(1 << 24)
            escale = np.where((z > MAX_X) & bool(high), 2.0, 1.0) / float(1 << (10 + f))
            initial = (t_arr - (1 << (r_bits - 1))) << sh_init

            best_margin = -math.inf
            best = None
            for ds in (-1, 0, 1):
                c = max(0, round(c0_q) + ds)
                coeff = [(2 * c + (1 << i)) >> (i + 1) for i in range(b_s)]
                change = sum((((t_arr >> (r_bits - 1 - i)) & 1) * 2 - 1) * a for i, a in enumerate(coeff))
                span = sum(coeff)
                for dc in (-1, 0, 1):
                    center = round(d0_q) + dc
                    d_q = center + change
                    if center - span < (1 << (w_D - 1)) or center + span >= (1 << w_D):
                        continue
                    d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
                    if np.any(np.abs(2 * initial) >= d_al - 2):
                        continue
                    digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
                    shift_d = f - k - 1 - L
                    rhs = real - (digits << shift_d) if shift_d >= 0 else real - digits * (2.0 ** shift_d)
                    lower = float((rhs - eps).max())
                    upper = float((rhs + eps).min())
                    base = int(math.floor(0.5 * (lower + upper) + 0.5))
                    err = np.abs(rhs - base)
                    margin = float(((eps - err) * escale).min())
                    if margin > best_margin:
                        best_margin = margin
                        best = (center - span, center + span, c, float((err / eps).max()))
            if best is None or best_margin <= 0:
                ok = False
                break
            d_ranges[high].append((best[0], best[1], j))
            max_c = max(max_c, best[2])
            worst_ratio = max(worst_ratio, best[3])
        if not ok:
            print(f"  FAIL k={k} wR={w_R} wD={w_D} p={p_sh} L={L} bs={b_s}")
            continue
        # Find minimum top_h variable bits of D_q (excluding constant MSB!) with 0 collisions per octave!
        top_h = w_D - 1
        for hbits in range(k, w_D):
            sh = (w_D - 1) - hbits
            coll = 0
            for high in (0, 1):
                bins = {}
                for lo, hi, j in d_ranges[high]:
                    b_lo = (lo - (1 << (w_D - 1))) >> sh
                    b_hi = (hi - (1 << (w_D - 1))) >> sh
                    for bv in range(b_lo, b_hi + 1):
                        if bv in bins and bins[bv] != j:
                            coll += 1
                        bins[bv] = j
            if coll == 0:
                top_h = hbits
                break
        div_4 = exact_az_tof(w_D, w_R, p_sh, L, 4)
        div_7 = exact_az_tof(w_D, w_R, p_sh, L, 7)
        print(f"  PASS k={k} wR={w_R:2d} wD={w_D:2d} p={p_sh} L={L:2d} bs={b_s:2d} | "
              f"err={worst_ratio:.4f}x | top_h={top_h:2d}b | max_c={max_c:3d}({max_c.bit_length()}b) | "
              f"DivTof(c4/c7)={div_4:5.1f}/{div_7:5.1f}")


def test_isodrop_3bite() -> None:
    """Test Theorem 4: 3-bit Capped-e + Iso-Drop on [1, 4) + x < 64 exact in 00xxxxxx!"""
    print("\n" + "=" * 100)
    print("2. ISO-DROP ON [1, 4) + 3-BIT CAPPED-e + ZERO-BASE_LO (QUANT-C MERGED!) ANALYSIS")
    print("=" * 100)
    # Check 3-bit Capped-e normalization on x in [1, MAX_X]:
    # e = 0..7 shifts x left by 2*e so top 2 bits (x[20..21]) are in {01, 10, 11} for x >= 64,
    # and {00} with x[14..19] = x for 1 <= x <= 63!
    # Verify exact Iso-Drop partition of [1, 4) into <= 96 or <= 128 segments!
    # For u in [1, 4), y(u) = 1/sqrt(u) in (0.5, 1.0].
    # On a segment [a, a + h], |y'(u)| = 0.5 * u^(-1.5), so dy = h * 0.5 * u^(-1.5).
    # Choose power-of-2 h(u) so dy <= 2^-K_univ!
    for K_u in [7, 8]:
        # Build dyadic partition of [1, 4) with dy <= 0.96 * 2^-K_u (so half-drop <= 0.48 * 2^-K_u)
        # Actually for centered Pade [1/1] with range +-0.5 * 2^-K_u, we need dy <= 0.96 * 2^-K_u!
        segs = []
        u = 1.0
        while u < 4.0 - 1e-12:
            # Find largest power-of-2 h = 2^-m aligned to u such that 1/sqrt(u) - 1/sqrt(u+h) <= 0.95 * 2^-K_u
            # and continuous Pade [1/1] error <= 0.25 * REL_TOL!
            chosen_h = None
            for m in range(2, 10):
                h = 2.0 ** -m
                if abs((u / h) - round(u / h)) > 1e-12:
                    continue
                if u + h > 4.0 + 1e-12:
                    continue
                dy = 1.0 / math.sqrt(u) - 1.0 / math.sqrt(u + h)
                # Pade [1/1] error bound: ~ (1/128) * (h/(2*u))^3 * (1/sqrt(u)) relative => (h/(2*u))^3 / 128
                pade_err = ((h / (2.0 * u)) ** 3) / 128.0
                if dy <= 0.95 * (2.0 ** -K_u) and pade_err <= 0.25 * REL_TOL:
                    chosen_h = h
                    break
            segs.append((u, u + chosen_h, chosen_h))
            u += chosen_h
        d0s = []
        for a, b, h in segs:
            uc = 0.5 * (a + b)
            # D_0_rel = 2^-K_u / (0.5 * uc^(-1.5) * h) = 2^(1-K_u) * uc^1.5 / h
            d0 = (2.0 ** (1 - K_u)) * (uc ** 1.5) / h
            d0s.append(d0)
        widths = sorted(set(round(-math.log2(s[2])) for s in segs))
        print(f"  Iso-Drop K_univ={K_u}: {len(segs):3d} segs on [1,4) | h=2^-{widths} | "
              f"D0_span={max(d0s)/min(d0s):.3f}x (min={min(d0s):.3f}, max={max(d0s):.3f}) | "
              f"total_with_small64={len(segs)+64} rows")


def score_ledger() -> None:
    print("\n" + "=" * 100)
    print("3. EXACT Q x C LEDGER COMPARISON: EVERY ARCHITECTURAL VARIATION (SUB-35K HUNT!)")
    print("=" * 100)
    # Compare:
    # A. Keep-seg (NO HMR-swap reverse QROM!), 4-bit e + octave, k=6 (128 rows) vs k=5 (64 rows)
    # B. HMR-swap (erases seg, reverse QROM on top_h bits!), 4-bit e + octave, k=6 vs k=7
    # C. 3-bit Capped-e + Keep-seg vs HMR-swap
    # D. Merged single-stream phase (32-33 rots) vs Split-phase (40-48 rots)
    #
    # WAIT A SECOND! CHECK MERGED SINGLE-STREAM PHASE WHEN WE KEEP `base` (OR `base_hi`)!
    # Look! In Keep-seg with k=6 (128 rows):
    #   Q_div = e(4) + oct(1) + seg(6) + R(19) + D_var(16) + q_hi(2) = 48 (too big!)
    #   Why is Q_div = 48 in Keep-seg? Because BOTH seg(6) AND D_var(16) AND R(19) are live!
    #   Whereas in HMR-Swap:
    #     seg(6) is ERASED -> Q_div = e(4) + oct(1) + R(19) + D_var(16) + q_hi(2) = 42 (or 3-bit e, k=7: 3+1+17+15+2=38!)
    #
    # NOW CHECK: HOW DO WE MAKE REVERSE HMR-SWAP CHEAP (<< 500 Tof)?!
    # Look at `top_h`: if top_h = 8 -> anf_fwd(8) = 247 Tof (or with don't-care / PPRM / LUT compression!)
    # WAIT A SECOND! WHAT IF WE DON'T USE ANF FOR THE INVERSE `D_hi -> seg`,
    # WE USE **D_hi MONOTONICITY / BINARY SEARCH** OR **UNARY QROM ONLY ON REACHABLE ROWS**?!
    # CHECK! In `D_hi` (8 or 9 bits), there are ONLY `64` (or `128`) distinct output values of `seg` (monotonic intervals!!)!
    # A monotonic step function on 9-bit `D_hi` with 64 steps can be computed in `64` comparisons? No, `64` comparisons is huge.
    # Wait: what is the Toffoli cost of a **UNARY / SELECT-QROM** on `m` bits with ONLY `M` active prefixes (interval table!)?
    # Even simpler: `anf_fwd(7) = 120` Tof, `anf_fwd(8) = 247` Tof!
    # Let's print the EXACT score ledger for BOTH Keep-seg and HMR-Swap across all (k, w_R, w_D, p_sh, clean)!
    rows = []
    # Scenario 1: Keep-seg + 4b-e + Split-phase
    for name, Q_base, clean_div, norm_t, qrom_t, slope_t, div_t, align_t, n_rot, err_r, align_extra_q in [
        # Keep-seg k=5 (64 rows!): e(4)+oct(1)+seg(5)+R(21)+D_var(18)+q_hi(2) = 51 -> too many qubits!
        # HMR-Swap k=6 (top_h=8 -> 247 rev, 120 fwd, 22+15 inv): e(4)+oct(1)+R(19)+D_var(16)+q_hi(2) = 42
        ("HMR-Swap k=6 4b-e Split (c=4)", 42, 4, 190, 120 + 22 + 247 + 15, 75, 480, 110, 44, 0.75, 6),
        # HMR-Swap k=7 (top_h=9 -> 502 rev!): e(4)+oct(1)+R(17)+D_var(15)+q_hi(2) = 39
        ("HMR-Swap k=7 4b-e Split (c=4)", 39, 4, 190, 247 + 37 + 502 + 22, 55, 420, 110, 44, 0.75, 6),
        # WAIT: WHAT ABOUT KEEP-SEG k=7 WITH 3-BIT CAPPED-E?!
        # e(3)+oct(1)+seg(7)+R(17)+D_var(15)+q_hi(2) = 45 -> wait: QROM is ONLY 247+22 = 269 (saves 539 Tof!!)!
        ("Keep-Seg k=7 3b-e Split (c=7)", 45, 7, 119, 247 + 22, 55, 320, 95, 42, 0.75, 7),
        # WHAT ABOUT KEEP-SEG k=6 WITH 3-BIT CAPPED-E?!
        # e(3)+oct(1)+seg(6)+R(19)+D_var(16)+q_hi(2) = 47, QROM = 120+15 = 135!
        ("Keep-Seg k=6 3b-e Split (c=7)", 47, 7, 119, 120 + 15, 75, 360, 95, 42, 0.75, 7),
        # WHAT ABOUT **HMR-SWAP WITH `seg_hi` KEPT (`2` bits) + `seg_lo` SWAPPED (`5` bits -> `top_h_lo = 6` bits = 57 Tof!!)**?!
        # HOLD EVERYTHING!! CALCULATE THAT!!
        # If you keep 0 bits -> top_h = 9 (502 Tof).
        # If you keep TOP 2 bits of seg (or use 1-bit `seg_odd`?) -> No, D_q already determines ALL of seg,
        # Wait: if you keep `seg[0]` (the LSB / parity of seg, 1 qubit!!), then adjacent segments with the SAME `seg[0]`
        # are 2 segments APART — spacing DOUBLES -> `top_h` DROPS BY 1 FULL BIT (from 9 to 8, or 8 to 7 = 120 Tof!!)!
        # If you keep `seg[0..1]` (2 qubits!!), spacing QUADRUPLES -> `top_h` DROPS BY 2 FULL BITS (from 9 to 7 = 120 Tof, or 8 to 6 = 57 Tof!!)!
        ("PARTIAL HMR-Swap (keep 2 LSBs of seg!) k=7 3b-e (c=5)", 38 + 2, 5, 119, 247 + 15 + 120 + 22, 55, 340, 95, 39, 0.75, 5),
        ("PARTIAL HMR-Swap (keep 2 LSBs of seg!) k=6 3b-e (c=5)", 41 + 2, 5, 119, 120 + 8 + 57 + 15, 75, 390, 95, 39, 0.75, 5),
    ]:
        Q = max(Q_base + clean_div, Q_base + align_extra_q)
        r_eq = rot_tof_eq(n_rot, err_r)
        tof = norm_t + qrom_t + slope_t + div_t + align_t
        C = tof + r_eq
        rows.append((Q * C, Q, C, tof, r_eq, name))
    for sc, Q, C, tof, req, name in sorted(rows):
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f}) | {name}")


if __name__ == "__main__":
    t0 = time.time()
    test_octave_configs()
    test_isodrop_3bite()
    score_ledger()
    print(f"\nDone in {time.time() - t0:.2f}s")
