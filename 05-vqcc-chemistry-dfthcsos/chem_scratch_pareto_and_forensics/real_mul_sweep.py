"""Verify the exact 4x error drop from real truncated multiply (c * r_top) vs per-bit rounded shift-add!
AND run the FULL Pareto sweep of QUANT-AZ-STNRD + Theorem 6 + 3-bit Capped-e + NO-BAND (w_D+1) vs 1-bit BAND!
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


def test_real_mul_sweep() -> None:
    print("=" * 115)
    print("REAL TRUNCATED MULTIPLY D = center + ((c * r_top) >> sh_c) — FULL PARETO SWEEP (NO-BAND & ZERO-BASE_LO!)")
    print("=" * 115)

    # First verify s=8 error drop!
    k, w_R, w_D, p_sh, L, b_r, b_c = 7, 18, 16, 3, 18, 8, 8
    drop = w_R - w_D; sh_init = w_R + k - 22; n = 1 << k; r_bits = 21 - k
    high, j = 0, 8
    m_mid = 1.0 + (j + 0.5) / n; h = 0.5 / n
    val_d = (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
    K_seg = k + 1
    d0_full = math.ldexp(val_d, w_R - 1); d0_q = d0_full / (1 << drop)
    # Exact slope: delta_D = d0_q * 0.75 / m_mid * (r_c * 2^-21)
    # With r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1)) in [-2^(b_r-1), 2^(b_r-1)):
    #   r_c ≈ (r_top + 0.5) * 2^(r_bits - b_r)
    #   delta_D ≈ d0_q * 0.75 / (m_mid * n) * (r_top + 0.5) / 2^b_r
    # Multiply by integer c_int = round(d0_q * 0.75 / (m_mid * n) * 2^g_c) and shift right by (b_r + g_c)!
    slope_full = d0_q * 0.75 / (m_mid * n)  # full span across segment is slope_full; half-span is 0.5*slope_full!
    # Choose g_c so c_int fits in b_c bits:
    g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
    c_int = int(round(slope_full * (1 << g_c)))
    t_arr = np.arange(0, 1 << r_bits, 2, dtype=np.int64)
    z = (1 << 21) + (j << r_bits) + t_arr
    y_exact = 1.0 / np.sqrt(z / float(1 << 21))
    eps_y = y_exact * REL_TOL
    r_top = (t_arr >> (r_bits - b_r)) - (1 << (b_r - 1))
    sh_c = b_r + g_c
    # Exact floor/round shift of signed product: (c_int * (2*r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
    change = (c_int * (2 * r_top + 1) + (1 << sh_c)) >> (sh_c + 1)
    d_q = round(d0_q) + change
    d_al = (d_q << drop) | 1
    initial = (t_arr - (1 << (r_bits - 1))) << sh_init
    q_exdiv = (0.5 - (initial - 0.5) / d_al) * 2**-K_seg
    rhs_ex = y_exact - q_exdiv
    dig = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
    q_az = (dig + 0.5) * 2**-(K_seg + L)
    rhs_az = y_exact - q_az
    print(f"s=8 REAL MUL CHECK (wR={w_R}, wD={w_D}, p={p_sh}, L={L}, b_r={b_r}, b_c={b_c}):")
    print(f"  Exact-div quant-D err: {np.max(np.abs(rhs_ex - 0.5*(rhs_ex.min()+rhs_ex.max()))/eps_y):.4f}x (WAS 1.9129x!!)")
    print(f"  AZ-STNRD full err:     {np.max(np.abs(rhs_az - 0.5*(rhs_az.min()+rhs_az.max()))/eps_y):.4f}x (WAS 1.9663x!!)\n")

    # NOW SWEEP NO-BAND OCTAVE ARCHITECTURES!!
    # Look! Without a band bit, D spans [1.0, 4.0) (2 octaves = [2^(w_D-2), 2^w_D)!!):
    #   - high=0: scale*m^1.5 in [1.0, 2.828) -> D_q in [0.25, 0.707) * 2^w_D!
    #   - high=1: sqrt(2)*m^1.5 in [1.414, 4.0) -> D_q in [0.354, 1.000) * 2^w_D!
    #   - WAIT A SECOND! ZERO BAND BIT, ZERO STRADDLE, ZERO BAND CSWAP, ZERO EXTRA ROTATION!
    #   - What if we check BOTH:
    #     (A) NO-BAND (D_q in [2^(w_D-2), 2^w_D), K_seg = k+1 for ALL segments! Wait: when high=1, slope is sqrt(2)x smaller,
    #         so high=1 ALREADY has D_q in [0.354, 1.0)*2^w_D, and high=0 has D_q in [0.25, 0.707)*2^w_D!)
    #     (B) NO-BAND with 1-bit high-dependent shift (since `high` is ALREADY a 1-bit qubit!):
    #         Wait: `high` is ALREADY known!
    #         Check! For `high=0`: u^1.5 in [1.0, 2.828). For `high=1`: sqrt(2)*u^1.5 in [1.414, 4.0).
    #         If we don't shift `high=1` at all, `D` spans [1.0, 4.0) = 4x (needs 2 extra MSB bits -> w_D is 1 bit wider).
    #         If we shift `high=1` right by 1 (`K_seg = k + 1 + high`? Wait: `high=1` has `1/sqrt(2u)`, max drop is 0.354*2^-k < 0.71*2^-(k+1) -> still > 0.5*2^-(k+1), so K_seg = k+1 for both!).
    #     (C) 1-BIT BAND with slight scale? Wait: ONLY 1 segment straddled 2.000!
    #         If we simply allow `D_q` to have `w_D` bits with MSB=1 EXCEPT for that 1 segment? No, NO-BAND uses the EXACT same qubits as 1-bit BAND (0 band qubit + w_D qubits == 1 band qubit + (w_D-1) qubits!), AND saves 40 Toffolis + 1 rotation + 2x QROM!!
    # Let's test NO-BAND directly right now!
    results = []
    for k in [5, 6, 7]:
        n = 1 << k
        r_bits = 21 - k
        # NO-BAND: K_seg = k + 1 (full_base) or k (zero_lo)!
        # For full_base: val_d = scale * m^1.5 in [1.0, 4.0) -> D_al = val_d * 2^(w_R - 2) in [2^(w_R-2), 2^w_R)!
        # Wait: check max |2 * initial| / D_al!
        #   dy / 2^-(k+1) = r_c * 2^(k - 21) / val_d = (r_c << sh_init) / (2^(sh_init + 21 - k) * val_d)!
        #   Set 2^(sh_init + 21 - k) = 2^(w_R - 2) => sh_init = w_R + k - 23!!
        #   Check max |2 * initial| / D_al = 2^(sh_init + 21 - k) / (2^(w_R - 2) * val_d) = 1.0 / val_d <= 1.0!!
        #   At j=0: val_d(u_left) = 1.003 > 1.000!! FITS!!
        #   At s=2n-1 (high=1, u=2): val_d = 4.000 -> D_al = 4.0 * 2^(w_R-2) = 2^w_R!
        #   WAIT: at s=2n-1 (high=1, u=2 - 0.5/n): val_d = sqrt(2)*(2-0.5/n)^1.5 < 4.000! Check if center+span < 2^w_D!
        #   Check: at u=2, max_x = 3,133,452 < 3*2^20 -> for e=0, high=1, u <= 2.988 (< 3.0!!),
        #   ONLY for e>=1 does u reach 4.0 (u_max = 4 - 2^-18, where sqrt(2)*(2-h/2)^1.5 = 4*(1 - 3/(8n)) < 4.0,
        #   and +span adds +3/(8n), reaching 4.0000 - tiny!). So for s=2n-1 check if < 2^w_D!
        for w_R, w_D, p_sh, L, b_r, b_c in [
            # k=5 needs w_R >= 20, w_D >= 18
            (21, 19, 3, 20, 10, 9), (22, 19, 2, 20, 10, 9), (21, 18, 3, 20, 10, 9),
            # k=6:
            (20, 18, 3, 19, 9, 8), (20, 17, 3, 19, 9, 8), (19, 17, 4, 19, 9, 8),
            (21, 17, 2, 19, 9, 8), (22, 17, 0, 19, 9, 8), (19, 18, 3, 19, 9, 8),
            (20, 18, 2, 19, 9, 8), (21, 18, 1, 19, 9, 8),
            # k=7:
            (19, 17, 3, 18, 8, 7), (19, 16, 3, 18, 8, 7), (18, 16, 4, 18, 8, 7),
            (18, 17, 3, 18, 8, 7), (20, 16, 2, 18, 8, 7), (21, 16, 0, 18, 8, 7),
            (18, 16, 3, 18, 8, 7), (19, 16, 2, 18, 8, 7), (17, 16, 4, 18, 8, 7),
            (19, 17, 2, 18, 8, 7), (18, 17, 2, 18, 8, 7),
        ]:
            drop = w_R - w_D
            if drop < 0 or L > p_sh + w_R - 1:
                continue
            for mode in ["full_base", "zero_lo_2"]:
                k_off = 1 if mode == "full_base" else 0
                K_seg = k + k_off
                sh_use = (w_R + k - 23) if mode == "full_base" else (w_R + k - 24)
                if sh_use < 0:
                    continue
                ok = True
                worst_ratio = 0.0
                d_ranges = {0: [], 1: []}
                max_c = 0
                for s in range(2 * n):
                    high, j = divmod(s, n)
                    m_mid = 1.0 + (j + 0.5) / n
                    h = 0.5 / n
                    scale = math.sqrt(2.0) if high else 1.0
                    val_d = scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
                    d0_full = math.ldexp(val_d, w_R - 2)
                    d0_q = d0_full / float(1 << drop)
                    slope_full = d0_q * 0.75 / (m_mid * n)
                    g_c = max(0, b_c - 1 - int(math.floor(math.log2(max(1e-9, slope_full)))))
                    c_int = int(round(slope_full * (1 << g_c)))
                    sh_c = b_r + g_c

                    step_t = max(1, (1 << r_bits) // 64)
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
                    center = min(round(d0_q), (1 << w_D) - 1 - int(change.max()))
                    d_q = center + change
                    if d_q.min() < (1 << (w_D - 2)) or d_q.max() >= (1 << w_D):
                        ok = False
                        break
                    d_al = (d_q << drop) | (1 if p_sh > 0 else 0)

                    if mode == "full_base":
                        A_est = 0
                        base_val = 0.0
                    else:
                        K_phi = K_seg + 2
                        y_mid_v = 1.0 / math.sqrt(m_mid * (2.0 if high else 1.0))
                        b_int = int(round((y_mid_v - 0.5 * (2.0 ** -K_seg)) * (1 << K_phi)))
                        base_val = b_int * (2.0 ** -K_phi)
                        A_est = int(round(d0_full * (0.5 - (y_mid_v - base_val) * (1 << K_seg))))

                    best_r = 9.0
                    dA_list = (-2, -1, 0, 1, 2) if mode != "full_base" else (0,)
                    for dc in (-1, 0, 1):
                        d_q2 = d_q + dc
                        if d_q2.max() >= (1 << w_D):
                            continue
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
                    if best_r >= 0.94:
                        ok = False
                        break
                    d_ranges[high].append((int(d_q.min()), int(d_q.max()), j))
                    max_c = max(max_c, c_int)
                    worst_ratio = max(worst_ratio, best_r)

                if ok:
                    # Theorem 6 h_bits on D_q[0..w_D-1] (top h bits of D_q, excluding nothing since D_q in [2^(w_D-2), 2^w_D)!)
                    h_for_b = []
                    for b_keep in [0, 1, 2]:
                        span_max = 1 << b_keep
                        min_h = w_D
                        for hbits in range(2, w_D + 1):
                            sh = w_D - hbits
                            good = True
                            for high in (0, 1):
                                bins = {}
                                for lo, hi, j in d_ranges[high]:
                                    for bv in range(lo >> sh, (hi >> sh) + 1):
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
                        rev_addr = h_for_b[b_keep] + 1  # (high, D_hi) -- NO BAND BIT!!
                        # Q_div = e(3) + high(1) + seg_lo(b_keep) + R(w_R) + D(w_D) + q_hi(p_sh)
                        Q_div = 3 + 1 + b_keep + w_R + w_D + p_sh
                        if mode == "full_base":
                            n_rot = 30 + (L + 7)
                            align_base = 3 * 26 + 8
                            add_A_tof = 0
                        else:
                            K_phi = K_seg + 2
                            n_rot = (K_phi + 7) + (L + 7)
                            align_base = 3 * K_phi + 6
                            add_A_tof = 2 * (w_R + 4)
                        align_dig = 3 * L + 8  # ZERO BAND CSWAP!!
                        for clean in [4, 6, 7]:
                            Q = Q_div + max(clean, 5 if clean <= 5 else 7)
                            div_t = exact_az_tof(w_D, w_R, p_sh, L, clean, const_msb=False)
                            norm_t = 119 + 40
                            qrom_t = anf_fwd(n_addr) + anf_inv(n_addr) + anf_inv(rev_addr) + anf_fwd(rev_addr) + anf_inv(n_addr) + 6 * b_keep
                            # Truncated b_r x b_c multiply fwd+rev: ~ 2 * (b_r * b_c * 0.65)
                            slope_t = 2 * int(b_r * b_c * 0.65 + 6)
                            tof_tot = norm_t + qrom_t + slope_t + add_A_tof + div_t + align_base + align_dig
                            req = rot_tof_eq(n_rot, worst_ratio)
                            C = tof_tot + req
                            results.append((Q * C, Q, C, tof_tot, req, n_rot, worst_ratio,
                                            f"k={k} {mode:9s} wR={w_R} wD={w_D} p={p_sh} L={L} b={b_keep}(h={h_for_b[b_keep]}) c={clean} div={div_t:.0f} qrom={qrom_t}"))

    results.sort()
    print(f"Found {len(results)} PASSING NO-BAND QUANT-AZ-STNRD configs! Top 25:\n")
    for r in results[:25]:
        sc, Q, C, tof, req, nr, wr, desc = r
        print(f"  Score={sc:8.0f} | Q={Q:2d} C={C:6.1f} (Tof={tof:5.0f} + Rot={req:5.1f} [{nr:2d}r]) err={wr:.3f}x | {desc}")


if __name__ == "__main__":
    t0 = time.time()
    test_real_mul_sweep()
    print(f"\nDone in {time.time() - t0:.2f}s")
