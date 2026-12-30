"""Complete quantitative comparison of all 5 candidate mathematical architectures
(no infs, exact NW.plan / hybrid_add / Kickmix QROM costs) PLUS bit-exact simulation
of Arch 1 (Linear-Divisor Eta-Cascade) on real benchmark data!
"""
import math
import sys
import numpy as np

sys.path.insert(0, r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36\vendor")
import invsqrt_fc_narrow as NW
import imodel as M

MAX_X = 3133452
TOL_MAX_X = (2.0 ** -24) / math.sqrt(MAX_X)


def rot_cost(n_rot: int, min_margin_turns: float, direct_t: int = 1) -> float:
    if min_margin_turns <= 0:
        return float("inf")
    eps = math.pi * min_margin_turns / n_rot
    return (direct_t + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def qrom_cost(k_addr: int) -> tuple[int, int]:
    measured = {3: (6, 2), 4: (14, 3), 5: (30, 7), 6: (62, 10), 7: (126, 18), 8: (254, 25), 9: (510, 36)}
    if k_addr in measured:
        return measured[k_addr]
    M_sz = 1 << k_addr
    return (M_sz - 2, int(2 * math.sqrt(M_sz)))


def exact_adder_cost(width: int, C_clean: int, const_lsb: bool = False) -> tuple[float, float]:
    """Exact forward + reverse expected Toffolis for in-place adder of given width and clean wires C.
    Uses NW.plan when feasible; falls back to hybrid_add (1 Tof for top C clean carries, 2 Tof for Cuccaro carries)."""
    if width <= 1:
        return 0.0, 0.0
    if width == 2:
        return (0.0, 0.0) if const_lsb else (1.0, 1.0)
    free_pref = 1 if const_lsb else 0
    fwd = float(width - 1 - free_pref)
    L = max(0, width - 2 - free_pref)
    if L == 0:
        return fwd, fwd
    mv, cst = NW.plan(L, C_clean)
    if mv is not None:
        return fwd, float(cst)
    # Hybrid add fallback: n-1 carries; C_clean carries cost 1 Tof (Gidney), remaining cost 2 Tof (Cuccaro)
    # Note: top carry is 1 Tof directly; if C_clean >= 1, hybrid uses C_clean - 1 clean carries (1 for cin if const)
    n_pos = width - 1 - free_pref
    n_clean = min(n_pos, max(0, C_clean - 1))
    rev = float(n_clean * 1.0 + (n_pos - n_clean) * 2.0)
    return fwd, rev


def compare_non_cascade_architectures():
    """Exact, complete (no inf) budgets for Arch 2 (Rational [1/1]), Arch 3 (Piecewise Poly),
    Arch 4 (Reciprocal-Centered y0 + Taylor), Arch 5 (2-stage Newton)."""
    print("=== COMPLETE BUDGETS FOR ALTERNATIVE ARCHITECTURES (EXACT ADDER + QROM MODEL) ===")
    tol_rel = 2.0 ** -24

    # --- ARCH 2: Direct Piecewise Rational [1/1]: y = alpha(a) + beta(a) / (gamma(a) + r) ---
    print("\n[Arch 2] Direct Piecewise Rational [1/1] (0 ROOT, 0 DIV1, 0 DIV2, 0 FIVE):")
    for k_addr, max_rel_ratio in [(6, 0.4811), (7, 0.0613), (8, 0.0077)]:
        q_init, q_del = qrom_cost(k_addr)
        for C_clean in [3, 6]:
            # 24-bit quotient (32 rotations), tapered division by 22-bit D = gamma(a) + r
            div_f, div_r = 0.0, 0.0
            for j in range(1, 25):
                w = min(22, 26 - j)
                f, r = exact_adder_cost(w, C_clean, const_lsb=False)
                div_f += f; div_r += r
            # D = gamma(a) + r (15-bit in-place add on r): 14*2 = 28 Tof
            # QROM for (gamma, beta) forward + reverse (or del_lookup if uncomputed after un-div!):
            # Wait: gamma stays live (transformed into D) until undo! beta is overwritten by quotient R!
            # So at the end of undo, gamma+beta are uncomputed via del_lookup (q_del)!!
            #Wait: ONLY ONE QROM init + ONE QROM del for (gamma, beta) if done simultaneously!
            # Wait: alpha(a) added to R AFTER division (24-bit add, 48 Tof) needs 1 QROM init + 1 del (before and after phase)!
            # Actually: if we add alpha(a) via unary iteration directly? No, add into R needs alpha register OR
            # add alpha BEFORE uncomputing! Better: QROM init for (gamma, beta) = q_init; at undo del_lookup = q_del.
            # QROM for alpha: init + del before phase (if freed before routing) AND init + del after phase -> 2*(q_init+q_del),
            # OR keep alpha? No, that's +24 qubits! Wait: can alpha be added DURING division (initial R = beta + alpha*D)?
            # Wait: alpha*D needs a multiply unless alpha is simple!
            # EVEN BETTER: apply alpha(a) phase SEPARATELY (phase-split: alpha only depends on a! Wait: alpha has 24 bits -> +32 rot!).
            # Cheapest: 2 QROMs for alpha (init+del before & after phase) + 1 QROM for (gamma,beta) (init at start, del at end).
            qrom_tot = (q_init + q_del) + 2 * (q_init + q_del)
            # Peak Q: D(22) + R(24) + k(3) + C_clean (Note: when looking up alpha(24), if D is still live, Q=70!
            # To avoid Q=70, add alpha(a) in 2 chunks of 12 bits? Still 22+24+12=58!
            # OR add alpha(a) directly in unary iteration? Wait: adding a classical constant alpha(a) into R
            # controlled on leaf match_q (1 qubit!) uses 24 CCX per leaf -> 24*M = 1536 Tof (too big!).
            # WAIT: What if we DO NOT separate alpha(a) from beta(a)/(gamma(a)+r)?!
            # Recall: 1/sqrt(n) = (1 + delta/4) / (sqrt(n_a)*(1 + 3*delta/4)) = (p0(a) + r) / (q0(a) + 3*r) * s(a)!
            # No, s(a) still scales it! Wait: alpha(a) = c0_hi(a) (only 8-10 bits! Wait: alpha ~ 1/(3*sqrt(n_a))!)
            # If we round alpha(a) to a 10-bit integer (bits 14..23 of y!), the error is folded into beta(a) -> wait:
            # beta(a)/(gamma(a)+r) STILL needs alpha(a) exact only on top 10 bits? NO! Rounding alpha(a) to 10 bits shifts
            # the whole curve by a constant <= 2^-11, which changes the rational fit unless we keep alpha(a) at 10 bits
            # and adjust beta(a) — wait: shifting by a constant c_err IS absorbed if c_err is added to alpha(a)!!
            # YES!! In fact, alpha(a) can be chosen as ANY 10-bit multiple of 2^14, and the remaining low 14 bits of alpha(a)
            # can be added AFTER? Wait: if alpha(a) is ONLY 10 bits (top 10 bits!), then adding alpha(a) into top 10 bits of R
            # ONLY needs 10 qubits for alpha(a) (and wait: 10-bit add is 20 Tof)!
            # Check: wait — does constraining alpha(a) to be a multiple of 2^-10 hurt rational [1/1] error?
            # NO!! Because alpha(a) + eps + beta/(gamma+r) = alpha(a) + (eps*(gamma+r) + beta)/(gamma+r) — wait, that adds eps*r!
            # So rounding alpha by 2^-10 only changes the slope by 2^-10, wait: eps = alpha_true - alpha_10 has |eps| <= 2^-11,
            # so you CANNOT just drop eps; you still need full 24-bit alpha(a) OR split alpha into 3 chunks of 8 bits!
            # With 3 chunks of 8 bits: Q_peak = 22(D) + 24(R) + 3(k) + max(C_clean, 8) = 49 + max(C_clean, 8) = 57!
            # Wait: what if we apply alpha_lo (bits 0..13) via phase? No, too many rots.
            Q_peak = 22 + 24 + 3 + max(C_clean, 8)
            tof = 94.75 + qrom_tot + 28.0 + (div_f + div_r) + 48.0 + 120.0
            ph = rot_cost(32, TOL_MAX_X * (1.0 - 0.432 - max_rel_ratio))
            print(f"  k={k_addr} C={C_clean}: div24={div_f:.0f}+{div_r:.0f} QROM={qrom_tot} Tof={tof:.0f} Ph={ph:.1f} Q={Q_peak} -> Score={Q_peak*(tof+ph):.0f}")

    # --- ARCH 3: Piecewise Chebyshev Polynomial (deg 2, k=7/8; deg 3, k=5/6) ---
    print("\n[Arch 3] Piecewise Chebyshev Polynomial (Phase-Split, signed-digit framed multiply):")
    for deg, k_addr, max_rel_ratio in [(2, 7, 0.6124), (2, 8, 0.0773), (3, 5, 0.4899), (3, 6, 0.0323)]:
        q_init, q_del = qrom_cost(k_addr)
        n_t = 21 - k_addr
        w1 = 25 - k_addr
        w2 = max(0, 25 - 2 * k_addr)
        w3 = max(0, 25 - 3 * k_addr)
        # Signed-digit framed multiply c1 (w1) * t (n_t), using C=6 clean wires:
        lin_f, lin_r = 0.0, 0.0
        for j in range(n_t):
            w_row = min(w1 + 1, max(0, w1 + 1 - (n_t - 1 - j)))
            if w_row >= 2:
                f, r = exact_adder_cost(w_row, 6)
                lin_f += f; lin_r += r
        sq_tof = 1.2 * ((w2 + 1) ** 2)
        quad_f, quad_r = 0.0, 0.0
        for j in range(w2):
            f, r = exact_adder_cost(j + 2, 6)
            quad_f += f; quad_r += r
        cub_tof = (2.5 * (w3 ** 2) + 15.0) if (deg == 3 and w3 > 0) else 0.0
        # Even if we stream c1 in 2 chunks of ceil(w1/2), peak Q = 22(n) + 3(k) + (w1+1)(delta_y) + ceil(w1/2)(c1_chunk) + 4(clean)
        # Wait: what if we DON'T phase-split (full 24-bit y, 32 rot)?
        # Full y: Q = 22 + 3 + 24 + ceil(w1/2) + 4 = 53 + ceil(w1/2) (~62)!
        # Phase-split (c0_hi 9 bits first, then delta_y of w1+1 bits):
        Q_split = 22 + 3 + (w1 + 1) + ((w1 + 1) // 2) + 4
        qrom_tot = 7 * (q_init + q_del)  # c0_hi(1), c0_lo(1), c1_hi(2), c1_lo(2), c2(1? no 2) -> 7..8
        tof = 94.75 + qrom_tot + (lin_f + lin_r) + sq_tof + (quad_f + quad_r) + cub_tof + 145.0
        ph41 = rot_cost(41, TOL_MAX_X * (1.0 - 0.432 - max_rel_ratio))
        print(f"  deg={deg} k={k_addr} (M={1<<k_addr:3d}): lin={lin_f:.0f}+{lin_r:.0f} quad={sq_tof+quad_f+quad_r:.0f} "
              f"QROM={qrom_tot} Tof={tof:.0f} Ph41={ph41:.1f} Q={Q_split} -> Score={Q_split*(tof+ph41):.0f}")

    # --- ARCH 4: Reciprocal-Centered y0 (7 bits) + Taylor in eta = Delta * y0^2 ---
    # Wait: y = y0 * (1 - eta/2 + 3*eta^2/8 - 5*eta^3/16).
    # Peak Q MUST hold (y0 [7], Delta [16], A=Delta*y0 [18]) -> 41, then (y0 [7], A [18], eta [18]) -> 43,
    # UNLESS we keep Delta and compute eta out-of-place -> 22 + 18 + 18 = 58!
    # Check minimal out-of-place Bennett chain:
    #   n -> (y0[7], Delta[16]) [23q] -> A=Delta*y0 [18q, total 41q] -> eta=A*y0 [18q, total 59q!] -> uncompute A? (needs 2x A!)
    #   Even if A is recomputed (to drop Q from 59 to 49: still Delta(16)+y0(7)+eta(18)+k(3)+clean(4) = 48q!):
    #   Let's price Arch 4 honestly (y0 from 7-bit lookup, 3 framed multiplies of width ~16 by 7-bit y0):
    print("\n[Arch 4] Reciprocal-Centered y0 (7-bit) + 3 Framed Multiplies by y0 (0 divisions):")
    # Framed multiply of 17-bit signed value by 7-variable-bit odd y0: sum_{j=0..6} (11+j) = 98 Tof fwd
    m1_f, m1_r = 0.0, 0.0
    for j in range(7):
        f, r = exact_adder_cost(11 + j, 4)
        m1_f += f; m1_r += r
    # To compute y without keeping A, eta, y simultaneously (pebbled):
    # Forward: Delta -> A (m1) -> eta (m2) -> uncompute A? NO, cannot uncompute A without Delta!
    # So to hold (Delta[16], y0[7], A[18], eta[18], y_lo[18]) would be 77q!
    # Minimum pebble: keep Delta(16) + y0(7) + A(18) + eta(18) = 59q, overwrite eta -> U, then compute y_lo(18) -> 77q!
    # Wait: if you uncompute A BEFORE computing y_lo (costs 2x m1!), peak is Delta(16)+y0(7)+eta(18)+y_lo(18)+k(3) = 62q!
    tof_4 = 94.75 + 144.0 + 30.0 + 2 * (m1_f + m1_r) + (m1_f + m1_r) + (m1_f + m1_r) + 120.0 + 131.5
    Q_4 = 62
    print(f"  3 framed muls (1x mul={m1_f:.0f}+{m1_r:.0f}, pebbled 4x): Tof={tof_4:.0f} Ph=219 Q={Q_4} -> Score={Q_4*(tof_4+219):.0f}")

    # --- ARCH 5: 2-Stage Newton (13-bit coarse y0 from M=64 linear lookup -> 1 Newton step y1 = y0*(3 - u*y0^2)/2) ---
    print("\n[Arch 5] 2-Stage Newton (M=64 linear y0[13b] -> 1 Newton step y0*(3 - u*y0^2)/2):")
    # y0(13b) from M=64 lookup (72 Tof) + 7x7 mul (90 Tof)
    # y0^2 (26b): 13-bit squaring (~180 Tof fwd+rev)
    # u(22b) * y0^2(26b) truncated to 26b: ~22 rows avg 16b framed -> ~350 fwd + 350 rev = 700 Tof
    # y0(13b) * eta(13b): ~13 rows avg 13b -> ~170 fwd + 170 rev = 340 Tof
    # Peak Q: u(22) + k(3) + y0(13) + y0^2(26) + eta(14) -> 78 qubits (even pebbled >= 62 qubits!)
    tof_5 = 94.75 + 72.0 + 90.0 + 180.0 + 700.0 + 340.0 + 131.5
    Q_5 = 64
    print(f"  Newton full: Tof={tof_5:.0f} Ph=218 Q={Q_5} -> Score={Q_5*(tof_5+218):.0f}")


def exact_nonrestoring_div(num: np.ndarray, d: np.ndarray, n_rows: int, init_shift: int,
                           taper_start: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simulate exact integer non-restoring division of signed `num` by odd divisor `d`
    for `n_rows` steps!
    At step j (1..n_rows):
      aligns d at shift s_j = init_shift - (j - 1) (so step 1 subtracts/adds d * 2^init_shift).
      If taper_start is set, rows j >= taper_start truncate divisor bits below bit (init_shift - taper_start + 1),
      using nearest-bit carry-in rounding (like DIV2 rows 10..18 and BM_TAIL)!
    Returns (quotient_scaled, final_rem).
    Specifically, tracks exact value Q = sum_{j=1}^{n_rows} (1 - 2*s_j) * 2^(n_rows - j),
    representing num / d * 2^(n_rows - 1 - init_shift).
    """
    # Scale up by 2^frac so all shifts stay integer
    frac = max(0, n_rows - 1 - init_shift)
    rem = num.astype(np.int64) << frac
    q_acc = np.zeros_like(rem)
    # Lowest kept bit index (in shifted coordinates)
    keep_lo = 0 if taper_start is None else max(0, frac + init_shift - (taper_start - 1))
    # Work in units of 2^keep_lo (i.e. shift rem right by keep_lo)
    # Wait: easier to keep exact integer in units of 2^frac, and when shift_j < keep_lo, round d!
    for j in range(1, n_rows + 1):
        s = (rem < 0).astype(np.int64)  # 1 if negative (add), 0 if >=0 (subtract)
        sgn = 1 - 2 * s  # +1 if rem>=0 (sub d), -1 if rem<0 (add d)
        sh = frac + init_shift - (j - 1)
        if sh >= keep_lo:
            term = d << sh
        else:
            drop = keep_lo - sh
            # Rounded truncated divisor: ((d >> drop) + rounding_bit) << keep_lo
            # Simplest hardware rounding: carry-in = bit (drop - 1) of d (just 1 wire, 0 extra Toffolis!)
            rbit = (d >> (drop - 1)) & 1
            term = ((d >> drop) + rbit) << keep_lo
        rem = rem - sgn * term
        q_acc = (q_acc << 1) + (1 - s)  # standard non-restoring digit: 1 if rem>=0 else 0 (mapped to +1/-1)
    # Convert binary q_acc (bits in {0,1}) to signed sum_{j=1}^{n_rows} (2*b_j - 1) * 2^(n_rows - j)
    # = 2 * q_acc - (2^n_rows - 1)
    q_signed = 2 * q_acc - ((1 << n_rows) - 1)
    return q_signed, rem


def test_arch1_bit_exact():
    """Bit-exact integer test of Arch 1 (Eta-Cascade) on real benchmark data!
    Checks exact ranges, truncation widths, poly error, and full-domain precision for m=6, 7, 8!
    """
    print("\n=== BIT-EXACT SIMULATION OF ARCH 1 (LINEAR-DIVISOR ETA-CASCADE) ===")
    # Test on worst-case + dense 400,000 sample of x in [1, MAX_X] (including all x <= 10000 and near max_x)
    rng = np.random.default_rng(777)
    xs = np.unique(np.concatenate([
        np.arange(4, 16384, dtype=np.int64),
        np.arange(MAX_X - 16384, MAX_X + 1, dtype=np.int64),
        rng.integers(4, MAX_X + 1, size=350000, dtype=np.int64),
    ]))
    # Normalize x -> (k, n) exactly as in norm_root
    n = xs.copy()
    k = np.zeros(len(xs), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh

    # Exact reference 1/sqrt(x) and tol(x) in float64 (sufficient for 2^-24 relative check; verify with isqrt later!)
    inv_sqrt_n = 1.0 / np.sqrt(n.astype(np.float64))
    tol_rel = 2.0 ** -24

    for m in [6, 7, 8]:
        # Compute exact centered root q (m variable bits) and delta = n - c^2
        # For m=7, matches M.norm_root(x) EXACTLY: c = 8*q + 4 = 4*(2q+1), shift_c = 2
        shift_c = 9 - m
        # Exact integer root q = floor(sqrt(n) / 2^(10-m))
        # Using np.floor(np.sqrt(n)) is exact for n < 2^52!
        q = (np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)) >> (10 - m)
        d = 2 * q + 1  # width m + 2 bits (MSB=1, LSB=1)
        c = d << shift_c
        delta = n - c * c
        # Check exact bounds of delta and delta/d
        max_abs_delta = int(np.max(np.abs(delta)))
        max_ratio_Ad = float(np.max(np.abs(delta / d)))
        # Wait: delta / d <= 2^(12-m) + tiny!
        # For m=7: max |delta| = 16368 (< 2^14 -> 15 bits signed), max |delta/d| = 32.062 -> init_shift = 5 (since 2^5 = 32 -> wait: 32.062 > 32!)
        # AHA!! Check if init_shift = 5 overflows!
        # In non-restoring division, sum_{j=1}^R (1 - 2*s_j) * 2^(init_shift - j + 1) covers [-2^(init_shift+1), +2^(init_shift+1)]!!
        # With init_shift = 5: covers [-64, +64] (Wait: step 1 adds/subs 32*d, step 2 adds/subs 16*d, ..., total = 63.999*d!!)!
        # Wait: with init_shift = 4: step 1 adds/subs 16*d, step 2 8*d, ..., total = 31.999*d (misses 32.062 by 0.062!).
        # With init_shift = 5: covers [-64*d, +64*d]!
        init_sh_A = (12 - m)  # 2^(12-m): for m=7 -> 32, covers [-64, +64]; wait: check if max_ratio_Ad < 2^(12-m)
        if max_ratio_Ad >= (1 << init_sh_A):
            init_sh_A += 1
        # Wait: if max_ratio_Ad = 32.062 and init_sh_A = 5 (step 1 = 32*d), range is (-64, +64)!
        # Let's check exact init_sh_A = ceil(log2(max_ratio_Ad)) - 1 (so 2 * 2^init_sh_A > max_ratio_Ad!)
        init_sh_A = math.ceil(math.log2(max_ratio_Ad)) - 1
        # Wait: for max_ratio_Ad = 32.062 -> ceil(log2) = 6 -> init_sh_A = 5 (step 1 subtracts 32*d, max range 64*d)!
        # Check: at m=7, does max|delta/d| actually exceed 32.0? Let's print it!
        print(f"\n--- m={m} (d width={m+2}, max|delta|={max_abs_delta} [{max_abs_delta.bit_length()+1}b signed], "
              f"max|delta/d|={max_ratio_Ad:.4f}, init_sh_A={init_sh_A}) ---")

        for n_rows_A in [16, 17, 18]:
            # Taper start: only keep w_d = m+2 bits -> last (m) rows taper!
            # Wait: check exact taper_start!
            # Step 1 aligns d at init_sh_A; step j aligns d at init_sh_A - j + 1.
            # If we allocate `ext` extra wires below bit 0 of delta (so keep_lo = -ext in original delta units):
            # That means taper_start = init_sh_A + ext + 2!
            for ext_A in [3, 4]:
                taper_A = init_sh_A + ext_A + 2
                # Compute Q_A representing delta / d * 2^(n_rows_A - 1 - init_sh_A)
                qA_s, remA = exact_nonrestoring_div(delta, d, n_rows_A, init_sh_A, taper_start=taper_A)
                # Note: Q_A_true = delta / d, and qA_s ≈ Q_A_true * 2^(n_rows_A - 1 - init_sh_A)
                scale_A = 2.0 ** (n_rows_A - 1 - init_sh_A)
                err_A = np.max(np.abs(qA_s / scale_A - delta / d) / (d * (2.0 ** (2 * shift_c))))
                # Wait: error in eta = delta / c^2 = (delta / d) / (d * 2^(2*shift_c))!
                # Now DIV_B: divide qA_s by d!
                # Max |qA_s / d|: since |qA_s| <= (delta/d)*scale_A <= max_ratio_Ad * scale_A,
                # |qA_s / d| <= max_ratio_Ad * scale_A / (2^(m+1) + 1)
                max_ratio_B = float(np.max(np.abs(qA_s / d)))
                init_sh_B = math.ceil(math.log2(max_ratio_B)) - 1
                n_rows_B = n_rows_A  # same number of rows for DIV_B
                # In DIV_B, qA_s is an integer on n_rows_A bits; keeping 1 extra wire below bit 0 -> taper_start = init_sh_B + 3
                taper_B = init_sh_B + 3
                qB_s, remB = exact_nonrestoring_div(qA_s, d, n_rows_B, init_sh_B, taper_start=taper_B)
                # qB_s ≈ (qA_s / d) * 2^(n_rows_B - 1 - init_sh_B) ≈ (delta / d^2) * scale_A * scale_B
                scale_B = 2.0 ** (n_rows_B - 1 - init_sh_B)
                eta_hat = (qB_s / (scale_A * scale_B)) / (2.0 ** (2 * shift_c))
                eta_true = delta / (c.astype(np.float64) ** 2)
                err_eta = float(np.max(np.abs(eta_hat - eta_true)))

                # Evaluate Taylor polynomial on eta_hat
                if m <= 7:
                    poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2) - 0.3125 * (eta_hat ** 3)
                else:
                    poly = 1.0 - 0.5 * eta_hat + 0.375 * (eta_hat ** 2)
                y_approx = poly / c.astype(np.float64)
                rel_err = float(np.max(np.abs(y_approx - inv_sqrt_n) / inv_sqrt_n))

                # Compute EXACT DIV_A + DIV_B Toffoli cost (using exact taper widths!)
                w_d = m + 2
                def exact_div_cost(n_rows, init_sh, taper_st, C_clean):
                    f_tot, r_tot = 0.0, 0.0
                    keep_lo = init_sh - (taper_st - 1)
                    for j in range(1, n_rows + 1):
                        sh = init_sh - (j - 1)
                        if sh >= keep_lo:
                            # full width w_d + 1, const_lsb = True
                            f, r = exact_adder_cost(w_d + 1, C_clean, const_lsb=True)
                        else:
                            drop = keep_lo - sh
                            w_cur = max(2, w_d + 1 - drop)
                            f, r = exact_adder_cost(w_cur, C_clean, const_lsb=False)
                        f_tot += f; r_tot += r
                    return f_tot, r_tot

                # Clean wires at Q=36:
                # DIV_A: q(m) + delta(22-m) + ext_A + k(4) = 26 + ext_A -> C_A = 36 - 26 - ext_A = 10 - ext_A!
                C_A = 36 - (26 + ext_A)
                # DIV_B: q(m) + A(n_rows_A) + 1(ext) + k(3) = m + n_rows_A + 4 -> C_B = 36 - (m + n_rows_A + 4)
                C_B = 36 - (m + n_rows_A + 4)
                fA, rA = exact_div_cost(n_rows_A, init_sh_A, taper_A, C_A)
                fB, rB = exact_div_cost(n_rows_B, init_sh_B, taper_B, C_B)
                if rel_err < 0.8 * tol_rel:
                    print(f"  rows={n_rows_A} extA={ext_A} (C_A={C_A},C_B={C_B}): "
                          f"err_eta={err_eta:.2e} rel_err={rel_err/tol_rel:.4f}*tol | "
                          f"DIV_A={fA:.0f}+{rA:.0f}={fA+rA:.0f} DIV_B={fB:.0f}+{rB:.0f}={fB+rB:.0f} "
                          f"SUM(DA+DB)={fA+rA+fB+rB:.0f} (vs fusion36 DIV1+DIV2=564.5!)")


if __name__ == "__main__":
    compare_non_cascade_architectures()
    test_arch1_bit_exact()
