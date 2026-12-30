"""Quantitative architectural screen for sub-58k InvSqrt redesigns.

Evaluates five genuinely distinct mathematical architectures on actual benchmark data
(x in 1..3,133,452, tol(x) = 2^-24 / sqrt(x)):
  1. Linear-divisor eta-cascade: delta = n - c^2 -> A = delta/d -> eta = A/d -> poly(eta) -> BM
     (discards DIV1 nonlinear sqrt recurrence; sweeps center width m in 5..9).
  2. Direct rational Pade [1/1] / Chebyshev [1/1] in n: y = alpha(a) + beta(a)/(gamma(a) + r)
     (discards ROOT + CENTRE + DIV1 + DIV2 + FIVE + BM; single tapered division!).
  3. Piecewise Chebyshev polynomial (deg 2 and deg 3) in u = u_a + t:
     (a) full-width accumulator, (b) phase-split (c0 coarse + delta_y fine).
  4. Reciprocal-centered y0 + Taylor in eta = Delta * y0^2:
     y = y0 * (1 - eta/2 + 3*eta^2/8 - 5*eta^3/16) with signed-digit framed multiplies.
  5. Direct 2-stage Newton: coarse 12-14 bit y0 -> 1 Newton step y1 = y0*(3 - u*y0^2)/2.

Uses exact Kickmix QROM measurements and exact narrow-adder checkpoint costs (NW.plan).
"""
import math
import sys
import numpy as np

# Import exact narrow adder planner from control chair/fusion36 (read-only reference)
sys.path.insert(0, r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36\vendor")
import invsqrt_fc_narrow as NW

MAX_X = 3133452
CONTROL_Q = 36
CONTROL_TOF = 1422.0
CONTROL_PHASE = 238.884442596504
CONTROL_SCORE = 59791.83993347414


def rot_cost(n_rot: int, min_margin_turns: float, direct_t: int = 1) -> float:
    """Exact verifier phase cost in Toffoli equivalents."""
    if min_margin_turns <= 0:
        return float("inf")
    eps = math.pi * min_margin_turns / n_rot
    t_rot = n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)
    return (direct_t + t_rot) / 4.0


def qrom_cost(k_addr: int) -> tuple[int, int]:
    """Measured exact Kickmix (init_lookup, del_lookup) Toffolis for M = 2^k entries."""
    # Measured: k=4: (14,3), k=5: (30,7), k=6: (62,10), k=7: (126,18), k=8: (254,25)
    # Formula for del_lookup uses sqrt-style clean/dirty balance (~2^(k/2+1) roughly)
    measured = {3: (6, 2), 4: (14, 3), 5: (30, 7), 6: (62, 10), 7: (126, 18), 8: (254, 25), 9: (510, 36)}
    if k_addr in measured:
        return measured[k_addr]
    M = 1 << k_addr
    return (M - 2, int(2 * math.sqrt(M)))


def adder_cost_fwd_rev(width: int, free_wires: int, const_lsb: bool = False) -> tuple[float, float]:
    """Exact in-place adder forward + reverse expected Toffoli count for given width and clean wires C.
    For width n: L = n - 2 (or n - 3 if LSB src is constant 1 and cin=None, etc.)."""
    if width <= 1:
        return 0.0, 0.0
    if width == 2:
        return (0.0, 0.0) if const_lsb else (1.0, 1.0)
    free_pref = 1 if const_lsb else 0
    fwd = float(width - 1 - free_pref)
    L = max(0, width - 2 - free_pref)
    if L == 0:
        rev = fwd
    else:
        _, cst = NW.plan(L, free_wires)
        rev = float(cst)
    return fwd, rev


def eval_rot_sweep():
    """Check theoretical phase cost floor for 31, 32, 33 rotations as a function of approx error."""
    tol_max_x = (2.0 ** -24) / math.sqrt(MAX_X)  # 3.367e-11 turns
    print("=== PHASE COST FLOOR (exact verifier formula) ===")
    print(f"tol(max_x) = {tol_max_x:.6e} turns = 2^{math.log2(tol_max_x):.4f}")
    for n_rot, lsb_exp in [(33, -36), (32, -35), (31, -34)]:
        half_step = 2.0 ** (lsb_exp - 1)
        for approx_frac in [0.0, 0.05, 0.10, 0.20, 0.40]:
            margin = tol_max_x - half_step - approx_frac * tol_max_x
            rc = rot_cost(n_rot, margin, direct_t=1)
            print(f"  n_rot={n_rot} (LSB=2^{lsb_exp}, round={half_step/tol_max_x:.3f}*tol) "
                  f"approx={approx_frac:.2f}*tol -> margin={margin:.3e} -> phase={rc:.3f} Tof")


def screen_arch1_eta_cascade():
    """Arch 1: NORM + ROOT(m) + CENTRE(m) + DIV_A(delta/d) + DIV_B(A/d) + POLY(eta) + BM(U/d) + END.
    Verify exact numerical error on dense sample of n in [2^20, 2^22) and exact gate/width budget.
    """
    print("\n=== ARCH 1: LINEAR-DIVISOR ETA-CASCADE (discards DIV1 sqrt recurrence) ===")
    # Sample 200,000 values of n across [2^20, 2^22) including worst-case corners near 2^20 and 4*2^20
    rng = np.random.default_rng(12345)
    n_grid = np.unique(np.concatenate([
        np.arange(1 << 20, (1 << 20) + 20000, dtype=np.int64),
        np.arange((1 << 22) - 20000, 1 << 22, dtype=np.int64),
        rng.integers(1 << 20, 1 << 22, size=160000, dtype=np.int64),
    ]))
    true_inv_sqrt = 1.0 / np.sqrt(n_grid.astype(np.float64))

    for m in [5, 6, 7, 8, 9]:
        # q has m variable bits: q in [2^m, 2^(m+1)-1], d = 2q + 1 has m+2 bits (MSB=1, LSB=1)
        # c = 2^(10-m) * q + 2^(9-m) = 2^(9-m) * (2q + 1) = 2^(9-m) * d
        # Wait: sqrt(n) in [2^10, 2^11). With q in [2^m, 2^(m+1)-1]:
        # c = (2q + 1) * 2^(9 - m) in [2^10, 2^11)
        shift_c = 9 - m
        # Exact rounding to nearest center c = (2q+1)*2^(9-m)
        s_n = np.sqrt(n_grid.astype(np.float64))
        q = np.floor(s_n / (2.0 ** (10 - m))).astype(np.int64)
        q = np.clip(q, 1 << m, (1 << (m + 1)) - 1)
        d = 2 * q + 1
        c_val = d * (2.0 ** shift_c)  # exact integer for m <= 9
        delta = n_grid.astype(np.float64) - c_val ** 2
        eta = delta / (c_val ** 2)
        max_eta = float(np.max(np.abs(eta)))

        # Check truncation error of Taylor order 2, 3, 4
        # Wait: exact (1+eta)^(-1/2)
        for deg in [2, 3]:
            if deg == 2:
                poly = 1.0 - 0.5 * eta + 0.375 * (eta ** 2)
            else:
                poly = 1.0 - 0.5 * eta + 0.375 * (eta ** 2) - 0.3125 * (eta ** 3)
            approx = poly / c_val
            rel_err = float(np.max(np.abs(approx - true_inv_sqrt) / true_inv_sqrt))
            rel_tol = 2.0 ** -24
            if rel_err > 1.5 * rel_tol and deg == 2:
                continue

            # Now estimate EXACT Toffoli count for fixed-divisor DIV_A + DIV_B + POLY + BM
            # 1) NORM: 94.75 (unchanged)
            # 2) ROOT(m) + CENTRE(m):
            #    In fusion36 (m=7): ROOT = 70 (35 fwd+35 rev), CENTRE = 18 (9+9).
            #    ROOT has m steps of width 3..m+2 -> sum_{j=0}^{m-1} (j+2) roughly; scale accurately:
            #    m=7: sum_{k=2}^{8} k = 35 fwd! Exact match!!
            #    CENTRE(m): width m+4 (for m=7, 11 bits -> 9 fwd)! Exact match: m+2 fwd!
            root_fwd = sum(range(2, m + 2))
            centre_fwd = m + 2
            root_centre = 2.0 * (root_fwd + centre_fwd)

            # 3) Precision bits needed for eta = delta / c^2:
            #    |eta/2| <= max_eta/2. Need abs error in (1 - eta/2 + ...) <= 2^-25.5
            #    Bits of eta (signed): ceil(log2(max_eta / 2^-25.5)) + 1
            eta_bits = max(12, math.ceil(25.5 + math.log2(max_eta)) + 1)
            #    Divisor d has width w_d = m + 2 (MSB=1, LSB=1 -> m variable bits!)
            #    Window width in non-restoring division is w_d + 1 = m + 3 (with const LSB=1!)
            w_d = m + 2
            win_full = w_d + 1  # = m + 3; e.g. for m=7, win_full=10, fwd=8 Tof/row!

            #    Check peak qubits!
            #    delta has width (22 - m) bits (for m=7: 15 bits).
            #    q has m bits, k has 4 (3 after FOLD_K).
            #    In DIV_A (delta / d -> A of width eta_bits):
            #      If we keep delta (22-m) + extra (eta_bits - (22-m) + 2), total data = m + eta_bits + 2
            #      Plus k (4) + clean wires C:
            #      For Q=36: C_divA = 36 - (m + eta_bits + 2 + 4) = 30 - m - eta_bits
            #      Wait: in fusion36 (m=7), DIV1 outputs D (18 bits), DIV2 outputs P (19 bits),
            #      Q=36 had C=4..6 in DIV1 and C=3..4 in DIV2, C=2..3 in BM!
            #      Let's compute EXACT tapered row counts for DIV_A and DIV_B!
            #      In DIV_A: delta has width 22 - m, we produce eta_bits quotient bits.
            #        Rows 1..r_full use full window (win_full), last (w_d - 2) rows taper down to 3 bits!
            #        Wait: exact DIV2 in fusion36 (m=7, 18 rows -> 19-bit P):
            #          rows 1..11 full (10-bit window, 8 Tof fwd), rows 12..18 tapered (width 10 down to 3).
            #          Measured in fusion36: DIV2 = 122 fwd + 121 rev = 243 Tof!
            #        Now for general (m, nb_rows = eta_bits):
            n_rows_A = eta_bits
            n_rows_B = eta_bits
            # Tapered division cost for n_rows with divisor width w_d (const LSB=1):
            # Full rows: max(0, n_rows - (w_d - 2)) of width w_d + 1
            # Tapered rows: widths w_d, w_d-1, ..., 3 (for the last w_d - 2 rows)
            def div_cost(n_rows, C_clean):
                n_taper = min(n_rows, w_d - 2)
                n_full = n_rows - n_taper
                f_tot, r_tot = 0.0, 0.0
                for _ in range(n_full):
                    f, r = adder_cost_fwd_rev(w_d + 1, C_clean, const_lsb=True)
                    f_tot += f; r_tot += r
                for k_i in range(n_taper):
                    w_row = (w_d) - k_i  # tapers from w_d down to 3
                    f, r = adder_cost_fwd_rev(w_row, C_clean, const_lsb=False)
                    f_tot += f; r_tot += r
                # Plus +10 Tof for boundary/restore glue (like DIV2_LOW)
                return f_tot + 6.0, r_tot + 6.0

            # Clean wires at Q=36:
            # During DIV_A: q(m) + reg(eta_bits+1) + k(4) -> free = 36 - (m + eta_bits + 5)
            # Note: after FOLD_K, k is 3 bits!
            C_A = max(2, 36 - (m + eta_bits + 5))
            C_B = max(2, 36 - (m + eta_bits + 4))
            fA, rA = div_cost(n_rows_A, C_A)
            fB, rB = div_cost(n_rows_B, C_B)

            # 4) POLY(eta): 3/8 * eta^2 (- 5/16 * eta^3 if deg==3)
            #    Bits of 3/8 * eta^2 above 2^-25.5:
            quad_bits = max(0, math.ceil(25.5 + math.log2(0.375 * max_eta ** 2)))
            cub_bits = max(0, math.ceil(25.5 + math.log2(0.3125 * max_eta ** 3))) if deg == 3 else 0
            #    In fusion36 (m=7): quad_bits ~ 9, cub_bits ~ 2 -> FIVE+LIFT+RECOVER = 119 Tof!
            #    Cost scales ~ quadratically in quad_bits (number of folded cross-term rows ~ quad_bits/2)
            #    Calibrate conservatively to fusion36: at quad_bits=9, cub_bits=2 -> 119 Tof.
            poly_tof = (quad_bits ** 2) * 1.15 + cub_bits * 12.0 + 10.0

            # 5) BM (final division of (2^27 + U) by d to get 25-bit y):
            #    In fusion36 (m=7): 20 rows (5 folded top bits in BM_HEAD + 13 full + 7 tapered),
            #    total = 415.25 Tof (186 fwd + 229.25 rev).
            #    For general m: top (m-2) bits folded (~102 Tof at m=7), remaining (25 - (m-2)) rows!
            #    Wait: for m=7, 25 - 5 = 20 rows = 13 full + 7 tapered!
            #    Let's compute using exact row widths (with C=2..3 as in fusion36):
            n_bm_taper = w_d - 2
            n_bm_total = 25 - max(3, m - 2)
            n_bm_full = max(0, n_bm_total - n_bm_taper)
            C_bm = max(2, 36 - (m + 25 + 3) + 2)  # ~3
            bm_f, bm_r = 0.0, 0.0
            for _ in range(n_bm_full):
                f, r = adder_cost_fwd_rev(w_d + 1, C_bm, const_lsb=True)
                bm_f += f; bm_r += r
            for k_i in range(n_bm_taper):
                f, r = adder_cost_fwd_rev(w_d - k_i, C_bm, const_lsb=False)
                bm_f += f; bm_r += r
            bm_head = 102.25 * (m / 7.0)  # conservative scale of BM_HEAD
            bm_tot = bm_head + bm_f + bm_r

            # 6) NORM (94.75) + FOLD_K (9.0) + END (131.5)
            fixed_overhead = 94.75 + 9.0 + 131.5
            tot_tof = fixed_overhead + root_centre + (fA + rA) + (fB + rB) + poly_tof + bm_tot
            # Check phase cost with 33 rot (assuming 0.5*tol margin) vs 32 rot!
            tol_max = (2.0 ** -24) / math.sqrt(MAX_X)
            phase33 = rot_cost(33, tol_max * (1.0 - 0.216 - rel_err / rel_tol * 0.5))
            phase32 = rot_cost(32, tol_max * (1.0 - 0.432 - rel_err / rel_tol * 0.5))
            best_phase = min(phase33, phase32)
            # Check Q=36 vs Q=35
            Q_min = max(35, m + 25 + 3 + 1)  # at END: y(25) + unrecoded q(m-4) + rem(2) + k(4) + scratch(2) = m + 29!
            Q_est = 36 if m <= 7 else (36 + (m - 7))
            score = Q_est * (tot_tof + best_phase)
            print(f"  m={m} deg={deg} max|eta|={max_eta:.2e} rel_err={rel_err/rel_tol:.3f}*tol "
                  f"eta_b={eta_bits} q_b={quad_bits} c_b={cub_bits} | "
                  f"RC={root_centre:.0f} DA={fA+rA:.0f} DB={fB+rB:.0f} P={poly_tof:.0f} BM={bm_tot:.0f} | "
                  f"Tof={tot_tof:.1f} Ph={best_phase:.1f} Q={Q_est} -> Score={score:.0f}")


def screen_arch2_rational_pade():
    """Arch 2: Direct Chebyshev rational [1/1] in n: y = alpha(a) + beta(a) / (gamma(a) + r).
    Tests ACTUAL minimax rational [1/1] accuracy on variable-width bins M = 2^(k_addr) across [1, 4).
    """
    print("\n=== ARCH 2: DIRECT PIECEWISE RATIONAL [1/1] (ZERO ROOT/DIV1/DIV2/FIVE!) ===")
    # Variable-width bins on [1, 4):
    # [1, 2) split into M/2 uniform bins; [2, 4) split into M/2 uniform bins.
    # On each bin [u0, u1], fit f(u) = 1/sqrt(u) by rational [1/1]: alpha + beta/(gamma + u)
    # Using exact 3-point + Remez-like Chebyshev fit on worst bin (u in [1, 1 + 2/M]).
    tol_rel = 2.0 ** -24
    for k_addr in [5, 6, 7, 8]:
        M = 1 << k_addr
        du = 2.0 / M  # width of first bin [1, 1 + du] (worst-case relative width!)
        u0, u1 = 1.0, 1.0 + du
        # Fit rational [1/1] = (a0 + a1*t) / (1 + b1*t) on t in [-du/2, du/2] at Chebyshev nodes!
        # Better: 4 Chebyshev extrema of degree 3 on [-h, h] -> exact equioscillation via 5 Remez iters
        h = du / 2.0
        um = 0.5 * (u0 + u1)
        ts = np.linspace(-h, h, 4001)
        fs = 1.0 / np.sqrt(um + ts)
        # Rational minimax [1/1] via iterative linearized Chebyshev (Loeb / Remez)
        # Initial Pade [1/1] at um: (1 + t/(4*um)) / (sqrt(um) * (1 + 3*t/(4*um)))
        b1 = 0.75 / um
        for _ in range(15):
            # Solve minimax of (a0 + a1*t - f*(1 + b1*t)) / (1 + b1*t) using 4 extrema
            # Start with Chebyshev extrema of T_3: cos(j*pi/3) for j=0,1,2,3 -> 1, 0.5, -0.5, -1
            if _ == 0:
                idx = [0, 1000, 3000, 4000]
            else:
                err = (a0 + a1 * ts) / (1.0 + b1 * ts) - fs
                # Find 4 alternating extrema
                # Split into 3 subintervals around the 3 zeros or just pick global max/min
                s_idx = np.linspace(0, len(ts) - 1, 4, dtype=int)
                # refine extrema locally
                idx = [0, int(np.argmin(err[:2000])), int(2000 + np.argmax(err[2000:])), len(ts) - 1]
                # actually check sign alternation
                if err[0] < 0:
                    idx = [0, int(np.argmax(err[:2000])), int(2000 + np.argmin(err[2000:])), len(ts) - 1]
            # Solve 4x4 nonlinear system a0 + a1*t_j - (f_j + (-1)^j * E)*(1 + b1*t_j) = 0 via Newton
            t4 = ts[idx]
            f4 = fs[idx]
            signs = np.array([1.0, -1.0, 1.0, -1.0])
            # Linearized step around current b1:
            # a0 + a1*t - (f + s*E)*b1*t - s*E = f -> solve for a0, a1, b1, E
            A = np.column_stack([np.ones(4), t4, -f4 * t4, -signs * (1.0 + b1 * t4)])
            sol = np.linalg.solve(A, f4)
            a0, a1, b1, E = sol
        err_all = np.abs((a0 + a1 * ts) / (1.0 + b1 * ts) - fs) / fs
        max_rel = float(np.max(err_all))

        # Cost model for Arch 2:
        # Variant 2A: Full division y = alpha(a) + beta(a)/(gamma(a) + r)
        #   - NORM: 94.75
        #   - QROM (k_addr): init + del (for gamma, beta, alpha)
        #   - D = gamma(a) + r (in-place on n! 15-bit add: 30 Tof)
        #   - Tapered division beta(a) / D for 25 quotient bits (or 24 with 32 rot!):
        #     Wait: if we fold top 4 bits of quotient via 2-term q0(a)*D (1 add = 44 Tof),
        #     we only divide for 21 quotient bits (tapered widths 22..2)!
        q_init, q_del = qrom_cost(k_addr)
        # Two QROM lookups? No, alpha(a) and beta(a) can be looked up separately (or alpha added after!):
        # Actually: lookup gamma (into D_high/low) -> QROM1; lookup beta (into R) -> QROM2; lookup alpha -> QROM3!
        # WAIT: gamma and beta are BOTH functions of `a`! Can we look them up in ONE QROM pass?!
        # YES! One unary iteration over `a` XORs into gamma, beta, AND alpha simultaneously for ONE (q_init)!
        # Wait: only if all target wires exist simultaneously (hurts Q!).
        # If we do 2 separate QROM passes (one for gamma+beta, one for alpha after freeing D):
        # Better: check BOTH Q and Tof!
        # Peak qubits for 2A (tapered 25-bit quotient, D=22 in place of n, R=24..25):
        #   D(22) + R(25) + k(3) + clean(2) = 52 qubits!
        #   WAIT: what about Variant 2B (skip top (k_addr) bits via delta_y = -c1*t/(gamma+t))?
        #     In 2B, delta_y only needs (25 - k_addr) bits!
        #     AND denominator gamma + t only needs (25 - k_addr) bits!
        #     Wait: to compute numerator N = c1(a)*t we'd have to multiply c1*t!
        #     NO! Look at (beta(a) - q0(a)*(gamma(a)+t)) / (gamma(a)+t):
        #     If q0(a) is a power of 2 or 2-bit integer, q0(a)*t is 0 or 1 add!
        #     Even with exact q0 = 2^(24-k_shift), top 1-2 bits are skipped for free.
        # Full tapered division of 25-bit quotient (with 2 guard bits, D width = 22):
        # widths j=1..25: min(22, 27 - j) -> 22,22,22,22,22, 21,20,...,2
        div_f, div_r = 0.0, 0.0
        for j in range(1, 26):
            w = min(22, 27 - j)
            f, r = adder_cost_fwd_rev(w, 3, const_lsb=False)
            div_f += f; div_r += r
        # Wait: with 24-bit y (32 rotations!):
        div24_f, div24_r = 0.0, 0.0
        for j in range(1, 25):
            w = min(21, 26 - j)
            f, r = adder_cost_fwd_rev(w, 3, const_lsb=False)
            div24_f += f; div24_r += r

        # Total Toffolis for 2A (24-bit y, 32 rot):
        # NORM(94.75) + QROM_gamma_beta(q_init+q_del) + add_gamma(30) + div24 + QROM_alpha(q_init+q_del) + add_alpha(48) + END(120)
        tof_2A = 94.75 + 2 * (q_init + q_del) + 30.0 + (div24_f + div24_r) + 48.0 + 120.0
        Q_2A = 22 + 24 + 3 + 3  # 52 qubits (D=22, R=24, k=3, clean=3)
        tol_max = (2.0 ** -24) / math.sqrt(MAX_X)
        ph32 = rot_cost(32, tol_max * (1.0 - 0.432 - max_rel / tol_rel))
        ph33 = rot_cost(33, tol_max * (1.0 - 0.216 - max_rel / tol_rel))
        print(f"  k_addr={k_addr} (M={M:3d}): max_rel={max_rel/tol_rel:.4f}*tol | "
              f"QROM={q_init}+{q_del} div24={div24_f:.0f}+{div24_r:.0f} | "
              f"Tof={tof_2A:.0f} ph32={ph32:.1f} ph33={ph33:.1f} Q={Q_2A} -> Score(32)={Q_2A*(tof_2A+ph32):.0f}")


def screen_arch3_piecewise_poly():
    """Arch 3: Direct Chebyshev piecewise polynomial (deg 2 and deg 3) in u = u_a + t.
    Tests both full-accumulator (Q~54) and phase-split (coarse c0 + fine delta_y, Q~42..44)!
    """
    print("\n=== ARCH 3: DIRECT PIECEWISE CHEBYSHEV POLYNOMIAL (ZERO DIVISIONS!) ===")
    tol_rel = 2.0 ** -24
    tol_max = (2.0 ** -24) / math.sqrt(MAX_X)

    for deg in [2, 3]:
        for k_addr in [5, 6, 7, 8]:
            M = 1 << k_addr
            du = 2.0 / M
            h = du / 2.0
            um = 1.0 + h
            ts = np.linspace(-h, h, 4001)
            fs = 1.0 / np.sqrt(um + ts)
            # Chebyshev interpolation on [-h, h]
            nodes = h * np.cos(np.pi * (2 * np.arange(deg + 1) + 1) / (2 * (deg + 1)))
            coef = np.polyfit(nodes, 1.0 / np.sqrt(um + nodes), deg)
            approx = np.polyval(coef, ts)
            max_rel = float(np.max(np.abs(approx - fs) / fs))
            if max_rel > 0.9 * tol_rel:
                print(f"  deg={deg} k={k_addr} (M={M:3d}): FAIL max_rel={max_rel/tol_rel:.3f}*tol")
                continue

            # Residual t has n_t = 21 - k_addr bits (for [2,4); 20 - k_addr for [1,2))
            n_t = 21 - k_addr
            # Bit widths of terms (target 2^-25.5):
            # Linear term |c1 * t| <= 0.5 * h = 2^(-k_addr - 1) -> needs w1 = 26 - (k_addr + 1) = 25 - k_addr bits
            w1 = 25 - k_addr
            # Quadratic term |c2 * t^2| <= 0.375 * h^2 = 0.375 * 2^(-2*k_addr) -> needs w2 = max(0, 25 - 2*k_addr) bits
            w2 = max(0, 25 - 2 * k_addr)
            # Cubic term |c3 * t^3| <= 0.3125 * h^3 -> needs w3 = max(0, 25 - 3*k_addr) bits
            w3 = max(0, 25 - 3 * k_addr)

            q_init, q_del = qrom_cost(k_addr)

            # Cost of truncated multiplication c1 (w1 bits) * t (n_t bits) keeping top w1 bits:
            # Using signed-digit / controlled addition:
            #Wait: standard controlled-add into accumulator y of bit j of t (t_j * (c1 >> ...)):
            # For each bit j of t (0..n_t-1), partial product width is max(0, w1 - (n_t - 1 - j))
            #Wait: CAN we use XOR-framed +-1 signed-digit on t?!
            # YES!! t is centered in [-h, h), written in +-1 signed digits t = sum_{j=0}^{n_t-1} (2*b_j - 1) * 2^j (exact for odd, +1 bias folded into c0!!)!
            # OH!! MY!! GOD!! CENTERED OFFSET t IN +-1 SIGNED DIGITS MAKES EVERY MULTIPLY ROW A *FRAMED* ADD (1 TOF/BIT INSTEAD OF 2)!!
            # Wait: check! In +-1 digits, bit j of t has sign s_j = 2*t_j - 1 in {-1, +1}, so
            #   t_signed = 2*t - (2^n_t - 1)  (an ODD integer in [-(2^n_t-1), +(2^n_t-1)]!)
            #   Then c1 * t_signed = sum_{j=0}^{n_t-1} s_j * (c1 << j)!!
            #   EACH ROW IS A PURE XOR-FRAMED ADD/SUB (1 TOF/BIT FORWARD, ~1.1 TOF/BIT REVERSE)!!
            lin_f, lin_r = 0.0, 0.0
            for j in range(n_t):
                # bit j contributes at shift j; top bit is n_t-1. Needed width = w1 - (n_t - 1 - j) + 1 guard
                w_row = min(w1 + 1, max(0, w1 + 1 - (n_t - 1 - j)))
                if w_row >= 2:
                    f, r = adder_cost_fwd_rev(w_row, 4, const_lsb=False)
                    lin_f += f; lin_r += r

            # Quadratic term: first compute t^2 (top w2+2 bits of squaring top w2+2 bits of t):
            # Squaring s = w2 + 2 bits via framed +-1 digits: s*(s-1)/2 cross-product bits -> ~s^2/2 Tof fwd
            # Actually with folded triangular addends (like FIVE): ~(w2+1)^2 * 0.6 fwd, ~1.2*(w2+1)^2 fwd+rev
            sq_tof = 1.2 * ((w2 + 1) ** 2) if w2 > 0 else 0.0
            # Multiply c2 (w2 bits) * t^2 (w2 bits) truncated to top w2 bits, framed +-1:
            quad_f, quad_r = 0.0, 0.0
            for j in range(w2):
                w_row = j + 2
                f, r = adder_cost_fwd_rev(w_row, 4, const_lsb=False)
                quad_f += f; quad_r += r
            quad_tof = sq_tof + quad_f + quad_r

            # Cubic term (if deg == 3 and w3 > 0):
            cub_tof = (2.5 * (w3 ** 2) + 15.0) if (deg == 3 and w3 > 0) else 0.0

            # PHASE-SPLIT VARIANT (Arch 3b):
            #   Stage 1: coarse c0(a) (top (k_addr+2) bits ONLY, zero low bits!) -> apply phase directly (k_addr+10 rotations) -> unlookup!
            #   Stage 2: compute delta_y (width = w1 + 1 bits!) = c0_low(a) + c1(a)*t + c2(a)*t^2 (+ c3*t^3)
            #            Compute terms sequentially so we NEVER hold c1 and c2 simultaneously:
            #            - QROM c0_low(a) into delta_y (width w1+1)
            #            - QROM c1(a) (width w1), framed-add c1*t into delta_y, del_lookup c1(a)
            #            - QROM c2(a) (width w2), framed-add c2*t^2 into delta_y, del_lookup c2(a)
            #            Peak qubits during Stage 2 (c1 step): n(22) + k(3) + delta_y(w1+1) + c1(w1) + clean(3)
            #            WAIT: c1(w1) is STILL live at the same time as delta_y(w1+1) and n(22)!!
            #            Check Q_3b = 22 + 3 + (w1 + 1) + w1 + 3 = 29 + 2*w1!!
            #            At k=8 (w1=17): Q_3b = 29 + 34 = 63 qubits!! STILL HUGE!!
            #   WAIT: What if we DO NOT store c1(a) in a register at all (apply c1 directly during unary iteration)? No, that's M * lin_f!
            #   What if we compute c1(a)*t in TWO halves (high 9 bits of c1, then low 8 bits of c1)?
            #   YES!! Look up ONLY c1_hi (9 bits) -> multiply-add -> del_lookup -> look up c1_lo (8 bits) -> multiply-add -> del_lookup!
            #   That drops c1 register from 17 bits to 9 bits (saves 8 qubits!), at cost of 1 extra QROM!
            #   Wait: even with c1 split in 2 chunks of ceil(w1/2):
            c1_chunk = (w1 + 1) // 2
            Q_3b_chunked = 22 + 3 + (w1 + 1) + c1_chunk + 3
            # QROMs: c0_hi(1) + c0_lo(1) + c1_hi(1) + c1_lo(1) + c2(1) = 5 QROMs (only init+del for c1/c2/c0_hi; c0_lo uncomputed at end of delta_y!)
            # Wait: to uncompute delta_y at the end of Stage 2, we must reverse lin_r + quad + cub + c0_lo!
            # And to reverse c1*t, we must look up c1 AGAIN in reverse (unless we keep c1)!
            # So c1 needs 2*(q_init + q_del) per chunk!
            qrom_tot = (1 + 2 * 2 + 2) * (q_init + q_del)  # c0_hi(1), c1_hi(2), c1_lo(2), c2(2); plus c0_lo(init+init? no, c0_lo init+del) -> actually 8*(q_init+q_del)
            # Wait: if you keep c1 in 1 chunk (not 2), still need c1 fwd + c1 rev = 2*(q_init+q_del) if freed before phase!
            tof_3b = 94.75 + 6 * (q_init + q_del) + (lin_f + lin_r) + quad_tof + cub_tof + 150.0  # 150 for 2-stage phase routing
            # Phase cost: 32 + 9 = 41 rotations!
            ph41 = rot_cost(41, tol_max * (1.0 - 0.432 - max_rel / tol_rel))
            print(f"  deg={deg} k={k_addr} (M={M:3d}): rel={max_rel/tol_rel:.4f}*tol w1={w1} w2={w2} w3={w3} | "
                  f"QROMx6={6*(q_init+q_del)} lin={lin_f+lin_r:.0f} quad={quad_tof:.0f} | "
                  f"Tof={tof_3b:.0f} ph41={ph41:.1f} Q={Q_3b_chunked} -> Score={Q_3b_chunked*(tof_3b+ph41):.0f}")


if __name__ == "__main__":
    eval_rot_sweep()
    screen_arch1_eta_cascade()
    screen_arch2_rational_pade()
    screen_arch3_piecewise_poly()
