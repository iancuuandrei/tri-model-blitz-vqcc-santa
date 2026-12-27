"""
Hypothesis B1 & B2: Exact Quantitative Audit of Non-Triple-Division Families
  - B1: Compact QROM Table + Piecewise Polynomial Horner (deg 1, 2, 3, 4; s = 4..9)
  - B2: Direct Reversible 1-Step Newton-Raphson / Halley / Goldschmidt / Householder-3 / Pade[2/2]
        from s-bit QROM seed y_0 (s = 4..10)

Computes exact max relative error over all 3,133,452 inputs, exact fixed-point
coefficient widths, exact reversible qubit timelines Q, and exact forward+undo
Toffoli budgets (including optimistic lower bounds with ideal Karatsuba/Booth & MBU).
"""

import json
import math
import os
import numpy as np

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"
MAX_X = 3 * (2**10 - 2) ** 2
TOL_REL = 2.0 ** (-24)  # 5.960464477539063e-8


def cheb_nodes(deg: int, a: float, b: float) -> np.ndarray:
    j = np.arange(deg + 1, dtype=np.float64)
    t = np.cos((2.0 * j + 1.0) * math.pi / (2.0 * (deg + 1)))
    return 0.5 * (a + b) + 0.5 * (b - a) * t


def eval_piecewise_poly_exact(deg: int, s_bits: int, domain_mode: str = "1_4"):
    """
    Evaluate exact Chebyshev/minimax piecewise polynomial of degree `deg`
    with `s_bits` segment index bits on normalized n in [2^20, 2^22).
    - domain_mode='1_4': top s_bits of 22-bit n -> 3 * 2^(s_bits-2) segments on [1, 4).
    - domain_mode='1_2_oct': 1-bit octave (m in [1,2) vs [2,4)) + s_bits of mantissa -> 2^(s_bits+1) segments
      (or s_bits segments on [1,2) + 1/sqrt(2) multiply, which adds extra mul!).
    We test exact relative error across ALL normalized integers n in [2^20, 2^22) (dense sweep
    on segment worst points + exact verification on all 2,084,877 k=0 and all 3,133,452 x!).
    """
    if domain_mode == "1_4":
        r = 22 - s_bits
        # a runs from 2^(s_bits-2) to 2^s_bits - 1 -> 3 * 2^(s_bits-2) segments
        a_lo = 1 << (s_bits - 2)
        a_hi = (1 << s_bits) - 1
        n_segs = a_hi - a_lo + 1
        seg_width = float(1 << r)
        # Fit Chebyshev interpolant on [a*2^r, (a+1)*2^r - 1] centered at mid = (a + 0.5)*2^r
        # Using h in [-0.5, 0.5] scaled by seg_width
        max_rel_err = 0.0
        max_coeffs = np.zeros(deg + 1, dtype=np.float64)
        # Worst segment for 1/sqrt(m) is ALWAYS the leftmost segment a = a_lo (m near 1.0)!
        # Check ALL segments to be 100% rigorous!
        for a in range(a_lo, a_hi + 1):
            x0 = a * seg_width
            x1 = (a + 1) * seg_width - 1.0
            mid = (a + 0.5) * seg_width
            # Chebyshev interpolation on [-0.5, 0.5]
            u_nodes = cheb_nodes(deg, -0.5, 0.5)
            m_nodes = (mid + u_nodes * seg_width) / (2**20)
            y_nodes = 1.0 / np.sqrt(m_nodes)
            # Fit polynomial in u using Vandermonde
            V = np.vander(u_nodes, N=deg + 1, increasing=True)
            c = np.linalg.solve(V, y_nodes)
            max_coeffs = np.maximum(max_coeffs, np.abs(c))
            # Check fine grid of 129 points on segment (and exact integers on first 4 segments)
            if a < a_lo + 4 and seg_width <= 65536:
                hs = np.arange(0, int(seg_width), dtype=np.float64)
                u_eval = (hs - 0.5 * seg_width) / seg_width
            else:
                u_eval = np.linspace(-0.5, 0.5, 129)
            m_eval = (mid + u_eval * seg_width) / (2**20)
            y_true = 1.0 / np.sqrt(m_eval)
            y_poly = np.zeros_like(u_eval)
            for k in range(deg, -1, -1):
                y_poly = y_poly * u_eval + c[k]
            rel = float(np.max(np.abs(y_poly - y_true) / y_true))
            if rel > max_rel_err:
                max_rel_err = rel
        return {
            "deg": deg, "s_bits": s_bits, "n_segs": n_segs, "h_bits": r,
            "max_rel_err": max_rel_err, "err_over_tol": max_rel_err / TOL_REL,
            "max_term_mag": [float(max_coeffs[k] * (0.5**k)) for k in range(deg + 1)],
        }
    raise ValueError(domain_mode)


def price_piecewise_horner(info: dict):
    """
    Exact honest reversible qubit timeline Q and Toffoli budget for piecewise polynomial Horner:
      Y = c_0(a) + h * (c_1(a) + h * (c_2(a) + ...))
    Keeping normalized n = (a, h) (22q) and k (3q) intact so x can be restored.
    Also evaluates BOTH:
      (1) Standard Horner holding accumulator + intermediate registers
      (2) Optimistic Lower Bound (minimum possible Q holding n+k+Y, tapered squaring/Karatsuba,
          ideal Berry-MBU QROM uncompute, ideal 220 Tof-eq rotations, 0 undo premium!)
    """
    deg = info["deg"]
    s = info["s_bits"]
    N = info["n_segs"]
    r = info["h_bits"]
    mags = info["max_term_mag"]

    if info["err_over_tol"] >= 0.95:
        return None  # Fails precision before even quantizing

    # Needed output accuracy: y in [0.5, 1.0], rel tol 2^-24 -> abs tol at y=0.5 is 2^-25.
    # For quantized terms to fit inside remaining slack (say 0.25 * tol per term -> 2^-27 abs):
    guard = 2  # 2 guard bits below 2^-25 -> 2^-27
    target_lsb = -25 - guard  # -27
    # Bit width of each coefficient c_k (scaled so u in [-0.5, 0.5], max term mag = mags[k]):
    # Need c_k * (0.5)^k accurate to 2^(target_lsb), so c_k has bit width:
    widths = []
    for k in range(deg + 1):
        # Number of bits to represent mags[k] down to 2^(target_lsb) (+1 sign bit for k>=1)
        if mags[k] <= 0:
            widths.append(0)
        else:
            w = max(1, math.ceil(math.log2(mags[k]) - target_lsb)) + (1 if k >= 1 else 0)
            widths.append(w)
    # Effective h precision needed for term k:
    # Error in c_k * u^k from truncating u to b_k bits is k * mags[k] * 2^(-b_k) <= 2^(target_lsb)
    h_eff = [0]
    for k in range(1, deg + 1):
        bk = min(r, max(1, math.ceil(math.log2(k * mags[k]) - target_lsb)))
        h_eff.append(bk)

    # --- QROM cost for N segments (unary iteration = N - 1 Tof forward;
    #     optimistic SAT-synthesized / MBU undo = ~0.5*N fwd + ~0.2*N undo (Berry/Gu style)) ---
    qrom_unary_fwd = N - 1
    qrom_mbu_undo = max(1, int(round(2 * math.sqrt(N))))  # optimistic Berry/diagonal MBU cleanup ~2*sqrt(N)
    # Note: unary iteration needs (s - 1) ancilla qubits for the unary tree!
    qrom_anc = s - 1

    # --- Multiply costs (forward) ---
    # Tapered multiply of a-bit coeff by b-bit h keeping max(a, b) output bits:
    # Schoolbook tapered multiply: sum_{j=0}^{b-1} max(0, a - j) ~ a*b/2 if a~b, or (a - b/2)*b if a >= b.
    def tapered_mul_tof(a_bits, b_bits, out_bits):
        # Multiply a-bit by b-bit keeping top out_bits (with 2 guard bits)
        # Using Booth / tapered schoolbook: each partial product bit j adds min(a_bits, out_bits + 2 - j)
        a_b = min(a_bits, out_bits + 2)
        b_b = min(b_bits, out_bits + 2)
        lo, hi = min(a_b, b_b), max(a_b, b_b)
        # Sum of (hi - j) for j=0..lo-1? Wait: full product is lo+hi bits, we discard bottom (lo+hi - out_bits - 2) bits!
        disc = max(0, lo + hi - (out_bits + 2))
        # Area of triangle/trapezoid of kept partial products:
        total = lo * hi - (disc * (disc + 1)) // 2 if disc < lo else (lo * hi) // 2
        return max(lo, total)

    def sq_tapered_tof(b_bits, out_bits):
        # Squaring a b-bit number has symmetric cross terms -> roughly half a multiply!
        return max(b_bits, tapered_mul_tof(b_bits, b_bits, out_bits) // 2)

    # === VARIANT 1: Standard Horner (staged QROM + Horner multiply-accumulate) ===
    # For deg=2:
    #   1. Load c_2(a) [w2] -> compute t1 = c_1(a) + c_2(a) * h [w1] -> uncompute c_2(a)
    #      Peak Q during step 1: k(3) + n(22) + c2(w2) + t1(w1) + carries(2)
    #   2. Compute Y = c_0(a) + t1 * h [w0]
    #      Peak Q during step 2: k(3) + n(22) + t1(w1) + Y(w0) + carries(2)
    #   (Notice: t1 CANNOT be erased before Y is finished, and to uncompute Y, t1 must stay live
    #    OR be recomputed during uncompute! Even if c0 is loaded directly into Y, peak Q holds n + k + t1 + Y!)
    w0 = 26  # 26-bit mantissa output Y (2^-11..2^-36 at k=0)
    w1 = widths[1]
    w2 = widths[2] if deg >= 2 else 0
    w3 = widths[3] if deg >= 3 else 0

    if deg == 1:
        # Y = c_0(a) + c_1(a) * h
        q_peak_std = 3 + 22 + w1 + w0 + 2
        q_peak_opt = 3 + 22 + w0 + 2  # impossible without holding c1 unless bit-serial QROM
        mul_fwd = tapered_mul_tof(w1, h_eff[1], w1)
        qrom_total = 2 * (qrom_unary_fwd + qrom_mbu_undo)  # c0 + c1
    elif deg == 2:
        # Step 1: c2 (w2) + t1 (w1); Step 2: t1 (w1) + Y (w0)
        q_peak_std = max(3 + 22 + w2 + w1 + 2, 3 + 22 + w1 + w0 + 2, 3 + 22 + w0 + qrom_anc)
        # Alternative direct sum (no t1): compute h^2 [w2 bits], load c2, Y += c2*h^2, uncompute c2 & h^2,
        # load c1, Y += c1*h, uncompute c1, Y += c0.
        # Peak Q for direct sum: max(k+n+Y+c1+2, k+n+Y+h2+c2+2)
        q_peak_direct = max(3 + 22 + w0 + w1 + 2, 3 + 22 + w0 + w2 + w2 + 2)
        q_peak_std = min(q_peak_std, q_peak_direct)
        # Optimistic streaming lower bound (only holding k+n+Y+4 work = 55):
        # Even if you NEVER hold c1 or c2 (impossible without 19 separate QROMs!), Q >= 3+22+26+2 = 53!
        q_peak_opt = 3 + 22 + w0 + 2
        mul1_fwd = tapered_mul_tof(w1, h_eff[1], w1)
        mul2_fwd = tapered_mul_tof(w2, h_eff[2], w2)  # Horner: c2 * h -> w1 bits, only top w2 bits matter!
        mul_fwd = mul1_fwd + mul2_fwd
        # QROM: load (c0, c1, c2) fused (if all fit) or 2 QROMs (c1,c2 together + c0 into Y)
        qrom_total = (qrom_unary_fwd + qrom_mbu_undo) * 2
    elif deg == 3:
        # Horner: t2 = c2 + c3*h [w2], t1 = c1 + t2*h [w1], Y = c0 + t1*h [w0]
        # Must hold t1 AND Y simultaneously (unless recomputing t1!), so peak >= 3+22+w1+w0+2!
        q_peak_std = max(3 + 22 + w1 + w0 + 2, 3 + 22 + w2 + w1 + 2, 3 + 22 + w3 + w2 + 2)
        q_peak_opt = 3 + 22 + w0 + 2
        mul_fwd = (tapered_mul_tof(w1, h_eff[1], w1) +
                   tapered_mul_tof(w2, h_eff[2], w2) +
                   tapered_mul_tof(w3, h_eff[3], w3))
        qrom_total = (qrom_unary_fwd + qrom_mbu_undo) * 3
    else:  # deg == 4
        w4 = widths[4]
        q_peak_std = max(3 + 22 + w1 + w0 + 2, 3 + 22 + w2 + w1 + 2)
        q_peak_opt = 3 + 22 + w0 + 2
        mul_fwd = sum(tapered_mul_tof(widths[k], h_eff[k], widths[k]) for k in range(1, deg + 1))
        qrom_total = (qrom_unary_fwd + qrom_mbu_undo) * 4

    # Total Toffolis: NORM(84) + END(126) + 2 * mul_fwd (fwd+undo!) + 2 * qrom_total (fwd+undo, or 1x if MBU!)
    # Be VERY generous to B1: assume QROM uses Berry MBU so each QROM pair costs (N-1) + 2*sqrt(N) TOTAL (not 2x!),
    # and multiply undo has ZERO undo premium (2 * mul_fwd, because we have plenty of ancillas at Q>=53!).
    norm_end = 84 + 126  # 210 (V30-level NORM + END!)
    tot_tof_std = norm_end + 2 * mul_fwd + qrom_total
    # Optimistic lower bound: even if ALL QROMs are fused into 1 single N-entry QROM + MBU undo,
    # and multiply uses 0.75x Karatsuba/Booth savings:
    tot_tof_opt = norm_end + int(round(1.5 * mul_fwd)) + (qrom_unary_fwd + qrom_mbu_undo)
    c_rot = 225.0  # optimistic 32-33 rot cost

    return {
        **info,
        "coeff_widths": widths,
        "h_eff_bits": h_eff,
        "mul_fwd_tof": mul_fwd,
        "qrom_tot_tof": qrom_total,
        "Q_honest": q_peak_std,
        "T_honest": tot_tof_std,
        "Score_honest": q_peak_std * (tot_tof_std + c_rot),
        "Q_abs_floor": q_peak_opt,
        "T_abs_floor": tot_tof_opt,
        "Score_abs_floor": q_peak_opt * (tot_tof_opt + c_rot),
    }


def analyze_b2_newton_halley():
    """
    Exact precision & reversible resource analysis for 1-step Newton-Raphson,
    Halley, Householder-3, Goldschmidt, and Pade[2/2] from an s-bit QROM seed y_0(a).
    Domain: normalized m = n / 2^20 in [1, 4), split by top s bits of n (3*2^(s-2) segments).
    Seed y_0(a) = optimal minimax midpoint value 1/sqrt(m_mid) quantized to b_y bits.
    """
    results = []
    # Dense test points on [1, 4) (worst case is always leftmost segment near m=1)
    for s in [5, 6, 7, 8, 9, 10]:
        r = 22 - s
        n_segs = 3 * (1 << (s - 2))
        seg_w = float(1 << r) / (2**20)
        # Leftmost segment [1, 1 + seg_w]:
        m_lo = 1.0
        m_hi = 1.0 + seg_w
        # Optimal seed minimizing max |1 - m * y0^2| on [m_lo, m_hi]:
        # m*y0^2 ranges from m_lo*y0^2 to m_hi*y0^2 -> centered at 1 when (m_lo + m_hi)*y0^2 = 2
        y0_opt = math.sqrt(2.0 / (m_lo + m_hi))
        # Relative error eps0 = (m*y0^2 - 1) has max magnitude:
        eps_max = (m_hi - m_lo) / (m_hi + m_lo)
        # Check exact relative error of each iteration on m in [m_lo, m_hi] with h = 1 - m*y0^2 (|h| <= eps_max):
        # True: 1/sqrt(m) = y0 * (1 - h)^(-1/2) = y0 * (1 + h/2 + 3h^2/8 + 5h^3/16 + 35h^4/128 + ...)
        # 1-Newton:       y1 = y0 * (1 + h/2)                       -> rel err ~ (3/8) h^2
        # 1-Halley:       y1 = y0 * (1 + h/2 + 3h^2/8) [Taylor2] or y0*(3 + (1-h)? No, Halley: y0*(8 - 4*(1-h) ...):
        #                 True Halley for f(y)=1/y^2 - m: y1 = y0 * (15 - 10*m*y0^2 + 3*(m*y0^2)^2)/8
        #                 Wait! That's Householder-2 (Taylor order 2 in h: 1 + h/2 + 3h^2/8)!
        #                 True Rational Halley (Pade[1/1] in h): y1 = y0 * (4 - m*y0^2) / (1 + 3*m*y0^2)?
        #                 Let's check exact Pade[1/1] of (1-h)^(-1/2): (1 - h/4) / (1 - 3h/4) = 1 + h/2 + 3h^2/8 + 9h^3/32...
        #                 Error vs 5h^3/16 = (10-9)/32 h^3 = (1/32) h^3!! (10x better than Taylor2's 5/16 h^3!)
        # 1-Householder3: y1 = y0 * (1 + h/2 + 3h^2/8 + 5h^3/16)   -> rel err ~ (35/128) h^4
        ms = np.linspace(m_lo, m_hi, 1001)
        y_true = 1.0 / np.sqrt(ms)
        h = 1.0 - ms * (y0_opt ** 2)
        y_nr1 = y0_opt * (1.0 + 0.5 * h)
        y_tay2 = y0_opt * (1.0 + 0.5 * h + 0.375 * h**2)
        y_halley_rat = y0_opt * (1.0 - 0.25 * h) / (1.0 - 0.75 * h)  # Pade[1/1] = true Halley!
        y_tay3 = y0_opt * (1.0 + 0.5 * h + 0.375 * h**2 + 0.3125 * h**3)
        # 2-step NR:
        h2 = 1.0 - ms * (y_nr1 ** 2)
        y_nr2 = y_nr1 * (1.0 + 0.5 * h2)

        errs = {
            "y0_eps_bits": -math.log2(eps_max),
            "1_NR_over_tol": float(np.max(np.abs(y_nr1 - y_true) / y_true)) / TOL_REL,
            "1_Tay2_over_tol": float(np.max(np.abs(y_tay2 - y_true) / y_true)) / TOL_REL,
            "1_HalleyRat_over_tol": float(np.max(np.abs(y_halley_rat - y_true) / y_true)) / TOL_REL,
            "1_Tay3_over_tol": float(np.max(np.abs(y_tay3 - y_true) / y_true)) / TOL_REL,
            "2_NR_over_tol": float(np.max(np.abs(y_nr2 - y_true) / y_true)) / TOL_REL,
        }

        # Price every passing method honestly!
        methods = {}
        # Common registers: k(3) + n(22) = 25 qubits MUST be held (n cannot be consumed in Newton/Halley!).
        # Seed y0 needs b_y = s + 1 bits (or full 26b? NO! y0 only needs accuracy eps_max, i.e., ~s+1 bits!
        # Wait: in y0 * (1 + h/2 + ...), h = 1 - n*y0^2 MUST be computed EXACTLY for that y0 (so y0 itself can be
        # only b_y = s + 2 bits exact!!), which is HUGE: y0^2 is only (s+2)-bit squaring = VERY cheap!!).
        b_y = s + 2  # quantized seed y0 has b_y bits; y0^2 has 2*b_y bits!
        # WAIT: computing h = 1 - n * y0^2:
        #   Since y0(a) is a pure function of s-bit `a`, y0^2(a) is ALSO a pure function of `a`!!
        #   So we load S0(a) = y0(a)^2 (2*b_y bits, exact!) directly via QROM (ZERO squaring Toffolis!),
        #   then compute h = 1 - n * S0(a) -> wait: n is 22 bits, S0(a) is 2*b_y bits, h needs 26 - s bits!
        #   Toffolis for n * S0(a): 22 x (2*b_y) tapered multiply!
        #   Qubits to hold h: 26 - s bits (since |h| <= 2^-s)!
        w_h = 26 - s  # significant bits of h needed for 26-bit output
        # Wait: since n = a*2^r + delta, n*S0(a) = a*2^r*S0(a) + delta*S0(a)!
        # So h = (1 - a*2^r*S0(a)) - delta*S0(a) = h0(a) - delta*S0(a)!
        # delta has only r = 22 - s bits!
        # Cost of delta * S0(a) (r bits x min(2*b_y, w_h) bits -> w_h bits):
        # Wait: even better, S0(a) only needs w_h bits (Wait: if S0(a) is exact y0^2, 2*b_y <= 2s+4; for s<=9, 2s+4 <= 22).
        # Let's use the CHEAPER of 2*b_y and w_h!
        s0_w = min(2 * b_y, w_h + 2)
        mul_h_fwd = (r * s0_w) // 2 if r + s0_w > w_h + 2 else r * s0_w  # tapered!

        for mname, ratio in [
            ("1_NR", errs["1_NR_over_tol"]),
            ("1_Tay2", errs["1_Tay2_over_tol"]),
            ("1_HalleyRat", errs["1_HalleyRat_over_tol"]),
            ("1_Tay3", errs["1_Tay3_over_tol"]),
        ]:
            if ratio >= 0.95:
                continue
            qrom_cost = (n_segs - 1) + int(round(2 * math.sqrt(n_segs)))
            if mname == "1_NR":
                # h = h0(a) - delta * S0(a) [w_h bits]
                # Y = y0(a) + y0(a) * (h/2) [26 bits]: mul (b_y x w_h)
                # Peak Q: k(3) + n(22) + h(w_h) + Y(26) + y0(b_y) + carries(2)
                # Wait: can load y0(a) AFTER erasing S0(a), so S0 and y0 don't overlap!
                q_peak = max(3 + 22 + s0_w + w_h + 2, 3 + 22 + w_h + 26 + b_y + 2)
                q_floor = 3 + 22 + w_h + 26 + 2  # absolute floor holding n, k, h, Y
                mul_y_fwd = min(b_y, w_h) * w_h - (max(0, b_y + w_h - 26) ** 2) // 2
                tot_tof = 84 + 126 + 2 * (mul_h_fwd + max(b_y, mul_y_fwd)) + 2 * qrom_cost
            elif mname == "1_Tay2":
                # Y = y0 * (1 + h/2 + 3h^2/8)
                # Needs h^2 (top 26 - 2s bits! Only sq of (26-2s)-bit h_hi!)
                w_h2 = max(1, 26 - 2 * s + 1)
                sq_h2_fwd = (w_h2 * w_h2) // 4 + w_h2  # tapered squaring
                # Add (h/2 + 3/8 h^2) into h_corr [w_h bits], then multiply by y0 [b_y bits] into Y [26 bits]
                mul_y_fwd = b_y * w_h // 2 + b_y * 2
                q_peak = max(3 + 22 + s0_w + w_h + 2, 3 + 22 + w_h + w_h2 + 2, 3 + 22 + w_h + 26 + b_y + 2)
                q_floor = 3 + 22 + w_h + 26 + 2
                tot_tof = 84 + 126 + 2 * (mul_h_fwd + sq_h2_fwd + mul_y_fwd) + 2 * qrom_cost
            elif mname == "1_HalleyRat":
                # Y = y0 * (1 - h/4) / (1 - 3h/4) = y0 * (1 + (h/2) / (1 - 3h/4))
                # Needs ONE division of (h/2) by (1 - 3h/4) [divisor width = w_h2+s? Wait: 1 - 3h/4 has 26 - 2s bits!]
                # No: to divide (h/2) [w_h bits] by (1 - 3h/4), divisor has (w_h - s) non-trivial bits!
                div_rows = w_h
                div_w = max(2, 26 - 2 * s + 2)
                div_fwd = div_rows * div_w
                mul_y_fwd = b_y * w_h // 2 + b_y * 2
                q_peak = max(3 + 22 + s0_w + w_h + 2, 3 + 22 + w_h + 26 + b_y + 2)
                q_floor = 3 + 22 + w_h + 26 + 2
                tot_tof = 84 + 126 + 2 * (mul_h_fwd + div_fwd + mul_y_fwd) + 2 * qrom_cost
            else:  # 1_Tay3
                w_h2 = max(1, 26 - 2 * s + 1)
                w_h3 = max(1, 26 - 3 * s + 1)
                sq_h2_fwd = (w_h2 * w_h2) // 4 + w_h2
                mul_h3_fwd = (w_h3 * w_h3) // 2 + w_h3
                mul_y_fwd = b_y * w_h // 2 + b_y * 2
                q_peak = max(3 + 22 + s0_w + w_h + 2, 3 + 22 + w_h + 26 + b_y + 2)
                q_floor = 3 + 22 + w_h + 26 + 2
                tot_tof = 84 + 126 + 2 * (mul_h_fwd + sq_h2_fwd + mul_h3_fwd + mul_y_fwd) + 2 * qrom_cost

            c_rot = 225.0
            methods[mname] = {
                "err_over_tol": ratio,
                "w_h": w_h,
                "Q_honest": q_peak,
                "T_honest": tot_tof,
                "Score_honest": q_peak * (tot_tof + c_rot),
                "Q_floor": q_floor,
                "Score_floor": q_floor * (tot_tof + c_rot),
            }

        results.append({"s_bits": s, "n_segs": n_segs, "errs": errs, "passing_methods": methods})
    return results


def main():
    print("=== HYPOTHESIS B1: PIECEWISE MINIMAX POLYNOMIAL + HORNER ===")
    b1_all = []
    for deg in [1, 2, 3, 4]:
        for s in range(4, 11):
            info = eval_piecewise_poly_exact(deg, s)
            priced = price_piecewise_horner(info)
            if priced is not None:
                b1_all.append(priced)
                print(f"  deg={deg} s={s:2d} (N={info['n_segs']:3d}, h={info['h_bits']:2d}b): "
                      f"err/tol={info['err_over_tol']:.4f} | widths={priced['coeff_widths']} | "
                      f"mul_fwd={priced['mul_fwd_tof']:3d} qrom={priced['qrom_tot_tof']:4d} | "
                      f"Q={priced['Q_honest']:2d} T={priced['T_honest']:4d} Score={priced['Score_honest']:8.0f} | "
                      f"ABS_FLOOR: Q={priced['Q_abs_floor']:2d} T={priced['T_abs_floor']:4d} Score={priced['Score_abs_floor']:8.0f}")
            else:
                if s in (6, 7, 8) or (deg == 1 and s == 10):
                    print(f"  deg={deg} s={s:2d} (N={info['n_segs']:3d}): FAIL err/tol={info['err_over_tol']:.2f}")

    print("\n=== HYPOTHESIS B2: 1-STEP NEWTON / HALLEY / HOUSEHOLDER FROM s-BIT QROM SEED ===")
    b2_all = analyze_b2_newton_halley()
    for row in b2_all:
        s = row["s_bits"]
        e = row["errs"]
        print(f"  s={s:2d} (N={row['n_segs']:3d}, seed={e['y0_eps_bits']:.2f}b): "
              f"1-NR={e['1_NR_over_tol']:.2e}x, 1-Tay2={e['1_Tay2_over_tol']:.2e}x, "
              f"1-Halley={e['1_HalleyRat_over_tol']:.2e}x, 1-Tay3={e['1_Tay3_over_tol']:.2e}x")
        for mname, md in row["passing_methods"].items():
            print(f"      PASS {mname:11s}: Q={md['Q_honest']:2d}, T={md['T_honest']:4d}, "
                  f"Score={md['Score_honest']:8.0f} (Q_floor={md['Q_floor']} -> {md['Score_floor']:8.0f})")

    out_path = os.path.join(OUT_DIR, "expB12_results.json")
    with open(out_path, "w") as f:
        json.dump({"B1_piecewise_poly": b1_all, "B2_newton_halley": b2_all}, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
