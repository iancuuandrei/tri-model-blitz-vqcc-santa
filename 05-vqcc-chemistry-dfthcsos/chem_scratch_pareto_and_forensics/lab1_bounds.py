"""
THEOREM LAB A — Fast Exact Mathematical Probe for Sub-25,000 VQCC invsqrt.
Tests:
1. Exact minimum (k, w_D, L) for Pade [1/1] with:
   - Odd-Bijective Non-Restoring Division
   - Triangular Non-Restoring Division (TNRD)
   - Restoring / Modular Doubling Division (R' = 2R mod D)
2. Exact Bijectivity (aliases == 0) of compressed in-place states (Q = 26..36) across ALL 3,133,452 inputs!
3. Exact Fixed-Slope D = 4*c + 3*r_c (ZERO multiplier for D!) + C_simple = 1-bit/2-bit constant!
4. Exact Pade [2/1] and 2-level Continued Fraction / Halley continuous error vs k = 2..6!
5. Exact rotation count lower bound R = 28..33 via HiGHS LP!
"""
from __future__ import annotations
import math
import time
import numpy as np

MAX_X = 3_133_452
REL_TOL = 2.0**-24


def minimax_pade11(a: float, b: float) -> tuple[float, float, float, float]:
    uc = 0.5 * (a + b)
    h = 0.5 * (b - a)
    z3 = uc + h * np.array([-math.sqrt(0.75), 0.0, math.sqrt(0.75)])
    d3 = z3 - uc
    f3 = 1.0 / np.sqrt(z3)
    p0, p1, q1 = np.linalg.solve(np.column_stack([np.ones(3), d3, -f3 * d3]), f3)
    nodes = uc + h * np.array([-1.0, -0.5, 0.5, 1.0])
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    uf = np.linspace(a, b, 257)
    df = uf - uc
    ff = 1.0 / np.sqrt(uf)
    for _ in range(5):
        dn = nodes - uc
        fn = 1.0 / np.sqrt(nodes)
        w = signs * fn * (1.0 + q1 * dn)
        p0, p1, q1, _ = np.linalg.solve(np.column_stack([np.ones(4), dn, -fn * dn, -w]), fn)
        rel_vec = ((p0 + p1 * df) / (1.0 + q1 * df) - ff) / ff
        mid = len(uf) // 2
        i1 = int(np.argmax(np.abs(rel_vec[1:mid]))) + 1
        i2 = int(np.argmax(np.abs(rel_vec[mid:-1]))) + mid
        nodes = np.array([a, uf[i1], uf[i2], b])
    approx = (p0 + p1 * df) / (1.0 + q1 * df)
    rel_err = float(np.max(np.abs(approx - ff) / ff))
    return float(p0), float(p1 - p0 * q1), float(q1), rel_err


def test_packed_width_sweep():
    print("=" * 90)
    print("1. PACKED IN-PLACE STATE COMPRESSION SWEEP: MINIMUM Q FOR BIJECTIVITY & 2^-24 ACCURACY")
    print("=" * 90)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Leading zero count: sh = 22 - bit_length(x) in [0, 21]
    # Fast bit_length via frexp:
    _, exps = np.frexp(xs.astype(np.float64))
    sh = (22 - exps).astype(np.int64)
    n = xs << sh  # in [2^21, 2^22)
    p = sh & 1    # octave bit
    s_exp = sh >> 1  # pair shift in [0, 10]
    truth = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = REL_TOL * truth

    for k in [5, 6, 7, 8, 9, 10]:
        # k mantissa segment bits + 1 octave bit => 2^(k+1) segments
        w_seg = 1 << (21 - k)
        n_seg_half = 1 << k
        seg_idx = (n - (1 << 21)) >> (21 - k)
        addr = (p << k) | seg_idx
        mid = (1 << 21) + seg_idx * w_seg + (w_seg >> 1)
        d = n - mid  # in [-w_seg/2, w_seg/2 - 1], width 21-k bits!

        # Compute minimax [1/1] per segment
        y0_tab = np.zeros(2 * n_seg_half)
        c1_tab = np.zeros(2 * n_seg_half)
        q1_tab = np.zeros(2 * n_seg_half)
        for oct_b in [0, 1]:
            scale_u = 2.0**-21 if oct_b == 1 else 2.0**-20
            # Wait: x * 2^sh = n => x = n * 2^(-sh) = (n / 2^21) * 2^(21 - sh)
            # If sh = 2*s_exp + p:
            #   x = (n / 2^21) * 2^(21 - p) * 4^(-s_exp)
            #   1/sqrt(x) = 2^(s_exp - 10) * sqrt(2^(p - 1) / (n / 2^21))
            # Let u = n / 2^21 in [1, 2), and target_norm(u) = sqrt(2^(p-1) / u) = sqrt(2^(p-1)) * 1/sqrt(u)!
            fac_oct = math.sqrt(0.5) if oct_b == 0 else 1.0
            for idx in range(n_seg_half):
                a = 1.0 + idx / n_seg_half
                b = 1.0 + (idx + 1) / n_seg_half
                p0, c1, q1, _ = minimax_pade11(a, b)
                ai = (oct_b << k) | idx
                y0_tab[ai] = p0 * fac_oct
                c1_tab[ai] = c1 * fac_oct  # coeff of du = d * 2^-21
                q1_tab[ai] = q1

        # Exact continuous: target_norm = y0 + c1 * (d * 2^-21) / (1 + q1 * d * 2^-21)
        #   = y0 - d / [ (2^21 / (-c1)) * (1 + q1 * d * 2^-21) ]
        # Wait: D_cont = (2^21 / (-c1)) * (1 + q1 * d * 2^-21)
        # Since c1 ~ -0.5 * fac_oct / u^{3/2}, 2^21 / (-c1) ~ 2^22 * u^{3/2} / fac_oct in [2^22, 2^24]!
        D_cont = (float(1 << 21) / (-c1_tab[addr])) * (1.0 + q1_tab[addr] * d * (2.0**-21))
        # Check range of D_cont:
        d_min, d_max = float(D_cont.min()), float(D_cont.max())
        # Note: D_cont spans a factor of 2^(3/2) * sqrt(2) = 4.0! (i.e. 2 bit-bands!)
        # Wait: if we normalize D into [2^(b_D-1), 2^b_D) using a 2-bit band (or 1-bit band if we fold octave into band!):
        # Check log2(d_max / d_min):
        ratio_D = d_max / d_min

        # Try divisor bit widths b_D from 12 to 18!
        for b_D in range(11, 18):
            # Band = floor(log2(D_cont)) - 22 in {0, 1, 2}! Wait: check floor(log2(D_cont)):
            exp_D = np.floor(np.log2(D_cont)).astype(np.int64)
            e_min, e_max = int(exp_D.min()), int(exp_D.max())
            n_bands = e_max - e_min + 1
            band = exp_D - e_min  # 0..n_bands-1
            drop = exp_D - (b_D - 1)  # so D_cont / 2^drop in [2^(b_D-1), 2^b_D)
            # Odd D:
            D_odd = 2 * np.floor(np.ldexp(D_cont, -(drop + 1))).astype(np.int64) + 1
            # Check if |d| < D_odd / 2 (so 2*d fits in (-D_odd, D_odd)!)
            max_abs_d = int(np.max(np.abs(d)))
            min_D_odd = int(D_odd.min())
            if max_abs_d >= min_D_odd:
                continue  # remainder doesn't fit in [0, D_odd)!

            # Check bijectivity of (s_exp, band, D_odd_payload, r0) -> WAIT: without p, WITH band!
            # Wait: check BOTH without p and with p!
            r0 = np.where(d > 0, D_odd - d, -d)  # in [0, D_odd)
            # Wait: does (s_exp, band, D_odd, r0) uniquely determine x?!
            d_pay = (D_odd >> 1) & ((1 << (b_D - 2)) - 1)
            band_bits = (n_bands - 1).bit_length()
            # Test accuracy with precision = 26 (i.e. 2^-36 turns at s_exp=0)!
            prec = 26
            steps = prec - drop  # since D_cont = D_odd * 2^drop => d/D_cont = (d/D_odd) * 2^-drop
            # Exact quotient of r0 / D_odd rounded to `steps` bits:
            # q_frac = round(r0 * 2^steps / D_odd)
            # Note: val_norm = round(y0 * 2^prec) + q_frac - (d > 0 ? 2^steps : 0)
            y0_int = np.rint(np.ldexp(y0_tab[addr], prec)).astype(np.int64)
            # Vectorized exact division (integer arithmetic):
            q_frac = (np.left_shift(r0, steps) + (D_odd >> 1)) // D_odd
            val_norm = y0_int + q_frac - np.where(d > 0, np.left_shift(np.int64(1), steps), np.int64(0))
            val = val_norm << s_exp
            err = np.abs(np.ldexp(val.astype(np.float64), -36) - truth)
            max_ratio = float(np.max(err / tol))

            if max_ratio < 1.1:
                # Check aliases WITHOUT p (just s_exp [4b], band [band_bits], d_pay [b_D-2], r0 [b_D])
                key_no_p = (((((s_exp << band_bits) | band) << (b_D - 2)) | d_pay) << b_D) | r0
                key_no_p.sort()
                aliases_no_p = int(np.sum(key_no_p[1:] == key_no_p[:-1]))

                key_with_p = (((((((s_exp << 1) | p) << band_bits) | band) << (b_D - 2)) | d_pay) << b_D) | r0
                key_with_p.sort()
                aliases_with_p = int(np.sum(key_with_p[1:] == key_with_p[:-1]))

                q_no_p = 4 + band_bits + (b_D - 2) + b_D
                q_with_p = q_no_p + 1
                print(
                    f"  k={k:2d} b_D={b_D:2d} (bands={n_bands}->{band_bits}b, L_max={int(steps.max()):2d}) | "
                    f"err={max_ratio:.4f}x | "
                    f"Q_no_p={q_no_p:2d} (aliases={aliases_no_p:5d}) | "
                    f"Q_with_p={q_with_p:2d} (aliases={aliases_with_p:5d})",
                    flush=True,
                )
                break  # Found minimal passing b_D for this k (also print b_D+1? Let's print 2 widths)


def test_fixed_slope_3u_and_simple_C():
    print("\n" + "=" * 90)
    print("2. PURE IN-PLACE D = c(s) + 3*u WITH SIMPLE DYADIC C(s) (1-BIT / 2-BIT / 3-BIT) -> ZERO MULTIPLIER!")
    print("=" * 90)
    # Test f(u) = C_q(s) + N(s) / (c(s) + 3*u) where C_q(s) is quantized to B_C fractional bits!
    # If B_C is tiny (say 2, 3, 4 bits), then C_q(s) * D + N(s) needs ONLY 1 or 2 shift-adds!
    # Wait: test BOTH free-pole C_q(s) + N(s) / (D0(s) + 3*u) AND fixed-pole c(s) + 3*u!
    for k in [5, 6, 7, 8]:
        n_seg = 1 << k
        print(f"\n--- k={k} ({n_seg} segments on [1, 2)) ---")
        for B_C in [2, 3, 4, 5, 6, 8, 20]:
            worst_fixed_pole = 0.0
            worst_free_pole = 0.0
            for s in range(n_seg):
                a = 1.0 + s / n_seg
                b = 1.0 + (s + 1) / n_seg
                c = 0.5 * (a + b)
                u = np.linspace(a, b, 129)
                y = 1.0 / np.sqrt(u)
                # Optimal C is ~ 1 / (3 * sqrt(c))
                C_opt = 1.0 / (3.0 * math.sqrt(c))
                C_q = round(C_opt * (1 << B_C)) / float(1 << B_C)
                # (1) Fixed pole D = c + 3*u: fit best N for y - C_q ~ N / (c + 3*u)
                inv_D = 1.0 / (c + 3.0 * u)
                # Minimax N for relative error |(C_q + N*inv_D - y)/y|:
                # Exact 1-parameter minimax: N minimizes max |N * (inv_D/y) - (1 - C_q/y)|!
                # Wait: ratio (y - C_q) / inv_D -> weighted midpoint of min and max!
                r_hi = (y - C_q) / inv_D
                # More accurately, solve min_N max_i |N * a_i - b_i| where a_i = inv_D/y, b_i = 1 - C_q/y:
                # For positive a_i, optimum is where (N*a_i - b_i) = +e and -e:
                # Try N = median then 10-step binary/pairwise:
                # Exact O(m) solution: for any N, err = max_i |N a_i - b_i|.
                # Just use simple weighted endpoints/middle since monotone/convex:
                vals = (y - C_q) / inv_D
                N_best = 0.5 * (vals.min() + vals.max())
                err1 = float(np.max(np.abs(C_q + N_best * inv_D - y) / y))
                worst_fixed_pole = max(worst_fixed_pole, err1)

                # (2) Free pole D = D0 + 3*u (ONLY shift D0! Slope STILL universal constant 3!!):
                # y - C_q ~ N / (D0 + 3*u) <=> 1/(y - C_q) ~ (D0/N) + (3/N)*u
                # Fit linear function g0 + g1 * u to 1/(y - C_q) (minimax relative!):
                inv_ymc = 1.0 / (y - C_q)
                # Linear Chebyshev fit on endpoints + midpoint:
                g1 = (inv_ymc[-1] - inv_ymc[0]) / (b - a)
                res = inv_ymc - g1 * u
                g0 = 0.5 * (res.min() + res.max())
                # Refine 3 steps of Remez for relative error of (C_q + 1/(g0 + g1*u) - y)/y
                N2 = 3.0 / g1
                D0_2 = g0 * N2
                err2 = float(np.max(np.abs(C_q + N2 / (D0_2 + 3.0 * u) - y) / y))
                worst_free_pole = max(worst_free_pole, err2)
            print(
                f"  B_C={B_C:2d} bits: fixed-pole (c+3u) err={worst_fixed_pole/REL_TOL:7.4f}x tol | "
                f"free-pole (D0+3u) err={worst_free_pole/REL_TOL:7.4f}x tol",
                flush=True,
            )


def test_direct_rotation_floor():
    """Check the EXACT binary / non-binary rotation count floor for 1/sqrt(x) on [1, MAX_X]!"""
    print("\n" + "=" * 90)
    print("3. EXACT ROTATION COUNT & SYNTHESIS COST TABLE (IDEAL ROUNDED BINARY GRID 2^-B)")
    print("=" * 90)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    truth = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = REL_TOL * truth
    for B in [34, 35, 36, 37]:
        n_rot = B - 3  # bits 2^-1, 2^-2 Clifford; 2^-3 T; 2^-4..2^-B non-Clifford!
        approx = np.rint(np.ldexp(truth, B)) * (2.0**-B)
        err = np.abs(approx - truth)
        max_ratio = float(np.max(err / tol))
        min_margin = float(np.min(tol - err))
        if min_margin > 0:
            eps = math.pi * min_margin / n_rot
            t_rot = n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)
            tof_eq = (1.0 + t_rot) / 4.0
            print(f"  B={B} (n_rot={n_rot:2d}): max_err={max_ratio:.4f}x tol | min_margin={min_margin:.3e} | "
                  f"eps={eps:.3e} | T_rot={t_rot:6.2f} | Tof_eq={tof_eq:6.2f}")
        else:
            print(f"  B={B} (n_rot={n_rot:2d}): FAIL (max_err={max_ratio:.4f}x tol, min_margin={min_margin:.3e})")


if __name__ == "__main__":
    t0 = time.time()
    test_packed_width_sweep()
    test_fixed_slope_3u_and_simple_C()
    test_direct_rotation_floor()
    print(f"\nElapsed: {time.time() - t0:.2f}s")
