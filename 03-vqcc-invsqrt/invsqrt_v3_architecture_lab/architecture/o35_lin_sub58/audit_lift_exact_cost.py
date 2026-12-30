# SPDX-License-Identifier: Apache-2.0
"""Exact complexity audit of:
  1. LIFT (7+3) Forward A4: minimal ANF / AND counts of (C[3], C[4], C[5]) on (a0..a3, c0..c2) and (a0..a3, s, c1, c2)!
  2. LIFT (7+3) Reverse R1: exact column term counts of H_sq(A7n) - 64*sgn*(A7n/128)^3 mod 512 (and Walsh-cubic simplification!),
     plus checking whether dividing by 3 or using a minimal 2-term cubic achieves 0 errors!
  3. Exact Walsh-Hadamard (ZERO-AND!) cubic+square truncation error on 646T_L7 & 649T_L7 & 664T_L7!
"""
from __future__ import annotations

import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
CURVE = ARCH / "o35_curve"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, CURVE, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from screen_v2 import z_bits
from phase1_screen import h_taylor_m6


def gf2_min_degree_anf(keys, vals, nbits):
    """Find minimum-degree Boolean polynomial agreeing with (keys, vals) on reachable keys (via GF(2) solve)."""
    # Enumerate monomials by degree 0, 1, 2, 3, ...
    K_u, idx = np.unique(keys, return_index=True)
    y = (vals[idx] & 1).astype(np.uint8)
    m = len(K_u)
    monos = []
    for deg in range(nbits + 1):
        for mask in range(1 << nbits):
            if bin(mask).count("1") == deg:
                monos.append((deg, mask))
    # Build columns and test feasibility at max_deg = 1, 2, 3, 4...
    for max_deg in range(1, nbits + 1):
        cols = [mask for d, mask in monos if d <= max_deg]
        A = np.zeros((m, len(cols)), dtype=np.uint8)
        for ci, mask in enumerate(cols):
            A[:, ci] = ((K_u & mask) == mask).astype(np.uint8)
        # Solve A * x = y over GF(2) via Gaussian elimination
        M = np.hstack([A, y[:, None]]).copy()
        r = 0
        piv_cols = []
        for ci in range(len(cols)):
            piv = np.flatnonzero(M[r:, ci])
            if len(piv) == 0:
                continue
            p = r + int(piv[0])
            if p != r:
                M[[r, p]] = M[[p, r]]
            nz = np.flatnonzero(M[:, ci])
            nz = nz[nz != r]
            if len(nz):
                M[nz] ^= M[r]
            piv_cols.append((r, ci))
            r += 1
            if r == m:
                break
        if np.any(M[r:, -1]):
            continue
        # Extract basic solution (free vars = 0)
        x = np.zeros(len(cols), dtype=np.uint8)
        for ri, ci in piv_cols:
            x[ci] = M[ri, -1]
        terms = [cols[ci] for ci in range(len(cols)) if x[ci]]
        return max_deg, terms
    return None, None


def fmt_anf(terms, names):
    out = []
    for mask in terms:
        if mask == 0:
            out.append("1")
        else:
            vs = [names[i] for i in range(len(names)) if (mask >> i) & 1]
            out.append("&".join(vs))
    return " ^ ".join(out) if out else "0"


def main():
    db = np.load(HERE / "db_f5dm1_1ms_d2m19.npy", mmap_mode="r")  # 646T_L7
    P = np.unique(db["p"].astype(np.int64))
    L = 7; B = 13; hn = 4096
    H_tab = h_taylor_m6(L, 0) >> 1
    T = P >> L; L_in = P & 127
    H_v = H_tab[T + hn]
    S = L_in + H_v
    L_out = S & 127
    C = S >> L
    T_new = T + C
    mag_old = np.where(T < 0, ~T, T)
    mag_new = np.where(T_new < 0, ~T_new, T_new)
    s_old = (T < 0).astype(np.int64)
    s_new = (T_new < 0).astype(np.int64)

    print("=== 1. LIFT (7+3) FORWARD A4 MINIMAL-DEGREE ANF (C in [0, 48]) ===", flush=True)
    A4 = mag_old >> 8  # bits 0..3 = a0..a3
    c0, c1, c2 = C & 1, (C >> 1) & 1, (C >> 2) & 1
    for lbl, key, names in [
        ("A4 + (c0,c1,c2) [7b]", (A4 << 3) | (c2 << 2) | (c1 << 1) | c0, ["c0", "c1", "c2", "a0", "a1", "a2", "a3"]),
        ("A4 + (s,c1,c2)  [7b]", (A4 << 3) | (c2 << 2) | (c1 << 1) | s_old, ["s", "c1", "c2", "a0", "a1", "a2", "a3"]),
    ]:
        print(f"\n  Key: {lbl}")
        for bidx, bname in [(3, "q0=C[3]"), (4, "q1=C[4]"), (5, "q2=C[5]")]:
            vb = (C >> bidx) & 1
            deg, terms = gf2_min_degree_anf(key, vb, len(names))
            # Count degree >=2 terms
            n_nl = sum(1 for m in terms if bin(m).count("1") >= 2)
            print(f"    {bname}: min_deg={deg}, total_terms={len(terms)}, nonlin_terms={n_nl}")
            print(f"      ANF: {fmt_anf(terms, names)}")

    # Also check A4 per-value C distribution on (a0..a3, s, c1, c2)
    print("\n  Per-A4 exact C range (s=0 vs s=1):")
    for a in range(16):
        m0 = (A4 == a) & (s_old == 0)
        m1 = (A4 == a) & (s_old == 1)
        s0_str = f"[{C[m0].min():2d},{C[m0].max():2d}]" if m0.any() else "none"
        s1_str = f"[{C[m1].min():2d},{C[m1].max():2d}]" if m1.any() else "none"
        print(f"    A4={a:2d} ({a:04b}): s=0 C in {s0_str:8s}  s=1 C in {s1_str:8s}")

    print("\n=== 2. LIFT (7+3) REVERSE R1 EXACT FORMULAS ON A7_new (lbits=2, s=1) ===", flush=True)
    # Check how sparse a cubic correction on A7n (top 3 bits b4, b5, b6!) gives 0 errors!
    A7n = mag_new >> 5
    sgn_n = np.where(s_new == 1, -1.0, 1.0)
    b = [(A7n >> k) & 1 for k in range(7)]  # b[0]..b[6] (b[6] is MSB!)
    H_sq_n = 0.375 * ((A7n + 0.5) ** 2)
    L_hi2 = (L_out & 0x60) + 16.0
    # Test simple linear / 1-AND / 2-AND functions of b[6], b[5], b[4] times sgn_n:
    # Note: -64*sgn_n*(A7/128)^3 at octants o=0..7 (A7/16):
    #   o=0: 0, o=1: -0.1, o=2: -1, o=3: -3.4, o=4: -8, o=5: -15.6, o=6: -27, o=7: -42.9..64!
    #   Try linear combo of b[6], b[5], b[4] and b[6]&b[5], b[6]&b[4]!
    for lbl, corr in [
        ("-32*sgn*(b6&b5) - 16*sgn*(b6&b4)",         -32*sgn_n*(b[6]&b[5]) - 16*sgn_n*(b[6]&b[4])),
        ("-32*sgn*(b6&b5) - 16*sgn*(b6)",            -32*sgn_n*(b[6]&b[5]) - 16*sgn_n*b[6]),
        ("-32*sgn*(b6&b5) - 16*sgn*(b6&b5&b4)",      -32*sgn_n*(b[6]&b[5]) - 16*sgn_n*(b[6]&b[5]&b[4])),
        ("-32*sgn*(b6&b5) - 16*sgn*b6 - 16*sgn*(b6&b5&b4)", -32*sgn_n*(b[6]&b[5]) - 16*sgn_n*b[6] - 16*sgn_n*(b[6]&b[5]&b[4])),
        ("-48*sgn*(b6&b5) - 16*sgn*(b6&b4)",         -48*sgn_n*(b[6]&b[5]) - 16*sgn_n*(b[6]&b[4])),
        ("-32*sgn*(b6&b5) - 16*sgn*b5 - 16*sgn*b6",  -32*sgn_n*(b[6]&b[5]) - 16*sgn_n*b[5] - 16*sgn_n*b[6]),
        ("PURE LINEAR -32*sgn*b6 - 16*sgn*b5",       -32*sgn_n*b[6] - 16*sgn_n*b[5]),
        ("PURE LINEAR -24*sgn*b6 - 16*sgn*b5",       -24*sgn_n*b[6] - 16*sgn_n*b[5]),
        ("PURE LINEAR -32*sgn*b6 - 16*sgn*b5 - 8*sgn*b4", -32*sgn_n*b[6] - 16*sgn_n*b[5] - 8*sgn_n*b[4]),
    ]:
        X_hat = H_sq_n + corr - L_hi2 + 64.0
        res = X_hat - 128.0 * C
        span = res.max() - res.min()
        mid = 0.5 * (res.max() + res.min())
        C_dec = 2 * np.floor((X_hat - mid + 128.0 - 128.0 * c0) / 256.0).astype(np.int64) + c0
        errs = int(np.sum((C_dec & 7) != (C & 7)))
        print(f"  {lbl:50s}: span={span:5.1f} -> errs={errs}", flush=True)

    # Also test EXACT bipolar Z_new expansion of H_sq(T_new) = (3/2) * (T_new^2) / 2^12 mod 512!!
    # Look! Z_new = z_bits(T_new, 13):
    #   H_sq(T_new) = 6144 - sum_{i<j} 3 * 2^(13 - i - j) * (Z_i ^ Z_j)
    #   Notice: 6144 == 0 (mod 512)!!
    #   Keep ONLY i+j <= 10 (wait: weight 3*2^(13-10) = 24? No, weight of i+j=9 is 48, i+j=10 is 24, i+j=11 is 12!)
    #   Wait: in mod 512, we need bits 4, 5, 6, 7, 8 (weights 16, 32, 64, 128, 256)!
    #   Check exact column weights of -3 * sum 2^(13-i-j)*(Z_i^Z_j) + linear cubic (ZERO ANDs!!) in Z_new!
    t_grid_n = T_new
    Zn = z_bits(t_grid_n, 13)
    # Wait: compute exact error when keeping ONLY pairs with i+j <= max_ij AND pure Walsh cubic triples!
    # In Z_new, s_k = 1 - 2*Z_k, x_new = (-s_1 + s_2/2 + s_3/4 + ...) ? Let's check exact sign:
    # From screen_v2: T_mid = (T + 0.5) = -2048 * s_1 + ... Wait: let's check directly from Zn!
    s_vec = [None] + [1.0 - 2.0 * Zn[k] for k in range(1, 10)]
    # Check x_new = (T_new + 0.5) / 4096 = -0.5*s_1 + 0.25*s_2 + ...?
    x_rec = -0.5 * s_vec[1] + sum((2.0 ** (-k)) * s_vec[k] for k in range(2, 10))
    err_x = np.abs(x_rec - (T_new + 0.5) / 4096.0).max()
    print(f"\n  Check x_new Walsh identity err = {err_x:.6f}")

    # Test pure 0-AND Walsh formula for R1: H_sq_trunc(i+j<=k) + Walsh_cubic(-64 * x^3)!
    # Remember: x_new = sum w_k * s_k with w_1 = -1/2, w_k = +2^(-k) for k>=2!
    # Wait: x^2 = sum w_k^2 + 2 * sum_{i<j} w_i w_j s_i s_j = 1/3 + ...
    # Notice: for i=1, w_1*w_j = -2^(-1-j), so s_1*s_j = 1 - 2*(Z_1^Z_j) has OPPOSITE sign from i>=2!
    # Wait: let's check exact H_sq in Z_new!
    # For T_new: H_sq_ex = 1.5 * 4096 * x_new^2 = 6144 * x_new^2!
    # Check if 6144 * x_new^2 == 2048 - 3*sum_{i<j} ... wait: Z[1] = (T<0), Z[k] = (~T_bit ^ Z[1])?
    # Let's check exact formula of Z_k in screen_v2!
    hsq_check = 6144.0 * (((T_new + 0.5) / 4096.0) ** 2)
    hsq_z = np.full(len(T_new), 6144.0)
    for i in range(1, 9):
        for j in range(i + 1, 9):
            if i + j <= 10:
                hsq_z -= 3.0 * (2.0 ** (13 - i - j)) * (Zn[i] ^ Zn[j])
    print(f"  Check hsq_z(ij<=10) - hsq_ex: min={(hsq_z-hsq_check).min():.1f}, max={(hsq_z-hsq_check).max():.1f}")
    # Now check R1 error with hsq_z(ij<=9/10) + pure 0-AND Walsh cubic (-64 * x^3 truncated to few terms)!
    # Compute exact Walsh coeffs of -64 * x^3 on (s_1..s_5)!
    w_s = [None, -0.5] + [2.0 ** (-k) for k in range(2, 10)]
    w_sq_sum = sum(w_s[k] ** 2 for k in range(1, 10))
    # Linear terms of -64*x^3: -64 * w_i * (w_i^2 + 3*(w_sq_sum - w_i^2)) * s_i
    # Triple terms of -64*x^3: -64 * 6 * w_i * w_j * w_k * s_i*s_j*s_k
    for mij in (9, 10):
        hsq_t = np.full(len(T_new), 6144.0)
        n_pairs = 0
        for i in range(1, 9):
            for j in range(i + 1, 9):
                if i + j <= mij:
                    hsq_t -= 3.0 * (2.0 ** (13 - i - j)) * (Zn[i] ^ Zn[j])
                    n_pairs += 1
        # Add ONLY linear s_1, s_2, s_3 and triple (1,2,3) of -64*x^3!
        for c_lbl, c_val in [
            ("lin(s1,s2) only",       -64.0 * sum(w_s[i]*(3*w_sq_sum - 2*w_s[i]**2)*s_vec[i] for i in (1, 2))),
            ("lin(s1,s2,s3) + t123",  -64.0 * sum(w_s[i]*(3*w_sq_sum - 2*w_s[i]**2)*s_vec[i] for i in (1, 2, 3))
                                      - 64.0 * 6 * w_s[1]*w_s[2]*w_s[3] * (s_vec[1]*s_vec[2]*s_vec[3])),
            ("lin(s1..3)+t123+t124",  -64.0 * sum(w_s[i]*(3*w_sq_sum - 2*w_s[i]**2)*s_vec[i] for i in (1, 2, 3))
                                      - 64.0 * 6 * w_s[1]*w_s[2]*w_s[3] * (s_vec[1]*s_vec[2]*s_vec[3])
                                      - 64.0 * 6 * w_s[1]*w_s[2]*w_s[4] * (s_vec[1]*s_vec[2]*s_vec[4])),
        ]:
            X_hat = hsq_t + c_val - L_hi2 + 64.0
            res = X_hat - 128.0 * C
            span = res.max() - res.min()
            mid = 0.5 * (res.max() + res.min())
            C_dec = 2 * np.floor((X_hat - mid + 128.0 - 128.0 * c0) / 256.0).astype(np.int64) + c0
            errs = int(np.sum((C_dec & 7) != (C & 7)))
            print(f"  0-AND R1 ij<={mij} ({n_pairs:2d} pairs) + {c_lbl:22s}: span={span:5.1f} -> errs={errs}", flush=True)

    print("\n=== 3. ZERO-AND WALSH-HADAMARD CUBIC ERROR FOR FIVE (80 * x^3 + 1.09 * x^4)! ===", flush=True)
    t_grid = np.arange(-4096, 4096, dtype=np.int64)
    Z = z_bits(t_grid, 13)
    p_mid = (t_grid.astype(np.float64) + 0.5) * 128.0
    pf = p_mid / (2.0 ** 26)
    H_c_ex = (2.5 * (pf ** 3) + (35.0 / 8.0) * (pf ** 4)) * (2.0 ** 26)
    leg = np.abs(t_grid) <= (520224 >> 7)
    s_g = [None] + [1.0 - 2.0 * Z[k] for k in range(1, 14)]
    # Exact x = (t_grid + 0.5)/4096 = 128*pf!
    # Wait: check exact sign of x in terms of Z!
    w_g = [None, -0.5] + [2.0 ** (-k) for k in range(2, 14)]
    x_g = sum(w_g[k] * s_g[k] for k in range(1, 14))
    assert np.abs(x_g - (t_grid + 0.5) / 4096.0).max() < 1e-12
    w2 = sum(w_g[k] ** 2 for k in range(1, 14))
    # Print Walsh cubic terms of 80 * x^3 sorted by magnitude, and max error vs cutoff!
    for max_ijk in (9, 10, 11, 12):
        val = np.zeros_like(H_c_ex)
        n_lin = 0; n_tri = 0
        for i in range(1, 10):
            c_i = 80.0 * w_g[i] * (3 * w2 - 2 * w_g[i] ** 2)
            if abs(c_i) >= 80.0 * 6 * (2.0 ** (-max_ijk)):
                val += c_i * s_g[i]; n_lin += 1
        for i in range(1, 10):
            for j in range(i + 1, 10):
                for k in range(j + 1, 11):
                    if i + j + k <= max_ijk:
                        val += 80.0 * 6 * w_g[i] * w_g[j] * w_g[k] * (s_g[i] * s_g[j] * s_g[k])
                        n_tri += 1
        # Add 0-AND quartic approx via 1 - 2*(Z1^Z2) + ... (wait: quartic is EVEN -> pairs s_i*s_j + 1.09!)
        # Actually exact 2-term quartic: (35/32)*x^4 in s_i*s_j!
        # (x^2)^2 has linear-in-pairs (s_i*s_j) -> ALREADY absorbed into H_sq pairs!!
        # Plus 4-tuples s_i*s_j*s_k*s_l (max 24*(1/2)*(1/4)*(1/8)*(1/16) = 3/128 * 1.09 = 0.025 H!! ZERO!!)!
        # WAIT A SECOND!! CHECK THAT!!
        # 24 * (35/32) * (1/2 * 1/4 * 1/8 * 1/16) = 0.0256 H!!
        # SO QUARTIC (35/32)*x^4 IS **99% PURELY QUADRATIC IN s_i (s_i*s_j = 1 - 2*(Z_i^Z_j)) -> ZERO EXTRA GATES!!**
        e_no_q4 = float(np.abs(val[leg] - H_c_ex[leg]).max())
        # Compute exact quadratic part of (35/32)*x^4:
        # x^4 = (sum w_i^2 + 2 sum_{i<j} w_i w_j s_i s_j)^2
        #     = const + 4*sum_{i<j} w_i w_j (w2 - w_i^2 - w_j^2) s_i s_j + ...
        q4_quad = np.full_like(H_c_ex, (35.0 / 32.0) * (w2**2 + 2 * sum((w_g[i]*w_g[j])**2 for i in range(1, 14) for j in range(i+1, 14))))
        for i in range(1, 8):
            for j in range(i + 1, 9):
                # exact coeff of s_i*s_j in x^4 is 4*w_i*w_j * (3*w2 - 2*w_i^2 - 2*w_j^2) ? Let's compute via FFT/exact!
                pass
        # Exact projection of (35/32)*x^4 onto const + {s_i*s_j for i+j<=8}:
        q4_ex = (35.0 / 32.0) * (x_g ** 4)
        q4_proj = np.full_like(q4_ex, float(np.mean(q4_ex)))
        for i in range(1, 8):
            for j in range(i + 1, 9):
                if i + j <= 8:
                    basis = s_g[i] * s_g[j]
                    q4_proj += float(np.mean(q4_ex * basis)) * basis
        e_with_q4 = float(np.abs((val + q4_proj)[leg] - H_c_ex[leg]).max())
        print(f"  0-AND Walsh cubic i+j+k<={max_ijk:2d} ({n_lin} lin + {n_tri:2d} triples): err_no_q4={e_no_q4:.3f}H, err_with_0AND_q4={e_with_q4:.3f}H!", flush=True)


if __name__ == "__main__":
    main()
