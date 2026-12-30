# SPDX-License-Identifier: Apache-2.0
"""Fast precision & structure screen for NEW zero-LUT algebraic P->U curves at m=6.

Tests:
  1. Bipolar Walsh-Hadamard cubic (ZERO AND gates! Pure Z_i and Z_i^Z_j^Z_k parities!)
  2. Absorbed-cubic signed quadratic (1-piece and 2-piece m1)
  3. Truncated folded square (varying L=6,7,8, depth D=12..16, max row R=4,5,6)
  4. Nonuniform split / single-carry L=12 & L=11 with cross-term variants
  5. Effect of DIV1 rounding (baseline p0.npy vs j6_1 vs j6_2s)

Evaluates on a dense 120k probe (all worst inputs of p0 + small x + cell boundaries + stratified)
using exact 33-angle LP (mask=0) with and without ideal U[0] bit choice.
"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import test_breakthrough as TB
from verify_a1_pass import binom_cubic_a1_m6_7bit
from short_parity import apply, objective, N, S

def z_bits(t_val, B):
    """Return Z[1..B] where Z[1]=(t<0), Z[j]=(~t >> (B-j)) & 1, so 2*t+1 = sum_{j=1}^B (1-2*Z[j])*2^(B-j)."""
    Z = [None]
    Z.append((t_val < 0).astype(np.int64))
    for i in range(2, B + 1):
        Z.append(((~t_val) >> (B - i)) & 1)
    return Z

def folded_square_trunc(Z, B, shift_out, max_sum, max_i=None, keep_half=False):
    """Folded square (2T+1)^2 / 2^shift_out keeping pairs (i,j) with 1<=i<j<=B, i+j<=max_sum, i<=max_i."""
    if max_i is None:
        max_i = B
    top_exp = 2 * B + 2 - shift_out
    # Exact: (2T+1)^2 / 2^shift_out = const - sum_{i<j} (Z_i^Z_j) * 2^(top_exp - i - j)
    const_exact = ((1 << B) - 1) ** 2 / float(1 << shift_out)
    int_sum = np.zeros_like(Z[1])
    half_sum = np.zeros_like(Z[1])
    dropped_mean = 0.0
    n_int_pairs = 0
    n_half_pairs = 0
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            sh = top_exp - i - j
            if i <= max_i and (i + j) <= max_sum:
                if sh >= 0:
                    int_sum += (Z[i] ^ Z[j]) << sh
                    n_int_pairs += 1
                elif sh == -1 and keep_half:
                    half_sum += (Z[i] ^ Z[j])
                    n_half_pairs += 1
                else:
                    dropped_mean += 0.5 * (2.0 ** sh)
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    # Centering constant:
    c0 = const_exact - dropped_mean + (0.25 if n_half_pairs > 0 else 0.0)
    val = int(round(c0)) - int_sum - (half_sum >> 1)
    return val, n_int_pairs, n_half_pairs

def walsh_cubic(Z, max_lin=6, max_tri_sum=9, step_u=1, include_quartic_tweak=True):
    """EXACT Bipolar Walsh-Hadamard expansion of 2^27 * t^3 (+ optional quartic in U units)!
    ZERO AND gates! Every term is Z[k] or (Z[i]^Z[j]^Z[k]).
    2^27 * t^3 = 64 * x^3 where x = sum_{k=1}^B (1 - 2*Z[k]) * 2^-k.
      Linear coeff of (1-2*Z[k]): 64 * (2^-k - 2 * 2^(-3k))
      Triple coeff of (1-2*(Z[i]^Z[j]^Z[k])): 384 * 2^(-(i+j+k)) = 3 * 2^(7 - (i+j+k))
    Note: (1 - 2*b) -> constant + (-2*b), so bit weight of b in U is -2 * coeff!
    Wait: check sign!
      Linear: +64*(2^-k - 2*2^(-3k))*(1 - 2*Z[k]) -> bit weight of Z[k] in U is -128*(2^-k - 2*2^(-3k)).
      Triple: +384*2^(-(i+j+k))*(1 - 2*(Z[i]^Z[j]^Z[k])) -> bit weight in U is -768*2^(-(i+j+k)) = -3 * 2^(8 - i - j - k)!
    """
    acc = np.zeros_like(Z[1], dtype=np.float64)
    n_terms = 0
    for k in range(1, max_lin + 1):
        w = 64.0 * (2.0 ** (-k) - 2.0 * (2.0 ** (-3 * k)))
        # Round bit weight (-2*w) to multiple of step_u:
        bw = round((2.0 * w) / step_u) * step_u
        if bw != 0:
            acc += (bw / 2.0) * (1.0 - 2.0 * Z[k])
            n_terms += 1
    for i in range(1, 10):
        for j in range(i + 1, 10):
            for k in range(j + 1, 10):
                if i + j + k <= max_tri_sum:
                    w = 384.0 * (2.0 ** (-(i + j + k)))
                    bw = round((2.0 * w) / step_u) * step_u
                    if bw != 0:
                        acc += (bw / 2.0) * (1.0 - 2.0 * (Z[i] ^ Z[j] ^ Z[k]))
                        n_terms += 1
    if include_quartic_tweak:
        # 2^27 * t^4 = 0.5 * x^4 in [0, 0.5]. Mean is ~0.1; at edges it's +0.5!
        # Using 0.5 * (1 - (Z1^Z2)) adds +0.5 on m1=1, 0 on m1=0 -> matches x^4 to +-0.12 ULP!
        acc += 0.5 * (1 - (Z[1] ^ Z[2]))
    return np.rint(acc).astype(np.int64), n_terms

def walsh_cubic_integer_P(Z, variant="w9"):
    """Exact INTEGER-IN-P Walsh cubic (every term has integer weight in P, so 2*g3 in U!).
    Returns g3 in units of P (multiply by 2 for U!)."""
    # Exact weights in P (half of U):
    #   Z1: -16, Z2: -14, Z3: -7.75 (~ -8), Z4: -3.97 (~ -4), Z5: -2, Z6: -1
    #   (1,2,3): -6
    #   (1,2,4): -3
    #   (1,2,5): -1.5, (1,3,4): -1.5
    #   (1,2,6): -0.75, (1,3,5): -0.75, (2,3,4): -0.75
    # Constant offset = sum of half the negative weights so E[g3]=0!
    z1, z2, z3, z4, z5, z6 = Z[1], Z[2], Z[3], Z[4], Z[5], Z[6]
    t123 = z1 ^ z2 ^ z3
    t124 = z1 ^ z2 ^ z4
    t125 = z1 ^ z2 ^ z5
    t134 = z1 ^ z3 ^ z4
    if variant == "w8_intP":
        # Linear: -16*z1 - 14*z2 - 8*z3 - 4*z4 - 2*z5 - z6 (sum=45)
        # Triples: -6*t123 - 3*t124 - 2*t125 - 1*t134 (sum=12) -> total sum=57, half=28.5
        # Better: -1*t125 - 2*t134 or -2*t125 - 2*t134 (sum=13 -> total=58, half=29!)
        g3 = 29 - (16*z1 + 14*z2 + 8*z3 + 4*z4 + 2*z5 + z6 + 6*t123 + 3*t124 + 2*t125 + 2*t134)
        return g3, 10
    elif variant == "w8_compact":
        # Even fewer triples: just t123(-6), t124(-3), t125(-2), t134(-1) + -16z1-14z2-8z3-4z4-2z5
        # sum = 44 + 12 = 56, half = 28!
        g3 = 28 - (16*z1 + 14*z2 + 8*z3 + 4*z4 + 2*z5 + 6*t123 + 3*t124 + 2*t125 + 1*t134)
        return g3, 9
    elif variant == "w9_intP":
        # Include (1,2,6), (1,3,5), (2,3,4) with weight -1 each (sum=3), and -1 each for t125, t134?
        # Wait: exact (1,2,5) and (1,3,4) are -1.5 each; (1,2,6),(1,3,5),(2,3,4) are -0.75 each.
        # In P units: -16z1-14z2-8z3-4z4-2z5-z6 - 6*t123 - 3*t124 - 2*t125 - 2*t134 - (z1^z2^z6) - (z1^z3^z5) - (z2^z3^z4)
        # sum = 45 + 16 = 61 -> half = 30.5 -> use 30 or 31
        t126 = z1 ^ z2 ^ z6; t135 = z1 ^ z3 ^ z5; t234 = z2 ^ z3 ^ z4
        g3 = 30 - (16*z1 + 14*z2 + 8*z3 + 4*z4 + 2*z5 + z6 + 6*t123 + 3*t124 + 2*t125 + 2*t134 + t126 + t135 + t234)
        return g3, 13
    elif variant == "w7_tiny":
        # ONLY 2 triples t123(-6), t124(-4) + 5 linear! sum = 44 + 10 = 54, half = 27!
        g3 = 27 - (16*z1 + 14*z2 + 8*z3 + 4*z4 + 2*z5 + 6*t123 + 4*t124)
        return g3, 7
    elif variant == "w9_halfU":
        # Exact weights in U (including odd integers!): returns U units directly (not P!)
        t126 = z1 ^ z2 ^ z6; t135 = z1 ^ z3 ^ z5; t234 = z2 ^ z3 ^ z4
        # U weights: -32z1 - 28z2 - 16z3 - 8z4 - 4z5 - 2z6 - 12*t123 - 6*t124 - 3*t125 - 3*t134 - 2*t126 - 2*t135 - 1*t234
        # sum = 90 + 29 = 119 -> half = 59.5 -> 60
        u3 = 60 - (32*z1 + 28*z2 + 16*z3 + 8*z4 + 4*z5 + 2*z6 + 12*t123 + 6*t124 + 3*t125 + 3*t134 + 2*t126 + 2*t135 + t234)
        return u3, 13
    raise ValueError(variant)

def absorbed_signed_quad(t_val, B, L, pieces=1):
    """Test Chebyshev 1-piece and 2-piece signed quadratic absorption of cubic (ZERO cubic!)."""
    # Exact u = |2*t+1| / 2^(B + L - 26 + 1)? Let's use exact t = (2*t_val + 1) * 2^(L - 27)
    t_f = (2.0 * t_val + 1.0) * (2.0 ** (L - 27))
    s = np.where(t_val < 0, -1.0, 1.0)
    u = np.abs(t_f)
    delta = 1.0 / 129.0
    if pieces == 1:
        # Fit u^3 on [0, delta] by a*u^2 + b*u + c (Chebyshev: 1.5*d*u^2 - 0.375*d^2*u + 0.0625*d^3)
        c3 = s * (1.5 * delta * u * u - 0.375 * (delta ** 2) * u + 0.0625 * (delta ** 3))
        return np.rint((1 << 27) * (u * u + c3)).astype(np.int64)
    elif pieces == 2:
        # Split at u = 1/256 (bit m1):
        m1 = (u >= 1.0 / 256.0)
        v = 256.0 * u - m1.astype(np.float64)
        # On m1=0: 2^27 u^3 = 8 v^3 approx 8 v^2 - 0.59
        # On m1=1: 2^27 u^3 = 8 + 24v + 24v^2 + 8v^3 approx 7.41 + 24v + 32v^2
        c3_u = s * np.where(m1, 7.41 + 24.0 * v + 32.0 * v * v, 8.0 * v * v - 0.59)
        return np.rint((1 << 27) * u * u + c3_u).astype(np.int64)

def quick_lp(w, ref, tol, base_delta):
    """Fast cutting-plane LP on probe set (33 angles, mask=0)."""
    e = ((w.astype(np.uint64) << 28) - ref).view(np.int64)
    bits = np.arange(33, dtype=np.int64)
    slack0 = tol - np.abs(e + apply(w, base_delta))
    ix = np.argpartition(slack0, min(len(tol) - 1, 500))[:500]
    for _ in range(20):
        a = (w[ix, None] >> bits) & 1
        A = np.column_stack([np.r_[a, -a], np.ones(2 * len(ix))])
        b = np.r_[(tol[ix] - e[ix]) / S, (tol[ix] + e[ix]) / S]
        res = linprog([0] * 33 + [-1], A_ub=A, b_ub=b, bounds=(None, None), options=dict(threads=1))
        if not res.success:
            return -1e18, None
        z = res.x * S
        if z[-1] < -1e7:
            return float(z[-1]), None
        dd = np.rint(z[:-1]).astype(np.int64)
        margin = tol - np.abs(e + apply(w, dd))
        m_min = int(margin.min())
        if m_min >= z[-1] - 40:
            return m_min, dd
        ix = np.union1d(ix, np.argpartition(margin, min(len(tol) - 1, 250))[:250])
    return int(margin.min()), dd

def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    base_delta = specs[0]["lp"]["delta"]

    # Build a hard 100k probe: all x<=2048, worst 15k inputs of baseline, cell edges, stratified sample
    p_all = p0["p"].astype(np.int64)
    q_all = p0["q"].astype(np.int64)
    k_all = p0["k"].astype(np.int64)
    xs_all = np.arange(1, N + 1, dtype=np.int64)
    n_all = np.empty(N, dtype=np.int64)
    n_all[3:] = xs_all[3:] << (2 * k_all[3:])
    for i in range(3): n_all[i] = specs[0]["small_n"][i]
    c_all = (2 * q_all + 1) * 8.0
    t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
    u_ex_all = (1 << 27) * (c_all / np.sqrt(n_all.astype(np.float64)) - 1.0)
    dp2_all = 2.0 * (p_all - (1 << 26) * t_all)

    # Worst |dp2| + worst baseline slack + stratified
    hard_lo = np.argpartition(dp2_all, 15000)[:15000]
    hard_hi = np.argpartition(-dp2_all, 15000)[:15000]
    # Also extreme |t| (near +-1/129):
    hard_t = np.argpartition(-np.abs(p_all), 15000)[:15000]
    strat = np.arange(0, N, 53, dtype=np.int64)
    small = np.arange(0, 2048, dtype=np.int64)
    idx = np.unique(np.concatenate([small, hard_lo, hard_hi, hard_t, strat]))
    print(f"Hard probe size: {len(idx)} (built in {time.perf_counter()-t0:.2f}s)", flush=True)

    p = p_all[idx]; q = q_all[idx]; k = k_all[idx]
    ref = base["ref"][idx]; tol = base["tol"][idx]
    u_ex = u_ex_all[idx]; f_ex = u_ex - 2.0 * ((1 << 26) * t_all[idx])

    def test_curve(name, f_u, desc=""):
        """Test a candidate f_u (in U units; we sweep best constant offset ub in -2..+4 and check even-quantized)."""
        best_m = -1e18; best_ub = 0; best_err = 0.0
        # Compute optimal offset from median(f_ex - f_u) + 1:
        est_ub = int(round(float(np.median(f_ex - f_u)) + 1.0))
        for ub in range(est_ub - 2, est_ub + 3):
            u = 2 * p + f_u + ub
            # Cap extreme U >= 2^20 to avoid wrap in main_m
            ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
            u_c = np.clip(u, -(1 << 20), (1 << 20) - 1)
            y, _ = E.main_m(q, u_c, 6)
            w = T.obs_standard(y, k)
            m_val, _ = quick_lp(w, ref, tol, base_delta)
            if m_val > best_m:
                best_m = m_val; best_ub = ub
                df = (f_u + ub) - f_ex
                best_err = (float(df.min()), float(df.max()), float(df.std()), ovf)
        ph = f"{objective(best_m):7.2f}" if best_m > 0 else "   FAIL"
        print(f"{name:42s} | ub={best_ub:+3d} | df=[{best_err[0]:+5.2f},{best_err[1]:+5.2f}] s={best_err[2]:4.2f} ovf={best_err[3]:3d} | M={best_m:12.0f} | {ph} | {desc}", flush=True)

    print("\n" + "=" * 125)
    print("=== PART 1: BASELINE & WALSH-HADAMARD ZERO-AND CUBIC (L=6, B=14) ===")
    T6 = p >> 6
    Z6 = z_bits(T6, 14)
    sq_base, _, _ = folded_square_trunc(Z6, 14, 15, 16, keep_half=True)
    c_binom7 = np.minimum(binom_cubic_a1_m6_7bit(T6, 6), 60)
    test_curve("0. baseline (S_D16h + binom7_cap60)", ((sq_base + c_binom7 + 1) & ~1), "7 rows+h, 7b binom")

    for wv in ["w9_halfU", "w9_intP", "w8_intP", "w8_compact", "w7_tiny"]:
        g3, nt = walsh_cubic_integer_P(Z6, wv)
        c3_u = g3 if wv == "w9_halfU" else 2 * g3
        test_curve(f"1. S_D16h + Walsh({wv})", ((sq_base + c3_u + 1) & ~1), f"0-AND cubic ({nt} xor terms)")

    print("\n=== PART 2: TRUNCATED FOLDED SQUARE (L=6) + WALSH CUBIC (0 ANDs!) ===")
    g3_w8, _ = walsh_cubic_integer_P(Z6, "w8_intP")
    g3_w9, _ = walsh_cubic_integer_P(Z6, "w9_intP")
    g3_w7, _ = walsh_cubic_integer_P(Z6, "w7_tiny")
    for D, kh, mi, tag in [
        (16, True, 7, "D16+h (7r)"),
        (15, False, 7, "D15 no-h (7r)"),
        (15, False, 6, "D15 max_i=6 (6r)"),
        (15, False, 5, "D15 max_i=5 (5r)"),
        (14, False, 6, "D14 intP (6r, 0 maj!)"),
        (14, False, 5, "D14 intP max_i=5 (5r)"),
        (13, False, 5, "D13 step2P (5r)"),
        (13, False, 4, "D13 max_i=4 (4r)"),
    ]:
        sq, ni, nh = folded_square_trunc(Z6, 14, 15, D, max_i=mi, keep_half=kh)
        test_curve(f"2. L=6 {tag} + w8_intP", ((sq + 2 * g3_w8) & ~1), f"sq_bits={ni}+{nh}h")
        if D in (14, 15) and mi in (5, 6):
            test_curve(f"2b. L=6 {tag} + w9_intP", ((sq + 2 * g3_w9) & ~1), f"sq_bits={ni}+{nh}h")
            test_curve(f"2c. L=6 {tag} + w7_tiny", ((sq + 2 * g3_w7) & ~1), f"sq_bits={ni}+{nh}h")

    print("\n=== PART 3: LARGER SPLITS L=7 (B=13), L=8 (B=12) + WALSH CUBIC ===")
    for L in (7, 8):
        B = 20 - L
        TL = p >> L
        ZL = z_bits(TL, B)
        so = 27 - 2 * L
        # exact top_exp = 2*B + 2 - so = 42 - 2L - 27 + 2L = 15 ALWAYS!
        g3L, _ = walsh_cubic_integer_P(ZL, "w8_intP")
        for D, kh, mi in [(16, True, 7), (15, False, 6), (14, False, 6), (14, False, 5)]:
            sqL, ni, nh = folded_square_trunc(ZL, B, so, D, max_i=mi, keep_half=kh)
            test_curve(f"3. L={L} B={B} D={D} i<={mi} + w8", ((sqL + 2 * g3L) & ~1), f"sq_bits={ni}+{nh}h")

    print("\n=== PART 4: ABSORBED-CUBIC SIGNED QUADRATICS (ZERO CUBIC!) ===")
    for pieces in (1, 2):
        fq = absorbed_signed_quad(T6, 14, 6, pieces=pieces)
        test_curve(f"4. L=6 absorbed_quad pieces={pieces}", fq & ~1, "0 cubic")

    print("\n=== PART 5: NONUNIFORM SPLIT L=8 WITH 1-BIT & 2-BIT CROSS TERM ===")
    # P = 2^8 * T8 + L8; cross = 4*t*(L8 - 128) = 4*t*(64*(2*p7-1) + 32*(2*p6-1) + ...)
    T8 = p >> 8; Z8 = z_bits(T8, 12)
    sq8, _, _ = folded_square_trunc(Z8, 12, 11, 15, max_i=6, keep_half=False)
    g3_8, _ = walsh_cubic_integer_P(Z8, "w8_intP")
    # 4*t * 64 * (2*p7-1) = 256*t*(2*p7-1). Since 256*t in (-2, 2), exact value in U is in (-2, 2)!
    #Wait: Z8[1] is sign, Z8[2]..Z8[5] give magnitude! Using ONLY (Z8[1]^p7) with weight 2 when m1=1!
    p7 = (p >> 7) & 1; p6 = (p >> 6) & 1
    m1_8 = 1 - (Z8[1] ^ Z8[2])
    m2_8 = 1 - (Z8[1] ^ Z8[3])
    s8 = 1 - 2 * Z8[1]
    # 4*t*(L8-128) in U: at m1=1 (|t| in [1/256, 1/128]), 256*|t| ~ 1.5, so 256*t*(2*p7-1) ~ 1.5*s*(2*p7-1), plus 128*t*(2*p6-1) ~ 0.75*s*(2*p6-1)
    # Wait: even simpler! In terms of Z8 and p7, p6:
    # (2*p7-1)*s = 1 - 2*(Z8[1] ^ (1-p7))!
    # Wait: just test the exact cross term quantized to 1b/2b/3b of H!
    t_approx_3b = (1 - 2*Z8[1]) * (0.5*m1_8 + 0.25*m2_8 + 0.125) / 128.0
    cross_1b = np.rint(4.0 * t_approx_3b * (64.0 * (2*p7 - 1))).astype(np.int64)
    cross_2b = np.rint(4.0 * t_approx_3b * (64.0 * (2*p7 - 1) + 32.0 * (2*p6 - 1))).astype(np.int64)
    test_curve("5. L=8 D15 + w8 + 1b_cross(p7)", (sq8 + 2*g3_8 + cross_1b) & ~1, "L=8+p7")
    test_curve("5. L=8 D15 + w8 + 2b_cross(p7,p6)", (sq8 + 2*g3_8 + cross_2b) & ~1, "L=8+p7,p6")

    print(f"\nTotal screen time: {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
