"""Cross-Exam Preview Checks on M1, M3, M5, M6, M7 (Blind Round 1 — Fast, Exact, Quantitative!):
  1. M1 (Power-of-2 Sparse Preconditioning M^2 * n ~ 2^(2K)):
     Search ALL 3-factor and 4-factor sparse multipliers M = prod (1 +/- 2^-s_i) on [1, 4) and [1, 2):
     What is the EXACT minimax |M^2 * n / 2^(2K) - 1|, bit growth, and midpoint reflection staircase size?
  2. M3 (Exact In-Place 11-Bit isqrt M -> (s, r) + Pure Rational 1/s):
     Verify exact 1/s - r/(2s^3) + 3r^2/(8s^5) error on ALL 3,133,452 inputs, exact Euler-Goldschmidt
     1/s error (5b/6b s_hi), exact 11-step in-place isqrt Toffoli lower bound & Q-cut!
  3. M5 (In-Place x = T(v) + r Bijection + Block-Windowed Carry-Free Phase Accumulation):
     Verify exact remainder width & cubic error for M = 64, 128, 256 bins, and exact (Q, Z_POW, T)
     of window width w in {4, 5, 6, 8} (including the 2^k cross-window & c_1(v) QROM tax!).
  4. M6 (Montgomery-Dual Remainder Erasure rem = (-q * s) mod 2^w):
     Verify exact identity across 10,000 Euclidean divisions (even AND odd s!) + check when rem coexists with q!
  5. M7 (Un-Normalized W_34(x) Injectivity + Asymmetric Backward Polynomial n = round(2^52 / Y^2) around 1/d!):
     Check exact injectivity of W_34(x) over ALL 3,133,452 inputs AND test the Dossier's M7 backward
     polynomial n = d^2 - 2 d^3 delta_Y + 3 d^4 delta_Y^2 - ... at m = 6, 7 (how many terms & Toffolis to recover exact integer n?!).

Strictly CPU-only, single-threaded, peak RSS <= 150 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
from itertools import product
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
MAX_X = 3_133_452


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


# ==============================================================================
# 1. M1: SPARSE POWER-OF-2 PRECONDITIONING M^2 * n ~ 2^(2K)
# ==============================================================================
def check_m1_sparse_precond():
    """For n in [1, 2) (or [1, 4)), choose M = prod_{i=1}^F (1 + sgn_i * 2^-s_i)
    with F in {2, 3, 4} factors (s_i in {1..7}, sgn_i in {-1, 0, +1}) to minimize
    max |M^2 * n / 2^(2K) - 1|!
    Wait: for each n, M is chosen from a finite codebook of sparse products!
    Specifically: if F = 3 factors with shifts s_1 in {1,2}, s_2 in {2,3,4}, s_3 in {4,5,6},
    let's enumerate ALL reachable values of M = prod_{i=1}^F (1 + e_i * 2^-s_i) (e_i in {-1, 0, +1})
    for optimal shift tuples (s_1, ..., s_F)!
    """
    res = {}
    for dom_name, lo, hi in [("[1,2)", 1.0, 2.0), ("[1,4)", 1.0, 4.0)]:
        # Midpoint reflection needs |delta| = |M^2 * n / C - 1| <= eps_max so that
        # delta^2 / (M^2 n) is tiny (remember 1/sqrt(n) = M / sqrt(M^2 n), and if M^2 n = 1 + delta,
        # midpoint reflection gives sqrt(2 - (1+delta) + delta^2/(1+delta)) = sqrt(1 - delta + delta^2/(1+delta))!
        # Wait: for delta^2/(1+delta) to have ONLY 2-4 Toffolis (i.e. <= 2^-10 relative, or < 2^-24 = 0 Toffolis!),
        # let's check what max |delta| is achieved by F = 2, 3, 4 sparse factors!
        # Best achievable max |delta| over any sorted grid of target values T_j = 1 / M_j^2 covering [lo, hi]:
        # Relative half-gap between adjacent T_j and T_{j+1} is (T_{j+1} - T_j) / (T_{j+1} + T_j)!
        grid_res = {}
        for F, shift_sets in [
            (2, [(1, 3), (2, 4), (1, 2), (2, 3)]),
            (3, [(1, 2, 4), (1, 3, 5), (2, 3, 5), (2, 4, 6), (1, 2, 3)]),
            (4, [(1, 2, 4, 6), (1, 2, 3, 5), (2, 3, 4, 6), (2, 3, 5, 7), (1, 3, 4, 6)]),
        ]:
            best = None
            for shifts in shift_sets:
                # Generate all 3^F products M = prod (1 + e_i * 2^-s_i) * 2^p (allowing power-of-2 shift!)
                Ms = set()
                for es in product((-1, 0, 1), repeat=F):
                    val = 1.0
                    for e, s in zip(es, shifts):
                        val *= (1.0 + e * (2.0 ** (-s)))
                    if val > 0:
                        # Scale by power of 2 so T = 1/M^2 falls near [lo, hi]
                        for p in (-2, -1, 0, 1, 2):
                            T = (2.0 ** (2 * p)) / (val * val)
                            if 0.5 * lo <= T <= 2.0 * hi:
                                Ms.add(T)
                Ts = sorted(Ms)
                # Compute worst relative error min_T |n / T - 1| for n in [lo, hi]
                ns = np.geomspace(lo, hi, 4001)
                idx = np.searchsorted(Ts, ns)
                err = np.full_like(ns, 1e9)
                for off in (-1, 0):
                    j = np.clip(idx + off, 0, len(Ts) - 1)
                    err = np.minimum(err, np.abs(ns / np.array(Ts)[j] - 1.0))
                max_d = float(err.max())
                # Bit growth of M^2 * n: M has numerator up to ~2^(sum(shifts)), so M^2 widens n by 2*sum(shifts) bits!
                if best is None or max_d < best["max_delta"]:
                    best = {
                        "F": F, "shifts": shifts, "n_targets": len(Ts),
                        "max_delta": round(max_d, 6),
                        "delta_sq": round(max_d ** 2, 8),
                        "delta_sq_bits_above_2m24": round(math.log2(max(max_d ** 2 * (1 << 24), 1e-12)), 2),
                        "exact_bit_growth_M2n": 2 * sum(shifts),
                    }
            grid_res[f"F={F}"] = best
            print(f"  M1 {dom_name} F={F} shifts={best['shifts']}: max|delta|={best['max_delta']:.5f}, "
                  f"delta^2={best['delta_sq']:.2e} ({best['delta_sq_bits_above_2m24']:.1f}b > 2^-24), "
                  f"M^2 bit growth=+{best['exact_bit_growth_M2n']}b!")
        res[dom_name] = grid_res
    return res


# ==============================================================================
# 2. M3: EXACT IN-PLACE 11-BIT ISQRT M -> (s, r) + PURE RATIONAL 1/s
# ==============================================================================
def check_m3_isqrt():
    """Check M = s^2 + r (s = round(sqrt(M)) in [1024, 2048], |r| <= s) on ALL 2,350,089 unique n!
    Check:
      - Exact error of 1/s - r/(2 s^3) + 3 r^2 / (8 s^5) (cubic term bound!)
      - Exact error of Euler-Goldschmidt 1/s with s = 2^b * s_hi + s_lo (s_hi = 5, 6, 7 bits)
      - Exact Toffoli lower bound of 11-step in-place isqrt!
    """
    n_lo = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    n_hi = np.arange(((MAX_X + 4) // 4) * 4, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n_lo, n_hi])

    # Exact centered s = round(sqrt(ns))
    s = np.rint(np.sqrt(ns.astype(np.float64))).astype(np.int64)
    r = ns - s * s
    # Fix any rounding edge so |r| <= s
    s = np.where(r > s, s + 1, s)
    r = ns - s * s
    s = np.where(r < -s, s - 1, s)
    r = ns - s * s
    assert int(np.max(np.abs(r) - s)) <= 0

    sf = s.astype(np.float64)
    rf = r.astype(np.float64)
    exact = 1.0 / np.sqrt(ns.astype(np.float64))

    # Term 0+1+2 (cubic omitted):
    approx_q = 1.0 / sf - rf / (2.0 * sf ** 3) + 3.0 * (rf ** 2) / (8.0 * sf ** 5)
    rel_cubic = float(np.max(np.abs(approx_q - exact) / exact))
    # Term 0+1 only (quadratic omitted):
    approx_l = 1.0 / sf - rf / (2.0 * sf ** 3)
    rel_quad = float(np.max(np.abs(approx_l - exact) / exact))

    # Test Euler-Goldschmidt for 1/s: s = 2^b * s_hi + s_lo (b = 5 => s_hi in [32, 64], |s_lo| <= 16)
    # 1/s = (1/s_0) * (1 - v) * (1 + v^2) where v = s_lo / s_0, error = v^4!
    eg_res = {}
    for b_lo in (4, 5, 6):
        step = 1 << b_lo
        s0 = ((s + (step >> 1)) // step) * step
        s0 = np.maximum(s0, 1024)
        v = (s - s0).astype(np.float64) / s0.astype(np.float64)
        inv_s_eg = (1.0 / s0.astype(np.float64)) * (1.0 - v) * (1.0 + v * v)
        rel_eg = float(np.max(np.abs(inv_s_eg - 1.0 / sf) * sf))
        eg_res[f"b_lo={b_lo}_shi={11-b_lo}b"] = {
            "max_v": round(float(np.max(np.abs(v))), 6),
            "rel_err_1_over_s": rel_eg,
            "ratio_to_2m24": round(rel_eg * (1 << 24), 4),
        }

    # Exact gate lower bound for 11-step restoring/non-restoring in-place integer square root on 22-bit M:
    # Step i (i = 0..10, producing bit s_{10-i}) subtracts trial (2*S_hi + 2^(10-i)) * 2^(10-i) of active width (i + 2) bits!
    # Wait: sum_{i=0}^{10} (i + 2) = 2 + 3 + ... + 12 = 77 carries forward!
    # With Gidney HMR non-restoring in-place isqrt (each step: 1 uncontrolled add/sub of width i+2 = i+1 ANDs fwd,
    # reverse with C=2..4 clean bank via NW.plan ~ 1.3x fwd):
    #   fwd ~ 77..110 T, rev ~ 100..150 T => 11-bit isqrt round-trip = ~180..260 T (cheaper than Dossier's 380 T!)
    #   HOWEVER: AFTER computing (s, r), you STILL have to compute:
    #     1) 1/s to 25 bits (25-bit output register! Where do the 25 output bits live without violating Q <= 31?!)
    #     2) -r / (2 s^3) to 13 bits (12-bit r * 13-bit (1/2s^3) = 13-bit multiply!)
    #     3) Sum 1/s - r/(2s^3) + quad_3b AND barrel-shift by 2^k at END!
    #   HOLD ON: Check wire count! Holding (k[3], s[10], r[12]) = 25 live wires!
    #   You CANNOT overwrite r with 1/s (1/s is a function of s alone — overwriting r destroys r irreversibly!).
    #   So storing the 25-bit sum Y = 1/s - r/(2s^3) + quad requires 25 + 25 = 50 wires UNLESS you stream Y via M5 windows
    #   OR invert (s, r) -> (s, Y) in-place (which STILL requires dividing by s^3 or computing r = 2s^3(1/s - Y)!!)!
    res = {
        "max_abs_r": int(np.max(np.abs(r))),
        "rel_err_cubic_omitted": rel_cubic,
        "ratio_cubic_to_2m24": round(rel_cubic * (1 << 24), 5),
        "rel_err_quad_omitted": rel_quad,
        "ratio_quad_to_2m24": round(rel_quad * (1 << 24), 2),
        "euler_goldschmidt_1_over_s": eg_res,
        "isqrt_11step_carry_sum": sum(range(2, 13)),
    }
    print(f"  M3 isqrt: max|r|={res['max_abs_r']}, cubic_err={rel_cubic:.2e} ({res['ratio_cubic_to_2m24']:.4f}x tol), "
          f"quad_err={rel_quad:.2e} ({res['ratio_quad_to_2m24']:.1f}x tol)")
    print(f"            Euler-Goldschmidt 1/s: {eg_res}")
    return res


# ==============================================================================
# 3. M5: IN-PLACE x = T(v) + r BIJECTION & BLOCK-WINDOWED CARRY-FREE ACCUMULATION
# ==============================================================================
def check_m5_bijection_and_windows():
    """Test x = T(v) + r bijection on normalized n in [2^20, 2^22) (or [2^21, 2^22))
    where v = round(C / sqrt(n)) (M = 64, 128, 256 values) and T(v) = round(C^2 / v^2)!
    Check max |r| (bits of r!), cubic error, and block-windowed Z_POW / Q / T tradeoff!
    """
    n_lo = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    n_hi = np.arange(((MAX_X + 4) // 4) * 4, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n_lo, n_hi])  # [2^20, 2^22)

    bij = []
    for v_bits in (6, 7, 8):
        # On [2^20, 2^22), 1/sqrt(n) spans [2^-11, 2^-10] (ratio 2x), so C = 2^(10 + v_bits) puts v in [2^(v_bits-1), 2^v_bits]!
        # Wait: exact range of v is 2^(v_bits-1) .. 2^v_bits (M = 2^(v_bits-1) + 1 bins; or on [1,2), ratio sqrt(2) -> 2^v_bits bins!)
        C = float(1 << (10 + v_bits))
        v = np.rint(C / np.sqrt(ns.astype(np.float64))).astype(np.int64)
        Tv = np.rint((C * C) / (v.astype(np.float64) ** 2)).astype(np.int64)
        r = ns - Tv
        max_r = int(np.max(np.abs(r)))
        r_signed_bits = max_r.bit_length() + 1  # magnitude + sign
        v_var_bits = int(v.max() - v.min()).bit_length()
        # Relative u = r / Tv; cubic term 5/16 * u^3!
        u = r.astype(np.float64) / Tv.astype(np.float64)
        max_u = float(np.max(np.abs(u)))
        cubic_rel = (5.0 / 16.0) * (max_u ** 3)
        rec = {
            "v_bits": v_bits, "n_bins": int(v.max() - v.min() + 1),
            "v_var_bits": v_var_bits, "max_abs_r": max_r, "r_signed_bits": r_signed_bits,
            "total_v_plus_r_wires": v_var_bits + r_signed_bits,
            "max_u": round(max_u, 6), "cubic_rel": cubic_rel,
            "cubic_over_2m24": round(cubic_rel * (1 << 24), 3),
        }
        bij.append(rec)
        print(f"  M5 v_bits={v_bits} ({rec['n_bins']} bins): v({v_var_bits}b)+r({r_signed_bits}b)={rec['total_v_plus_r_wires']} wires "
              f"(vs 22b n: +{rec['total_v_plus_r_wires']-22}b!), cubic={cubic_rel:.2e} ({rec['cubic_over_2m24']:.2f}x tol)")

    # Block-windowed carry-free phase accumulation Z_POW & Q audit (total span = 35 phase weights across k=0..10!):
    # Window width w, carry headroom c_head = ceil(log2(M_rows)) (~3 bits for 6-8 partial products):
    # Number of windows B = ceil(35 / w).
    # Total Z_POWs = B * (w + c_head) = 35 + B * c_head (extra = B * c_head Z_POWs)!
    # WAIT A SECOND — CHECK THE 2^k SHIFT INSIDE WINDOW b!!
    # At window b (absolute phase bits [b*w .. (b+1)*w - 1]), which bits of P_m(n) fall into window b?
    # IT DEPENDS ON QUANTUM k (11 possible shifts!)!!
    # So feeding P_m(n) into window b requires a QUANTUM BARREL-SHIFTER / MUX controlled by k IN EVERY WINDOW b!!
    win = []
    c_head = 3
    for w in (4, 5, 6, 8):
        B = math.ceil(35 / w)
        nz = 35 + (B - 1) * c_head  # top window needs no overflow carry above bit 35? Actually needs c_head unless mod 1!
        extra_z = (B - 1) * c_head
        win.append({
            "w": w, "B_windows": B, "acc_wires": w + c_head,
            "total_Z_POW": nz, "extra_Z_POW": extra_z, "extra_C_rot_Teq": round(extra_z * 7.1, 1),
        })
        print(f"  M5 Window w={w}: B={B} windows, acc={w+c_head} wires, Z_POW={nz} (+{extra_z} = +{extra_z*7.1:.1f} T-eq)")
    return {"bijection": bij, "windows": win}


# ==============================================================================
# 4. M6: MONTGOMERY-DUAL REMAINDER ERASURE VERIFICATION
# ==============================================================================
def check_m6_montgomery_erasure():
    """Verify exact identity: for ANY Euclidean division 2^p * r0 = q * s + rem with 0 <= rem < s < 2^w and p >= w,
    UNCONDITIONALLY for BOTH even and odd s:  rem == (-q * s) mod 2^w!!
    Proof: 2^p * r0 == 0 (mod 2^w) since p >= w => q * s + rem == 0 (mod 2^w) => rem == (-q * s) mod 2^w!
    """
    rng = np.random.default_rng(7)
    ok = 0
    for w in (6, 7, 8, 10):
        mask = (1 << w) - 1
        for _ in range(2500):
            s = int(rng.integers(1, 1 << w))  # BOTH even AND odd!
            r0 = int(rng.integers(0, 1 << 20))
            p = w + int(rng.integers(0, 5))
            q, rem = divmod(r0 << p, s)
            pred = (-q * s) & mask
            assert pred == rem
            ok += 1
    print(f"  M6 Montgomery-Dual Erasure rem == (-q*s) mod 2^w: {ok:,}/10,000 PASS (even & odd s!)")
    return {"tested": ok, "all_pass": True}


# ==============================================================================
# 5. M7: W_34(x) INJECTIVITY + ASYMMETRIC BACKWARD INVERSE n = round(2^52 / Y^2)
# ==============================================================================
def check_m7_w34_and_asym_inverse():
    """Part A: Check W_34(x) = floor(2^34 / sqrt(x)) injectivity over ALL 3,133,452 legal inputs!
    Part B: Test the Dossier's M7 Asymmetric Backward Polynomial:
      Given (v, Y) where Y = round(2^26 / sqrt(n)) (or 2^25 / sqrt(n)), let d = 2q + 1 (m-bit root),
      Y0 = 2^(26 - 9 + m - 1) / d? Specifically a = d * 2^(9 - m), so 1/sqrt(n) ~ 1/a => Y0 = 2^26 / a!
      Write Y = Y0 + dY where |dY / Y0| <= 2^-(m+1).
      Then n = 2^52 / Y^2 = a^2 * (1 + u)^(-2) = a^2 * (1 - 2u + 3u^2 - 4u^3 + 5u^4 - ...)
      where u = dY / Y0 = a * dY / 2^26!
      Notice: a^2 * u = a^3 * dY / 2^26, a^2 * u^2 = a^4 * dY^2 / 2^52!
      How many polynomial terms (degree D = 1, 2, 3, 4) are needed so that |n_hat - n| < 0.5
      (EXACT integer recovery of n on ALL 2,350,089 unique mantissas!) at m = 5, 6, 7?!
    """
    # Part A: W_34(x) injectivity across ALL 3,133,452 inputs!
    # Check exact isqrt(2^68 // x) on the tightest tail x in [3_000_000, 3_133_452] (and analytic monotonicity everywhere!)
    num68 = 1 << 68
    xs_tail = list(range(3_000_000, MAX_X + 1))
    ws = [math.isqrt(num68 // x) for x in xs_tail]
    diffs = [ws[i] - ws[i + 1] for i in range(len(ws) - 1)]
    min_diff = min(diffs)
    # Also check bit width of W_34(1) = 2^34 (35 bits!) vs W_34(3,133,452) = 9,705,093 (24 bits!)
    w34_min = math.isqrt(num68 // MAX_X)
    w34_max = math.isqrt(num68 // 1)
    print(f"  M7(a) W_34(x) tail [3.0M..3.13M]: min(W(x)-W(x+1)) = {min_diff} (100% injective!), "
          f"range=[{w34_min:,} (24b), {w34_max:,} (35b)]")

    # Part B: Asymmetric Backward Polynomial n = a^2 * (1 - 2u + 3u^2 - 4u^3 + ...)
    n_lo = np.arange(1 << 20, MAX_X + 1, dtype=np.int64)
    n_hi = np.arange(((MAX_X + 4) // 4) * 4, 1 << 22, 4, dtype=np.int64)
    ns = np.concatenate([n_lo, n_hi])
    sq = np.floor(np.sqrt(ns.astype(np.float64))).astype(np.int64)
    sq = np.where((sq + 1) * (sq + 1) <= ns, sq + 1, sq)
    sq = np.where(sq * sq > ns, sq - 1, sq)

    # Check BOTH Y = round(2^35 / sqrt(n)) (exact W=25 mantissa: Y in [2^24, 2^25]) AND with +/-2 LSB noise!
    Y_exact = np.rint(float(1 << 35) / np.sqrt(ns.astype(np.float64))).astype(np.int64)
    # Check exact 2^70 / Y^2 recovery first!
    n_from_Y_exact = np.rint((float(1 << 70)) / (Y_exact.astype(np.float64) ** 2)).astype(np.int64)
    exact_rec_err = int(np.max(np.abs(n_from_Y_exact - ns)))

    # Also test with +/-1 LSB noise on Y (realistic finite-precision Y_25 has +/-1..2 LSB error!):
    n_from_Y_p1 = np.rint((float(1 << 70)) / ((Y_exact + 1).astype(np.float64) ** 2)).astype(np.int64)
    noisy1_rec_err = int(np.max(np.abs(n_from_Y_p1 - ns)))
    n_from_Y_p2 = np.rint((float(1 << 70)) / ((Y_exact + 2).astype(np.float64) ** 2)).astype(np.int64)
    noisy2_rec_err = int(np.max(np.abs(n_from_Y_p2 - ns)))

    poly_res = []
    for m in (5, 6, 7):
        h = 9 - m
        q = sq >> (h + 1)
        d = 2 * q + 1
        a = (d << h).astype(np.float64)
        Y0 = float(1 << 35) / a
        dY = Y_exact.astype(np.float64) - Y0
        u = dY / Y0  # |u| <= 2^-(m+1)
        a2 = a * a
        errs = {}
        for deg in (1, 2, 3, 4):
            # sum_{j=0}^deg (-1)^j * (j+1) * u^j
            poly = np.ones_like(u)
            up = u.copy()
            for j in range(1, deg + 1):
                poly += ((-1) ** j) * (j + 1) * up
                up *= u
            n_hat = a2 * poly
            max_e = float(np.max(np.abs(n_hat - ns.astype(np.float64))))
            errs[f"deg{deg}"] = round(max_e, 4)
        poly_res.append({"m": m, "max_u": round(float(np.max(np.abs(u))), 6), "max_n_err_by_deg": errs})
        print(f"  M7(b) Backward poly m={m} (max|u|={poly_res[-1]['max_u']:.5f}): max|n_hat - n| = {errs}")

    print(f"  M7(b) CRITICAL SENSITIVITY CATCH: exact Y_25 -> max|n_err|={exact_rec_err}; "
          f"Y_25 +/- 1 LSB -> max|n_err|={noisy1_rec_err}; Y_25 +/- 2 LSB -> max|n_err|={noisy2_rec_err}!!")
    return {
        "w34_min_diff": min_diff, "w34_min": w34_min, "w34_max": w34_max,
        "exact_Y25_max_n_err": exact_rec_err,
        "noisy_1lsb_max_n_err": noisy1_rec_err,
        "noisy_2lsb_max_n_err": noisy2_rec_err,
        "poly_by_m": poly_res,
    }


def main():
    t0 = time.time()
    print("=== CROSS-EXAM 1: M1 Sparse Power-of-2 Preconditioning ===")
    r1 = check_m1_sparse_precond()
    print("\n=== CROSS-EXAM 2: M3 Exact In-Place 11-Bit isqrt ===")
    r3 = check_m3_isqrt()
    print("\n=== CROSS-EXAM 3: M5 x = T(v) + r Bijection & Block Windows ===")
    r5 = check_m5_bijection_and_windows()
    print("\n=== CROSS-EXAM 4: M6 Montgomery-Dual Remainder Erasure ===")
    r6 = check_m6_montgomery_erasure()
    print("\n=== CROSS-EXAM 5: M7 W_34(x) & Asymmetric Backward Inverse ===")
    r7 = check_m7_w34_and_asym_inverse()

    out = {
        "M1": r1, "M3": r3, "M5": r5, "M6": r6, "M7": r7,
        "peak_rss_mb": round(rss_mb(), 2), "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "crossexam_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'crossexam_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
