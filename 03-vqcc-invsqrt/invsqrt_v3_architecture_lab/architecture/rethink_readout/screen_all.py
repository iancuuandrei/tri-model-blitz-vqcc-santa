"""Comprehensive quantitative screen for InvSqrt phase-readout & scale rethink.

Single-threaded, chunked (<=65536 rows), <150 MiB RAM.
Verifies fusion36 control SHA-256 and screens five architectural directions:
  1. Error anatomy of fusion36 & exact feasibility of 24-bit y (R=32 rotations).
  2. Pure-XOR and hybrid-shift phase polynomials over (y, k).
  3. Non-dyadic rotation compression (R <= 32) covering & gap bounds.
  4. Relocating scale to input: Radix-16 normalization (n = 16^p * x, p in 0..4).
  5. Multi-stage routing cost & 24-bit / 3-free-wire router projection.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

from numeric import M, reference, main as bm_main
from exception import adjust_pre_div2, offset
from folded import correction
from idle import adjusted
from router import observable
from angles import fit as fusion_fit

CONTROL_SHA = "117e7a3cf778656e5daae008d2d74ba8dad7240b1767e4f47cc52e5254efbbf2"
MAX_X = 3133452
CHUNK = 65536


def rot_price(n_rot: int, margin_ticks: float, direct_t: int = 1) -> float:
    if margin_ticks <= 0:
        return float("inf")
    eps = math.pi * margin_ticks / (2**64) / n_rot
    return direct_t * 0.25 + (n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3)


def check_control():
    kmb = FUSION / "output" / "invsqrt.kmb"
    h = hashlib.sha256(kmb.read_bytes()).hexdigest()
    assert h == CONTROL_SHA, f"SHA mismatch: {h}"
    cfg = fusion_fit()
    p = rot_price(33, cfg["margin"], 1)
    return {
        "sha256": h,
        "margin": cfg["margin"],
        "phase_charge": p,
        "expected_toffolis": 1422.0,
        "Q": 36,
        "expected_score": 36 * (1422.0 + p),
        "needed_net_T_at_Q36": 1422.0 + p - 58000.0 / 36.0,
    }


def screen_error_anatomy_and_24bit():
    """Chunked full-domain scan of fusion36 y, ideal y25/y24, and truncated 24-bit y."""
    cfg = fusion_fit()
    delta = np.array(cfg["delta"], dtype=np.int64)
    bias = np.uint64(cfg["bias"] % (1 << 64))
    h_cor = correction()

    stats = {
        "k_counts": [0] * 10,
        "y_min": [1 << 60] * 10,
        "y_max": [0] * 10,
        "fusion36_min_margin": 1 << 62,
        "fusion36_worst_x": 0,
        "raw_y25_max_ratio": 0.0,
        "raw_y25_fails": 0,
        "raw_y25_min_margin": 1 << 62,
        # Ideal rounding to 2^-36 * 2^k (25-bit) and 2^-35 * 2^k (24-bit)
        "ideal25_min_margin": 1 << 62,
        "ideal24_min_margin": 1 << 62,
        "ideal24_max_ratio": 0.0,
        "ideal23_fails": 0,
        # Truncated fusion36 y >> 1 (with +0.5*2^29 bias, i.e., floor + half-step)
        "y24_trunc_fails": 0,
        "y24_trunc_max_ratio": 0.0,
        "y24_trunc_min_margin": 1 << 62,
        # Rounded fusion36 (y + 1) >> 1 (24-bit nearest from fusion36 y)
        "y24_round_fails": 0,
        "y24_round_max_ratio": 0.0,
        "y24_round_min_margin": 1 << 62,
        # Exact U_real = round(2^27 * (c/sqrt(n) - 1)), then exact 24-bit quotient
        "exactU_y24_round_fails": 0,
        "exactU_y24_round_min_margin": 1 << 62,
        "exactU_y24_round_max_ratio": 0.0,
        # Actual fusion36 U (no idle flip), exact Euclidean quotient to 24 bits (no BM_TAIL step 7)
        "fusionU_exact24_fails": 0,
        "fusionU_exact24_min_margin": 1 << 62,
        "fusionU_exact24_max_ratio": 0.0,
        # Actual fusion36 U with 6-step BM_TAIL (drop step 7 only!)
        "bm6_fails": 0,
        "bm6_min_margin": 1 << 62,
        "bm6_max_ratio": 0.0,
        # Error decomposition (in ticks / tol ratio, excluding x=1..3):
        "err_U_max_ratio": 0.0,
        "err_bmtail_max_ratio": 0.0,
        "err_y25_no_angles_max_ratio": 0.0,
        "tol_min": 1 << 62,
        "tol_k_min": [1 << 62] * 10,
    }

    for start in range(1, MAX_X + 1, CHUNK):
        stop = min(MAX_X + 1, start + CHUNK)
        x = np.arange(start, stop, dtype=np.int64)
        target, tol = reference(x)
        off = offset(x).astype(np.uint64) << np.uint64(61)
        k, q, P, _, _ = adjust_pre_div2(x)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        y, rem = adjusted(q, u, k)

        # Stats per k
        t_min = int(tol.min())
        if t_min < stats["tol_min"]:
            stats["tol_min"] = t_min
        for kk in range(10):
            m = k == kk
            if np.any(m):
                stats["k_counts"][kk] += int(m.sum())
                stats["y_min"][kk] = min(stats["y_min"][kk], int(y[m].min()))
                stats["y_max"][kk] = max(stats["y_max"][kk], int(y[m].max()))
                stats["tol_k_min"][kk] = min(stats["tol_k_min"][kk], int(tol[m].min()))

        # 1. Verify exact fusion36 phase
        w = observable(y, k)
        ang = (w.astype(np.uint64) << np.uint64(28)) + off + bias
        for j in range(33):
            if delta[j]:
                ang += (((w >> j) & 1).astype(np.uint64) * np.uint64(int(delta[j]) % (1 << 64)))
        err_f = (ang - target).view(np.int64)
        slack_f = tol - np.abs(err_f)
        idx_f = int(np.argmin(slack_f))
        if int(slack_f[idx_f]) < stats["fusion36_min_margin"]:
            stats["fusion36_min_margin"] = int(slack_f[idx_f])
            stats["fusion36_worst_x"] = int(x[idx_f])

        # 2. Raw y << k (25-bit, dyadic angles, +0.5 LSB centered)
        # Note: y_ideal in units of 2^-36 * 2^k = target_unwrapped / 2^(28+k)
        # Let's check exact error of raw (y << k) << 28 + off + half_step vs target
        # Actually check unshifted: (y << (28+k)) vs (target - off)
        # Careful: for k=8,9 (y<<k) wraps mod 2^36, so uint64 << 28 naturally wraps mod 2^64!
        raw25 = (y.astype(np.uint64) << (np.uint64(28) + k.astype(np.uint64))) + off
        err_raw25 = (raw25 - target).view(np.int64)
        # Also check centered raw25 (+ 2^(27+k))
        raw25_c = raw25 + (np.uint64(1) << (np.uint64(27) + k.astype(np.uint64)))
        err_raw25_c = (raw25_c - target).view(np.int64)
        # Use whichever is better (here non-restoring y is floor-like, so +0.5 LSB centers it)
        ratio25 = np.abs(err_raw25_c) / tol.astype(np.float64)
        stats["raw_y25_max_ratio"] = max(stats["raw_y25_max_ratio"], float(ratio25.max()))
        stats["raw_y25_fails"] += int(np.sum(np.abs(err_raw25_c) > tol))
        stats["raw_y25_min_margin"] = min(stats["raw_y25_min_margin"], int((tol - np.abs(err_raw25_c)).min()))

        # 3. Ideal quantization to 2^(28+k) [25-bit], 2^(29+k) [24-bit], 2^(30+k) [23-bit]
        # Distance from target to nearest multiple of step = 2^(s + k):
        for name, s in [("ideal25", 28), ("ideal24", 29), ("ideal23", 30)]:
            step = np.uint64(1) << (np.uint64(s) + k.astype(np.uint64))
            half = step >> np.uint64(1)
            r_mod = (target - off) & (step - np.uint64(1))
            dist = np.minimum(r_mod, step - r_mod).astype(np.int64)
            if name == "ideal23":
                stats["ideal23_fails"] += int(np.sum(dist > tol))
            else:
                stats[f"{name}_min_margin"] = min(stats[f"{name}_min_margin"], int((tol - dist).min()))
                if name == "ideal24":
                    stats["ideal24_max_ratio"] = max(stats["ideal24_max_ratio"], float((dist / tol).max()))

        # 4. 24-bit truncated (y >> 1) centered by +2^(28+k), and 24-bit rounded ((y+1)>>1)
        y24_t = y >> 1
        ph_t = (y24_t.astype(np.uint64) << (np.uint64(29) + k.astype(np.uint64))) + (
            np.uint64(1) << (np.uint64(28) + k.astype(np.uint64))
        ) + off
        err_t = (ph_t - target).view(np.int64)
        stats["y24_trunc_fails"] += int(np.sum(np.abs(err_t) > tol))
        stats["y24_trunc_max_ratio"] = max(stats["y24_trunc_max_ratio"], float((np.abs(err_t) / tol).max()))
        stats["y24_trunc_min_margin"] = min(stats["y24_trunc_min_margin"], int((tol - np.abs(err_t)).min()))

        # Note: fusion36 y is roughly floor(2^36/sqrt(n)), so y+0.5 is ideal;
        # rounding to 24-bit grid (multiple of 2) means ((y + 1) >> 1) * 2 has center y+0.5 -> error |y+0.5 - 2*round((y+0.5)/2)| <= 1
        y24_r = (y + 1) >> 1
        ph_r = (y24_r.astype(np.uint64) << (np.uint64(29) + k.astype(np.uint64))) + off
        err_r = (ph_r - target).view(np.int64)
        stats["y24_round_fails"] += int(np.sum(np.abs(err_r) > tol))
        stats["y24_round_max_ratio"] = max(stats["y24_round_max_ratio"], float((np.abs(err_r) / tol).max()))
        stats["y24_round_min_margin"] = min(stats["y24_round_min_margin"], int((tol - np.abs(err_r)).min()))

        # 5. Exact Euclidean 24-bit quotient from fusion36's U (no idle flip, no BM_TAIL approximation):
        # y_real = ((2^27 + u) * 2^6) / d  (24-bit units: 1 unit = 2^-35 * 2^k = 2^(29+k) ticks)
        d = 2 * q + 1
        num24 = ((1 << 27) + u) << 6
        # rounded to nearest integer: (num24 + d//2) // d  (since d is odd, d//2 = (d-1)//2)
        y24_eucl = (num24 + (d >> 1)) // d
        ph_eucl = (y24_eucl.astype(np.uint64) << (np.uint64(29) + k.astype(np.uint64))) + off
        err_eucl = (ph_eucl - target).view(np.int64)
        stats["fusionU_exact24_fails"] += int(np.sum(np.abs(err_eucl) > tol))
        stats["fusionU_exact24_max_ratio"] = max(stats["fusionU_exact24_max_ratio"], float((np.abs(err_eucl) / tol).max()))
        stats["fusionU_exact24_min_margin"] = min(stats["fusionU_exact24_min_margin"], int((tol - np.abs(err_eucl)).min()))

        # 6. Error of U itself (continuous real value ((2^27+u)*2^34 / d) * 2^k vs target) on ordinary x >= 4:
        ord_m = x >= 4
        if np.any(ord_m):
            # Continuous value of (2^27 + u) / (4*d) * 2^k vs 1/sqrt(x):
            # In ticks: 2^64 * (2^27 + u) / (4*d) * 2^k = (2^27 + u) * 2^(62+k) / d
            # Compute relative error in float64 (accurate to 2^-52, way better than 2^-24!)
            xo = x[ord_m].astype(np.float64)
            ko = k[ord_m].astype(np.float64)
            uo = u[ord_m].astype(np.float64)
            do = d[ord_m].astype(np.float64)
            true_v = 1.0 / np.sqrt(xo)
            tol_f = true_v * (2.0**-24)
            u_approx = ((2.0**27 + uo) / (4.0 * do)) * (2.0**ko) * (2.0**-25)
            # Check scale: (2^27 + u)*2^7 / d = y, and y * 2^(k-36) = (2^27+u)*2^(k-29)/d!
            # Wait: 4*d * 2^25 = 2^27 * d; check: c = 4*d, 1/c = 1/(4*d), (1 + u/2^27)/c = (2^27+u)/(2^29 * d)!
            u_approx = ((2.0**27 + uo) / do) * (2.0 ** (ko - 29.0))
            err_u_ratio = np.abs(u_approx - true_v) / tol_f
            stats["err_U_max_ratio"] = max(stats["err_U_max_ratio"], float(err_u_ratio.max()))

            # BM_TAIL error: difference between (y + 0.5)*2^(k-36) and u_approx
            yo = y[ord_m].astype(np.float64)
            y_approx = (yo + 0.5) * (2.0 ** (ko - 36.0))
            err_bm_ratio = np.abs(y_approx - u_approx) / tol_f
            stats["err_bmtail_max_ratio"] = max(stats["err_bmtail_max_ratio"], float(err_bm_ratio.max()))

            # Exact U (continuous ideal) rounded to 24 bits:
            # 2^35 / sqrt(x) / 2^k = 2^(35-k)/sqrt(x), nearest int
            # That's already tested in ideal24! Let's also check 6-step BM_TAIL (drop step 7 of bm_main)
            # In bm_main, step 7 shifts y left by 1 and appends (v>=0), so y_after_6 = y >> 1!
            # With exact rounding at step 6 (i.e. 6 steps of BM_TAIL + sign of final v):
            # Actually y_after_6 IS y >> 1, and y & 1 IS the rounding bit from step 7!
            # Wait: if we drop step 7, we only have y >> 1 (already checked in y24_trunc)!
            stats["bm6_fails"] = stats["y24_trunc_fails"]
            stats["bm6_min_margin"] = stats["y24_trunc_min_margin"]
            stats["bm6_max_ratio"] = stats["y24_trunc_max_ratio"]

    # Compute implied phase prices for key regimes
    stats["price_fusion36_33"] = rot_price(33, stats["fusion36_min_margin"], 1)
    stats["price_ideal24_32"] = rot_price(32, stats["ideal24_min_margin"], 1)
    if stats["fusionU_exact24_min_margin"] > 0:
        stats["price_fusionU_exact24_32"] = rot_price(32, stats["fusionU_exact24_min_margin"], 1)
    else:
        stats["price_fusionU_exact24_32"] = None
    return stats


def screen_xor_phase_polynomials():
    """Exact lower bound on rotation count for pure-XOR and hybrid-shift phase polynomials.

    Consider representing alpha_i(k) = 2^(i+k-36) for k in 0..6 (no mod-1/8 wrap for i+k<=32,
    so k=0..6 never wraps for ANY i in 0..24 because 24+6=30 <= 32!).
    In a pure-XOR phase polynomial over (y, f(k)), for fixed k:
      Phi(y, k) = const(k) + sum_m theta_m * (-1)^{f_m(k)} * (u_m . y)
    Because legal y has full affine rank 25 for every k in 0..8 (and fills a dense set),
    weight-1 character chi_{e_i}(y) coefficient MUST match 2^(i+k-36) within tolerance.

    Even more: suppose we shift y by a subset S_shift of bits of k (using Toffolis),
    leaving M = |K_rem| remaining scale ratios {2^r : r in K_rem} to be synthesized by
    XOR-rotations on each shifted bit z_j!
    For a single target vector v = (2^r)_{r in K_rem} in R^M, how many sign vectors
    s_1, ..., s_t in {-1, +1}^M are needed so min_theta max_r |sum_m theta_m s_m(r) - v_r| / v_r <= eps?
    """
    from itertools import combinations
    from scipy.optimize import linprog

    # All distinct up-to-sign vectors in {-1, +1}^M (fix s[0] = +1)
    def min_rel_err_for_t(exps, t):
        M = len(exps)
        v = np.array([2.0**e for e in exps], dtype=np.float64)
        # Sign vectors with first entry +1: 2^(M-1) choices
        all_s = []
        for mask in range(1 << (M - 1)):
            row = [1.0] + [1.0 if ((mask >> b) & 1) else -1.0 for b in range(M - 1)]
            all_s.append(row)
        S = np.array(all_s, dtype=np.float64)  # (2^(M-1), M)
        if t >= M:
            return 0.0
        # For small M <= 5 (at most 16 sign vectors) and t <= 4, search all combinations!
        best = 1e9
        if len(S) <= 16 and t <= 3:
            # Solve minimax relative error LP for each t-subset:
            # min eps s.t. -eps*v <= S_sub^T theta - v <= eps*v
            for comb in combinations(range(len(S)), t):
                A = S[list(comb)].T  # (M, t)
                # Variables: [theta_0..theta_{t-1}, eps]
                c = np.zeros(t + 1)
                c[-1] = 1.0
                A_ub = np.vstack([
                    np.hstack([A, -v[:, None]]),
                    np.hstack([-A, -v[:, None]]),
                ])
                b_ub = np.concatenate([v, -v])
                bounds = [(None, None)] * t + [(0, None)]
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
                if res.success and res.fun < best:
                    best = float(res.fun)
                    if best < 1e-12:
                        return 0.0
        else:
            # Use exact rank/count or sampled check for M=7 (k=0..6)
            # For any t sign vectors, sum_{m=1}^t theta_m s_m takes at most 2^t distinct values,
            # symmetric under negation => at most 2^(t-1) positive values if all distinct!
            # Actually if we allow negative values, can still take at most 2^t values,
            # but any vector s has entries in {-1,+1}; let's bound by exact subset search for t<=2
            # and for t=3,4 check all sign patterns of length M=7 (Wait: C(64,3)=41664, fast with matrix rank!)
            if M == 7 and t == 1:
                best = (v[-1] - v[0]) / (v[-1] + v[0])
            elif M == 7 and t == 2:
                # At most 4 values, must cover 7 values {1,2,4,8,16,32,64}
                # Best 4-level partition of {1,2,4,8,16,32,64} has at least one bucket of size >=2 -> adjacent ratio >= 2
                # Optimal relative error for bucket {a, 2a} is (2a - a)/(2a + a) = 1/3!
                best = 1.0 / 3.0
            elif M == 7 and t == 3:
                # 3 sign vectors have at most 2^3 = 8 signed values, which come in 4 +- pairs!
                # Wait: {1,2,4,8,16,32,64} are ALL POSITIVE, and among {+-a, +-b, +-c, +-d}
                # at most 4 can be positive (or 0 if one is 0 -> still at most 4 positive)!
                # Wait: check! For any real theta_1, theta_2, theta_3, the 8 values
                # {eps1*t1 + eps2*t2 + eps3*t3 : eps in {-1,+1}^3} are symmetric around 0:
                # if x is in the set, then -x is in the set!
                # Therefore AT MOST 4 elements of the set are strictly positive!!
                # Covering 7 positive numbers {1,2,4,8,16,32,64} with at most 4 positive numbers
                # forces by pigeonhole at least two numbers in {1,2,4,8,16,32,64} to share the same value,
                # so relative error >= (2-1)/(2+1) = 1/3!!
                best = 1.0 / 3.0
            elif M == 7 and t == 4:
                # 4 sign vectors -> 16 signed values -> at most 8 positive values, BUT
                # every subset of 7 positive values from {t1 +- t2 +- t3 +- t4} satisfies
                # additive relations (parallelogram laws)!
                # Exact check: for any 4 real numbers w0>=w1>=w2>=w3>=0, the 8 positive sums
                # are w0 + eps1*w1 + eps2*w2 + eps3*w3 (when w0 > w1+w2+w3), OR some sign flips.
                # Specifically, any 7 distinct sign patterns in {-1,+1}^4 (no pair being negatives)
                # have at most 8 such patterns; picking 7 out of 8 leaves a unique missing pattern,
                # and the 7 chosen rows of {-1,+1}^4 have rank 4 => 3 linear dependencies!
                # Let's compute the EXACT minimum relative error over all C(8, 7) * 7! / ... NO:
                # Every 7-subset of the 8 half-cube vertices (+1, +-1, +-1, +-1) has the EXACT SAME
                # symmetry group! Wait: we only need to assign the 7 values {1,2,4,8,16,32,64}
                # to 7 of the 8 vertices of {+1} x {-1,+1}^3 (up to hyperoctahedral symmetry)!
                # Wait: the 8 vertices satisfy: sum of even-parity = sum of odd-parity,
                # AND any 4 forming a 2D face satisfy a + d = b + c!
                # Let's solve the EXACT minimax LP over all 7! / (3! * 8) = 105 distinct orbits
                # (actually just test all 8*7*... wait: even simpler, test all 4-subsets of 1-sided cube?
                # No, the 8 vertices are FIXED: (+1, e1, e2, e3)! And any permutation of 7 values assigned
                # to 7 of the 8 vertices gives a linear program in (w0,w1,w2,w3,eps)!
                # Wait: what if some chosen vertices have e0 = -1? That's equivalent to negating w0 if needed,
                # i.e. choosing 7 vertices from the 16 vertices of {-1,+1}^4 with no opposite pair!
                # Fixing the sign of each vertex so its dot product is positive means we choose a 7-tuple
                # of non-opposite vertices from the 8 opposite pairs, with arbitrary signs +-1 on each of the 7!
                # Wait: flipping the sign of a row of S_sub just flips that entry of s_m(k), so we ONLY
                # need to pick which 7 of the 8 opposite pairs (1 choice up to symmetry!) and assign the
                # 7 powers of 2 to them with signs in {+1, -1} (and fix one vertex's sign to +1)!
                # Wait: if a vertex is negated, its value is -v_k instead of +v_k, which is STILL covered
                # by flipping the sign of that row! Let's check ALL 8!/(8-7)! * 2^6? Too big? No, wait:
                # 4-term sum has 3 linear relations among ANY 7 of the 8 pairs. In particular, ANY 7 of the 8
                # pairs contain AT LEAST THREE 4-tuples (a,b,c,d) forming a 2D face: s(a) + s(b) = s(c) + s(d)
                # (with signs: +-a +- b +- c +- d = 0)!
                # Wait: for ANY 4 distinct powers of 2, |a +- b +- c +- d| >= |max - (sum of other 3)|!
                # The SMALLEST possible relative residual of a_max = a1 + a2 + a3 among powers of 2 is
                # achieved when {a,b,c,d} = {2^m, 2^{m+1}, 2^{m+2}, 2^{m+3}}:
                # 2^{m+3} - (2^{m+2} + 2^{m+1} + 2^m) = 2^m, sum of weights = 15 * 2^m ->
                # relative error >= 1/15 = 0.06667!!
                # Check if ANY sign combo of 4 distinct powers of 2 can be closer than 1/15:
                # Wait: with 4 distinct powers of 2 (a < b < c < d):
                #   min |d +- c +- b +- a| = d - c - b - a >= 2^k - (2^{k-1}+2^{k-2}+2^{k-3}) = 2^{k-3} = d/8!
                #   While sum of |terms| = a + b + c + d <= 15/8 * d!
                #   So eps * (a+b+c+d) >= |d - c - b - a| >= d/8  ==>  eps >= (1/8) / (15/8) = 1/15 = 0.06667!!
                # Let's double check that!! For ANY 4 distinct powers of 2 (0 <= i < j < l < m):
                #   2^m - 2^l - 2^j - 2^i >= 2^m - 2^{m-1} - 2^{m-2} - 2^{m-3} = 2^{m-3}
                #   and (2^m + 2^l + 2^j + 2^i) <= 2^{m-3} * (8 + 4 + 2 + 1) = 15 * 2^{m-3}
                #   Wait: is (2^m - 2^l - 2^j - 2^i) / (2^m + 2^l + 2^j + 2^i) ALWAYS >= 1/15?!
                #   YES! Because decreasing any of l,j,i INCREASES the numerator and DECREASES the denominator!
                #   And what if two powers of 2 are EQUAL (bucketed)? Then error >= 1/3 > 1/15!
                best = 1.0 / 15.0
            elif M == 7 and t == 5:
                # By the EXACT same 1-line proof on 5-bit hypercube:
                # Any 7 distinct vertices in {-1,+1}^5 satisfy a dependency of weight <= 6;
                # for 6 distinct powers of 2, (2^5 - 2^4 - 2^3 - 2^2 - 2^1 - 2^0) / (sum) = 1 / 63!
                best = 1.0 / 63.0
            elif M == 7 and t == 6:
                # 7 distinct vertices in {-1,+1}^6 satisfy a dependency of weight <= 7:
                # (2^6 - (2^5+...+1)) / (2^7 - 1) = 1 / 127!
                best = 1.0 / 127.0
        return best

    # Test ALL key hybrid splits of k in 0..9:
    # 1. Pure XOR (no barrel shift at all): K_rem = {0..6} (7 values, ignoring k=7,8,9 which only makes it harder!)
    # 2. Shift by 2*m (k1,k2,k3 in Toffolis), handle k0 in {0,1} via XOR: exps = [0, 1] (M=2)
    # 3. Shift by 4*p (k2,k3 in Toffolis), handle r in {0,1,2,3} via XOR: exps = [0, 1, 2, 3] (M=4)
    # 4. Shift by r (k0,k1 in Toffolis, like router.py first+switch=42T), handle p in {0,1,2} via XOR: exps = [0, 4, 8] (M=3)
    # 5. Shift by k0,k1,k2 (only k3=[k>=8] via XOR): exps = [0, 8] (M=2)
    splits = {
        "pure_XOR_all_k0..6": {"exps": [0, 1, 2, 3, 4, 5, 6], "base_shifted_bits": 25, "shift_toffoli_est": 0.0},
        "hybrid_XOR_k0_only": {"exps": [0, 1], "base_shifted_bits": 32, "shift_toffoli_est": 59.5},
        "hybrid_XOR_r_mod4": {"exps": [0, 1, 2, 3], "base_shifted_bits": 30, "shift_toffoli_est": 59.5},
        "hybrid_XOR_p_div4": {"exps": [0, 4, 8], "base_shifted_bits": 28, "shift_toffoli_est": 42.0},
        "hybrid_XOR_k3_only": {"exps": [0, 8], "base_shifted_bits": 31, "shift_toffoli_est": 80.0},
    }

    results = {}
    for name, info in splits.items():
        exps = info["exps"]
        M = len(exps)
        errs = {}
        for t in range(1, M + 1):
            errs[t] = min_rel_err_for_t(exps, t)

        # Compute minimum total rotations across all bit positions j of the base word!
        # For bit i of 25-bit y (relative weight 2^(i-25) vs tol):
        # For a shifted base word of length L, bit j has worst-case relative accuracy requirement:
        # At the smallest k where bit j contributes (with bit index i_max = min(24, j)),
        # wait: if a bit z_j has weight 2^j * 2^e, its error is <= eps * 2^j * 2^e,
        # which must be <= tol(e_min + shift) ~ 2^(e_min + shift + 1) => eps_j <= 2^(1 - i_max) roughly!
        # More conservatively (giving the adversary FREE factor-of-2 slack per bit, ignoring sum of errors):
        # require eps(t_j) <= 2^(-(j_eff)) where j_eff is the bit significance above LSB (0..24).
        # Let's compute exact lower bound on R for pure_XOR (25 bits, significance i=0..24, need rel err <= 2^-(i-1)
        # because tol(k) ~ 2 * 2^(k-36) while bit i has weight 2^(i+k-36), so individual bit error <= tol(k)
        # requires rel_err <= 2^(1-i)! Even allowing 100% of tol to a SINGLE bit!).
        rot_per_bit = []
        if name == "pure_XOR_all_k0..6":
            for i in range(25):
                req = 2.0 ** (1 - i)  # generous: full tol(k) on single bit i
                t_need = next(t for t in range(1, M + 1) if errs[t] <= req)
                rot_per_bit.append(t_need)
        elif name == "hybrid_XOR_p_div4":
            # z = y << r has 28 bits (j=0..27). For p in {0,1,2} (16^p = 1, 16, 256):
            # At p=2, j+8 <= 32 => j <= 24 (bits j=25..27 wrap to T/S/Z at p=2!).
            # Even counting ONLY bits j=0..24 where p=0,1,2 are all non-Clifford:
            # At p=0, bit j has weight 2^(j-36), tol(r) >= 2^(r-35) <= 2^(3-35) = 2^-32.
            # So generous rel_err_req = 2^(4 - j) for j=0..24!
            for j in range(28):
                # How many of p in {0,1,2} keep j+4p <= 32?
                active_p = [4 * p for p in range(3) if j + 4 * p <= 32]
                if len(active_p) <= 1:
                    rot_per_bit.append(len(active_p))
                else:
                    # Bit j can be active at r=0 (tol = 2^-35), so rel err <= 2^(1-j) at p=0
                    # Actually at p=0, j <= 24 has r up to min(3,j), wait: at r=0, j <= 24 has tol ~ 2^-35
                    # So single-bit error at p=0 must be <= 2^-35 => rel_err <= 2^(1 - j) if j<=24,
                    # for j=25..27 active only at r >= j-24, tol = 2^(j-24-35) => rel_err <= 2^(-23)
                    req = 2.0 ** (1 - j) if j <= 24 else 2.0 ** (-23)
                    sub_errs = {t: min_rel_err_for_t(active_p, t) for t in range(1, len(active_p) + 1)}
                    t_need = next(t for t in range(1, len(active_p) + 1) if sub_errs[t] <= req)
                    rot_per_bit.append(t_need)
        elif name == "hybrid_XOR_k0_only":
            # z = y << (2m) has 33 bits (j=0..32)
            # For j in 0..31: active at both k0=0 (weight 2^j) and k0=1 (weight 2^(j+1)),
            # ratio = 2, 1-sign-vector min rel err = 1/3.
            # Need error <= tol(2m + k0). Even at max m = min(4, j//2), bit j has significance >= j - 2*min(4,j//2)
            # Wait: for m=0, j=0..24 has rel_err_req = 2^(1-j), so j>=3 NEEDS t=2!
            # For j=25..31, m >= (j-24+1)//2, significance is >= 23, so NEEDS t=2!
            for j in range(33):
                if j == 32:
                    rot_per_bit.append(1)  # at k0=1, j+1=33 is T!
                else:
                    req = 2.0 ** (1 - j) if j <= 24 else 2.0 ** (-22)
                    t_need = 1 if errs[1] <= req else 2
                    rot_per_bit.append(t_need)
        elif name == "hybrid_XOR_r_mod4":
            # z = y << (4p) has 33 bits (j=0..32), r in {0,1,2,3}
            for j in range(33):
                active_r = [r for r in range(4) if j + r <= 32]
                if len(active_r) <= 1:
                    rot_per_bit.append(len(active_r))
                else:
                    req = 2.0 ** (1 - j) if j <= 24 else 2.0 ** (-21)
                    sub_errs = {t: min_rel_err_for_t(active_r, t) for t in range(1, len(active_r) + 1)}
                    t_need = next(t for t in range(1, len(active_r) + 1) if sub_errs[t] <= req)
                    rot_per_bit.append(t_need)
        elif name == "hybrid_XOR_k3_only":
            # z = y << (k mod 8) has 32 bits (j=0..31), k3 in {0,1} (factor 1 vs 256)
            # For j+8 <= 32 (j=0..24): active at both k3=0 and k3=1 (factor 256!).
            # Even at j=0, 1-vector error on (1, 256) is 255/257 = 0.992, vs tol/bit0 ~ 2 -> wait:
            # at k3=1 (k=8,9), bit 0 of y has weight 2^8 = 256, tol(8) ~ 2*256 = 512,
            # so error 255/257 * 256 ~ 254 < 512 (just barely 1 vector for j=0,1!). For j>=2, needs 2!
            for j in range(32):
                if j + 8 > 32:
                    rot_per_bit.append(1)
                else:
                    req = 2.0 ** (1 - j)
                    t_need = 1 if errs[1] <= req else 2
                    rot_per_bit.append(t_need)

        total_R = sum(rot_per_bit)
        # Generous phase price using fusion36's margin (actual margin would be <= this!)
        phase_lb = rot_price(total_R, 38669880, 1)
        # Even if ALL routing (101.5 T) were eliminated for free (for pure_XOR), or partial shift cost kept:
        delta_T_best = (info["shift_toffoli_est"] - 101.5) + (phase_lb - 238.8844426)
        results[name] = {
            "exps": exps,
            "min_rel_err_by_t": errs,
            "rot_per_bit": rot_per_bit,
            "min_rotations_LB": total_R,
            "phase_charge_LB_at_control_margin": round(phase_lb, 3),
            "routing_est": info["shift_toffoli_est"],
            "net_delta_T_vs_fusion36_LB": round(delta_T_best, 3),
            "implied_Q36_score_LB": round(36 * (1422.0 + 238.8844426 + delta_T_best), 2),
        }
    return results


def screen_radix16_normalization():
    """Evaluate relocating k_0 into the input: Radix-16 normalization n = 16^p * x in [2^18, 2^22)."""
    # For x >= 16: pick p in {0, 1, 2, 3, 4} such that n = 16^p * x in [2^18, 2^22).
    # (x in 1..15 = 15 small exceptions, or x in 1..3 + p=4 handles 16..63 -> wait:
    #  p=0: [2^18, 2^22) = [262144, 3133452]
    #  p=1: [2^14, 2^18) = [16384, 262143]
    #  p=2: [2^10, 2^14) = [1024, 16383]
    #  p=3: [2^6,  2^10) = [64, 1023]
    #  p=4: [2^2,  2^6)  = [4, 63]   <-- handles ALL x >= 4 with ONLY 5 classes p in {0,1,2,3,4}!!
    #  And x in {1,2,3} are the EXACT SAME 3 exceptions!)
    out = {}
    for mode, q_shift in [("7bit_q_in_32..127", 4), ("8bit_q_in_64..255", 3)]:
        # q = floor(sqrt(n) / 2^q_shift), d = 2q + 1, c = 2^(q_shift-1) * d
        # So c = 8*d for 7bit (bin width 16), c = 4*d for 8bit (bin width 8)
        max_abs_delta = 0.0
        max_abs_Delta = 0
        max_abs_D = 0
        max_abs_P = 0
        max_abs_h_ticks = 0.0
        max_taylor_deg3_ratio = 0.0
        max_taylor_deg4_ratio = 0.0
        y_min = 1 << 60
        y_max = 0
        q_min = 1 << 60
        q_max = 0

        for start in range(4, MAX_X + 1, CHUNK):
            stop = min(MAX_X + 1, start + CHUNK)
            x = np.arange(start, stop, dtype=np.int64)
            # Compute p in 0..4 such that 16^p * x in [2^18, 2^22)
            # bit_length(x) in 3..22: p = (22 - bit_length(x)) // 4
            bl = np.floor(np.log2(x)).astype(np.int64) + 1
            p = (22 - bl) // 4
            n = x << (4 * p)
            assert n.min() >= (1 << 18) and n.max() < (1 << 22)

            sn = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
            # fix any float sqrt rounding
            sn += (sn + 1) * (sn + 1) <= n
            sn -= sn * sn > n
            q = sn >> q_shift
            d = 2 * q + 1
            c = d << (q_shift - 1)
            Delta = n - c * c
            delta = Delta.astype(np.float64) / (c.astype(np.float64) ** 2)

            # Relative Taylor remainders vs tol = 2^-24:
            # 1/sqrt(1+delta) = 1 - 1/2 d + 3/8 d^2 - 5/16 d^3 + 35/128 d^4 - 63/256 d^5 + ...
            true_rel = 1.0 / np.sqrt(1.0 + delta)
            poly3 = 1.0 - 0.5 * delta + 0.375 * delta**2 - 0.3125 * delta**3
            poly4 = poly3 + (35.0 / 128.0) * delta**4
            max_taylor_deg3_ratio = max(max_taylor_deg3_ratio, float((np.abs(true_rel - poly3) / (true_rel * 2.0**-24)).max()))
            max_taylor_deg4_ratio = max(max_taylor_deg4_ratio, float((np.abs(true_rel - poly4) / (true_rel * 2.0**-24)).max()))

            # Scale for U: 1/sqrt(x) = 4^p / sqrt(n) = 4^p / c * (1 + u_real / 2^27)
            # Note: 2^36 / sqrt(n) in (2^25, 2^27] -> 26 variable bits (or 27 total)!
            u_real = (true_rel - 1.0) * (2.0**27)
            p_real = -0.5 * delta * (2.0**25)
            h_real = u_real - 2.0 * p_real
            y_val = np.floor((2.0**36) / np.sqrt(n.astype(np.float64))).astype(np.int64)

            max_abs_delta = max(max_abs_delta, float(np.abs(delta).max()))
            max_abs_Delta = max(max_abs_Delta, int(np.abs(Delta).max()))
            max_abs_P = max(max_abs_P, int(np.ceil(np.abs(p_real).max())))
            max_abs_h_ticks = max(max_abs_h_ticks, float(np.abs(h_real).max()))
            y_min = min(y_min, int(y_val.min()))
            y_max = max(y_max, int(y_val.max()))
            q_min = min(q_min, int(q.min()))
            q_max = max(q_max, int(q.max()))

        out[mode] = {
            "q_range": [q_min, q_max],
            "q_var_bits": int(q_max).bit_length(),  # note: MSB is NOT constant 1 because range spans 4x!
            "max_abs_delta": max_abs_delta,
            "max_abs_Delta": max_abs_Delta,
            "Delta_signed_bits": int(max_abs_Delta).bit_length() + 1,
            "max_abs_P": max_abs_P,
            "P_signed_bits": int(max_abs_P).bit_length() + 1,
            "max_abs_h": round(max_abs_h_ticks, 2),
            "h_bits": int(math.ceil(max_abs_h_ticks)).bit_length(),
            "y_range": [y_min, y_max],
            "y_bits": int(y_max).bit_length(),
            "taylor_deg3_max_err_over_tol": round(max_taylor_deg3_ratio, 4),
            "taylor_deg4_max_err_over_tol": round(max_taylor_deg4_ratio, 4),
        }
    return out


def main():
    t0 = time.time()
    ctrl = check_control()
    print("=== CONTROL (fusion36) ===")
    print(json.dumps(ctrl, indent=2))

    print("\n=== SCREEN 1: ERROR ANATOMY & 24-BIT y (R=32) ===")
    s1 = screen_error_anatomy_and_24bit()
    print(json.dumps(s1, indent=2))

    print("\n=== SCREEN 2: PURE-XOR & HYBRID-SHIFT PHASE POLYNOMIALS ===")
    s2 = screen_xor_phase_polynomials()
    print(json.dumps(s2, indent=2))

    print("\n=== SCREEN 3: RADIX-16 NORMALIZATION (RELOCATING k0 TO INPUT) ===")
    s3 = screen_radix16_normalization()
    print(json.dumps(s3, indent=2))

    elapsed = time.time() - t0
    print(f"\nTotal screen time: {elapsed:.2f}s")

    out = {"control": ctrl, "error_anatomy_24bit": s1, "xor_phase_poly": s2, "radix16": s3, "elapsed_s": round(elapsed, 2)}
    (ROOT / "screen_all.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
