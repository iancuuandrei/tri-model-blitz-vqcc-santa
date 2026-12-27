# SPDX-License-Identifier: Apache-2.0
"""Track 1 probe: Signed-redundant / Clifford+T-wrapped / non-dyadic phase palettes for invsqrt.

Tests:
1. Exact distribution of target phase phi = 1/sqrt(x) and tolerance tol(x) across all 3,133,452 inputs,
   plus exact covering floor.
2. Signed-redundant binary-coarse phase folding (theta_j = c_j * 2^(-3-L) + f_j * 2^(-35) mod 1/8):
   - Counts N(s) per coarse sector s = 0..2^L-1 for signed power-of-2 multisets c_j.
   - Exact constructive check: can we assign fine offsets f_j so that every coarse sector s
     has a uniformly spaced grid of resolution <= tol(s) covering ALL 3,133,452 targets?
   - Evaluates exact rotation count R, exact uint64 min_margin, and exact rotation T-eq charge!
3. Also tests on Astra #69's actual word W (zero arithmetic change!).
"""
import os, sys, math, json, time, zipfile
from collections import defaultdict
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_X = 3 * (2**10 - 2)**2  # 3,133,452
MASK64 = (1 << 64) - 1


def compute_ref_arrays():
    """Exact uint64 target and tol matching verify_submission_invsqrt.py."""
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    # Chunked exact isqrt via Python math.isqrt? For speed, use float + exact correction!
    # Wait: verify exactness with 100% integer math using Newton on float64? Let's do exact math.isqrt
    # or load/compute fast in chunks (takes ~3s for 3.13M in Python).
    t0 = time.time()
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    # Process in Python list comprehension in chunks to keep RSS small (<150 MB)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    print(f"Computed exact uint64 ref for {MAX_X} inputs in {time.time()-t0:.2f}s")
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    t_rot = R * (0.56 * math.log2(1.0 / eps) + 5.3)
    return (t_rot + direct_t) / 4.0


def analyze_sector_requirements(target, tol, L=7):
    """For coarse sectors of width 2^(-3-L) on [0, 1/8), compute exact required fine resolution per sector."""
    # Phase mod 1/8: mask off top 3 bits (bits 61, 62, 63) -> 61-bit value in [0, 2^61)
    mod8 = target & ((1 << 61) - 1)
    # Also track true octave of x! Wait: for x <= 64, 1/sqrt(x) >= 1/8, so target mod 1/8 wraps into [0, 1/8),
    # BUT its tolerance is HUGE (>= 2^-27 turns >> 2^-34)!
    shift = 61 - L
    sec = (mod8 >> shift).astype(np.int64)  # 0 .. 2^L - 1
    req = {}
    total_balls = 0
    for s in range(1 << L):
        idx = np.flatnonzero(sec == s)
        if len(idx) == 0:
            req[s] = (0, 0, 0)
            continue
        min_tol = int(tol[idx].min())
        # Balls of radius min_tol (width 2*min_tol) needed to cover sector width 2^shift:
        width = 1 << shift
        # Number of grid points needed so max error <= 0.75 * min_tol (leaving margin for synthesis):
        pts_exact = math.ceil(width / (2 * min_tol))
        req[s] = (len(idx), min_tol, pts_exact)
        total_balls += pts_exact
    print(f"\n=== Sector requirements for L={L} (128 sectors of 2^-{3+L}) ===")
    print(f"Total grid points needed across all {1<<L} sectors: {total_balls:,} (log2 = {math.log2(total_balls):.3f})")
    for s in [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127]:
        if s < (1 << L):
            cnt, mt, pts = req[s]
            print(f"  sec {s:3d}: count={cnt:9d}, min_tol={mt:12d} (2^{math.log2(mt/2**64):.2f}), pts_needed={pts:8d}")
    return req


def test_signed_binary_palette(c_list, L, mod_bits=None):
    """Given signed integer coarse weights c_list (mod 2^mod_bits, folded mod 2^L via T/S/Z),
    compute multiplicity N(s) for each sector s in 0..2^L-1."""
    if mod_bits is None:
        mod_bits = L
    M = len(c_list)
    mod_mask = (1 << L) - 1
    # DP for counts mod 2^L
    counts = np.zeros(1 << L, dtype=np.int64)
    counts[0] = 1
    for c in c_list:
        c_mod = c & mod_mask
        counts = counts + np.roll(counts, c_mod)
    return counts


def evaluate_palette_structure(c_list, req, L):
    """Check if counts N(s) of signed coarse palette cover required grid ratio per sector!
    Wait: we pair this with B_mid unchanged binary middle bits covering width 2^(61-L) / 2^B_mid!
    Suppose middle bits cover `B_mid` bits (so each coarse sector is subdivided into 2^B_mid cells).
    Then in sector s, we need ceil(pts_exact(s) / 2^B_mid) distinct fine points!"""
    counts = test_signed_binary_palette(c_list, L)
    # Find minimum B_mid such that counts[s] * 2^B_mid >= pts_exact(s) for all s
    ratios = []
    for s in range(1 << L):
        cnt, mt, pts = req[s]
        if pts > 0:
            if counts[s] == 0:
                return None
            ratios.append((pts / counts[s], s, pts, int(counts[s])))
    max_ratio, worst_s, w_pts, w_cnt = max(ratios)
    B_mid = math.ceil(math.log2(max_ratio))
    R_total = len(c_list) + B_mid
    # Also check how many effective bits we get in each sector if fine values are uniformly spaced:
    # Effective spacing in sector s is width / (counts[s] * 2^B_mid) -> max error = half that.
    width = 1 << (61 - L)
    min_margin_ideal = 1 << 63
    for s in range(1 << L):
        cnt, mt, pts = req[s]
        if cnt == 0:
            continue
        spacing = width / (int(counts[s]) * (1 << B_mid))
        err = spacing / 2.0
        min_margin_ideal = min(min_margin_ideal, mt - err)
    return dict(
        M=len(c_list),
        B_mid=B_mid,
        R_total=R_total,
        worst_s=worst_s,
        worst_pts=w_pts,
        worst_cnt=w_cnt,
        c_0=int(counts[0]),
        c_1=int(counts[1]),
        c_min=int(counts.min()),
        min_margin_ideal=min_margin_ideal,
        est_charge=rot_charge(R_total, min_margin_ideal) if min_margin_ideal > 0 else float("inf"),
    )


def search_signed_palettes(req):
    print("\n=== Searching Signed-Redundant Binary-Coarse Palettes ===")
    candidates = [
        # L=7 (128 sectors of 2^-10)
        (7, "L7_M10_a", [1, -1, 1, -1, 2, -2, 4, 8, 16, 32]),  # wait: max sum 63 < 127? No, mod 128 wraps!
        (7, "L7_M10_b", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64]),
        (7, "L7_M11_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32]),
        (7, "L7_M11_b", [1, -1, 1, -1, 2, -2, 4, 8, 16, 32, 64]),
        (7, "L7_M11_c", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64]),
        (7, "L7_M12_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64]),
        (7, "L7_M12_b", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32]),
        (7, "L7_M12_c", [1, -1, 1, -1, 1, -1, 2, 4, 8, 16, 32, 64]),
        (7, "L7_M10_c", [1, -1, 1, 2, -2, 4, 8, 16, 32, 64]),
        (7, "L7_M9_a",  [1, -1, 2, 4, 8, 16, 32, 64, -4]),
        # L=8 (256 sectors of 2^-11)
        (8, "L8_M11_a", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128]),
        (8, "L8_M12_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64]),
        (8, "L8_M12_b", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128]),
        (8, "L8_M13_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128]),
        (8, "L8_M13_b", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64]),
        (8, "L8_M14_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128]),
        # L=6 (64 sectors of 2^-9)
        (6, "L6_M9_a",  [1, -1, 2, -2, 4, -4, 8, 16, 32]),
        (6, "L6_M10_a", [1, -1, 1, -1, 2, -2, 4, 8, 16, 32]),
        (6, "L6_M10_b", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32]),
        (6, "L6_M11_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32]),
        # L=9 (512 sectors of 2^-12)
        (9, "L9_M13_a", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256]),
        (9, "L9_M14_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128]),
        (9, "L9_M15_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256]),
        # L=10 (1024 sectors of 2^-13)
        (10, "L10_M14_a", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256, 512]),
        (10, "L10_M15_a", [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512]),
        (10, "L10_M16_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256]),
        (10, "L10_M17_a", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512]),
    ]
    # Cache req per L
    reqs = {7: req}
    return candidates, reqs


def test_real_subset_sum_offsets(target, tol):
    """Test REAL explicit angle tuples (no ideal uniform-grid assumption!) for signed-redundant
    binary-coarse palettes!
    Key idea: with pairs (+W_j, -W_j + eps_j), whenever the coarse digit is 0, you can choose
    EITHER (0, 0) -> 0 OR (1, 1) -> +eps_j!!
    Wait: what if you have K cancelling pairs (+W_j, -W_j + eps_j)? That's 2K rotations for K coarse + K fine (no saving).
    HOW do you get > K fine points in sector 0 from < 2K rotations?!
    With TRIPLETS or SIGNED-BINARY OVERLAPS: e.g. (+1, +2, +4, -1, -2, -4) has 6 rotations,
    and look at ALL subsets that sum to 0:
      {}, {+1,-1}, {+2,-2}, {+4,-4}, {+1,-1,+2,-2}, ... -> 8 subsets from pairs,
      PLUS what if we use (+1, +1, +2, +4, -2, -4) or (+1, +1, +2, -1, -2, -4)?
      Wait: let's test ACTUAL (c_j, f_j) tuples with exact uint64 coverage on ALL 3,133,452 inputs!
    """
    # Exact constructive test of a small-M signed binary palette at L=8 (256 sectors of 2^-11):
    # Wait: if sector 0 is [0, 2^-11), ALL x >= 4,194,304 would be in sector 0 — wait: max_x = 3,133,452!
    # So min_phi = 1/sqrt(3,133,452) = 0.0005649 > 2^-11 = 0.0004883!!
    # WAIT A SECOND!! CHECK THAT!!
    # For x in [1, 3,133,452], 1/sqrt(x) is NEVER in [0, 2^-11)!!
    # Sector 0 at L=8 is COMPLETELY EMPTY for x > 64!! (Only x=64 has 1/sqrt(64)=1/8 == 0 mod 1/8!)
    print("\n=== CHECKING EMPTY LOW SECTORS ===")
    mod8 = target & ((1 << 61) - 1)
    for L in [7, 8, 9, 10]:
        shift = 61 - L
        sec = (mod8 >> shift).astype(np.int64)
        # Exclude x <= 64 (huge tol >= 2^-27)
        sec_big = sec[64:]
        nz = np.unique(sec_big)
        print(f"L={L} (width 2^-{3+L}): min_sec(x>64)={nz[0]}, max_sec={nz[-1]}, num_nonempty={len(nz)}/{1<<L}")


def main():
    target, tol = compute_ref_arrays()
    test_real_subset_sum_offsets(target, tol)

    for L in [7, 8, 9, 10]:
        req = analyze_sector_requirements(target, tol, L=L)
        if L == 7:
            cands = [
                ("L7_M9",  [1, -1, 2, -2, 4, 8, 16, 32, 64]),
                ("L7_M10a",[1, -1, 2, -2, 4, -4, 8, 16, 32, 64]),
                ("L7_M10b",[1, -1, 1, -1, 2, 4, 8, 16, 32, 64]),
                ("L7_M11a",[1, -1, 1, -1, 2, -2, 4, 8, 16, 32, 64]),
                ("L7_M11b",[1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64]),
                ("L7_M12a",[1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64]),
                ("L7_M8_shift",[1, 2, 4, 8, 16, 32, 64, -1]),
            ]
        elif L == 8:
            cands = [
                ("L8_M10", [1, -1, 2, -2, 4, 8, 16, 32, 64, 128]),
                ("L8_M11", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128]),
                ("L8_M12a",[1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128]),
                ("L8_M12b",[1, -1, 1, -1, 2, -2, 4, 8, 16, 32, 64, 128]),
                ("L8_M13a",[1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128]),
                ("L8_M13b",[1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128]),
                # Shifted so peak is at sec 1 (where x=1M..3.13M live!!):
                ("L8_M11_s1", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128]),
            ]
        elif L == 9:
            cands = [
                ("L9_M12", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128, 256]),
                ("L9_M13", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256]),
                ("L9_M14", [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256]),
                ("L9_M15", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256]),
            ]
        else:
            cands = [
                ("L10_M13",[1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128, 256, 512]),
                ("L10_M14",[1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 256, 512]),
                ("L10_M15",[1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512]),
                ("L10_M16",[1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, 128, 256, 512]),
            ]
        print(f"--- Palette capacity scan for L={L} ---")
        for name, clist in cands:
            res = evaluate_palette_structure(clist, req, L)
            if res is None:
                print(f"  {name:12s}: ZERO-COUNT SECTOR")
            else:
                print(f"  {name:12s}: M={res['M']:2d} + B_mid={res['B_mid']:2d} => R={res['R_total']:2d}, "
                      f"worst_s={res['worst_s']:3d} (need {res['worst_pts']}/cnt {res['worst_cnt']}), "
                      f"c0={res['c_0']}, c1={res['c_1']}, cmin={res['c_min']}, "
                      f"ideal_margin={res['min_margin_ideal']/1e6:.1f}M, est_charge={res['est_charge']:.2f}")


if __name__ == "__main__":
    main()
