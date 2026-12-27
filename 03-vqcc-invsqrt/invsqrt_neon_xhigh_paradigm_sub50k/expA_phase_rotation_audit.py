"""
Hypothesis A: Complete Mathematical & Verifier Audit of the Phase / Rotation Wall
for Google Quantum VQCC invsqrt (n_p = 10, x in 1..3,133,452, rel tol = 2^-24).

Computes exact 64-bit verifier reference arrays (cached to ref_exact.npz),
checks all legal Z_POW / Z_POW_IF / T-grid / Clifford-hierarchy rules,
proves exact positional & non-dyadic covering bounds, and solves exact
full-domain (3,133,452-input) HiGHS minimax LPs.
"""

import json
import math
import os
import time
import numpy as np
from scipy.optimize import linprog

OUT_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_paradigm_sub50k"
CACHE_PATH = os.path.join(OUT_DIR, "ref_exact.npz")

MAX_X = 3 * (2**10 - 2) ** 2  # 3,133,452
MASK64 = (1 << 64) - 1
TWO64 = float(1 << 64)


def load_or_build_reference():
    if os.path.exists(CACHE_PATH):
        d = np.load(CACHE_PATH)
        return d["xs"], d["target"], d["tol"]
    t0 = time.time()
    print(f"Building exact 64-bit verifier reference for x=1..{MAX_X:,}...")
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    num = 1 << 130
    shift = 25
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    isqrt = math.isqrt
    # Process in chunks for low RAM
    chunk = 200_000
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [min(r >> shift, 1 << 63) for r in rs]
    np.savez(CACHE_PATH, xs=xs, target=target, tol=tol)
    print(f"Built & cached reference in {time.time() - t0:.2f}s.")
    return xs, target, tol


def rot_cost_tofeq(n_rot: int, margin_units: float, t_base: float = 0.0) -> float:
    """Exact verifier formula from verify_submission_invsqrt.py."""
    if n_rot == 0:
        return t_base / 4.0
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * (margin_units / TWO64) / n_rot
    t_per_rot = 0.56 * math.log2(1.0 / eps) + 5.3
    return (t_base + n_rot * t_per_rot) / 4.0


def solve_full_domain_lp(bits_fn, target: np.ndarray, tol: np.ndarray, n_vars: int,
                         init_angles_units: np.ndarray, name: str, max_iters: int = 25):
    """
    Exact cutting-plane HiGHS minimax LP over all 3,133,452 inputs:
      maximize M
      subject to:  -tol_x + M <= (target_x - sum_j bits_{x,j} * a_j) mod 2^64 <= tol_x - M
    We linearize around init_angles_units (so deltas d_j = a_j - init_j are small, no wrap changes).
    """
    # Compute initial signed error in units of 2^-64 turns
    # bits_fn(idx) returns (len(idx), n_vars) float64 or uint8 array
    N = len(target)
    # Full evaluation of nominal error
    nom_phase = np.zeros(N, dtype=np.uint64)
    init_u64 = init_angles_units.astype(np.uint64)
    chunk = 500_000
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        B = bits_fn(np.arange(s, e, dtype=np.uint64))
        ph = np.zeros(e - s, dtype=np.uint64)
        for j in range(n_vars):
            ph += B[:, j].astype(np.uint64) * init_u64[j]
        nom_phase[s:e] = ph

    # Signed error e0 = (nom_phase - target) in [-2^63, 2^63)
    e0 = (nom_phase - target).view(np.int64).astype(np.float64)
    tol_f = tol.astype(np.float64)
    init_margin = float((tol_f - np.abs(e0)).min())
    worst_ratio_init = float((np.abs(e0) / tol_f).max())

    # Pick initial active set: worst 300 by slack + worst 300 by ratio + small x (1..128) + random 200
    slack0 = tol_f - np.abs(e0)
    idx_slack = np.argpartition(slack0, 300)[:300]
    idx_ratio = np.argpartition(-(np.abs(e0) / tol_f), 300)[:300]
    idx_small = np.arange(0, 128, dtype=np.int64)
    rng = np.random.default_rng(42)
    idx_rand = rng.choice(N, size=200, replace=False)
    active = np.unique(np.concatenate([idx_slack, idx_ratio, idx_small, idx_rand]))

    delta = np.zeros(n_vars, dtype=np.float64)
    M_lp = init_margin

    for it in range(max_iters):
        B_act = bits_fn(active.astype(np.uint64)).astype(np.float64)
        m = len(active)
        # Variables: [d_0, ..., d_{n_vars-1}, M]
        # Minimize -M
        c = np.zeros(n_vars + 1)
        c[-1] = -1.0
        # Constraints:
        #   B_act @ d + M <= tol - e0
        #  -B_act @ d + M <= tol + e0
        A_ub = np.empty((2 * m, n_vars + 1), dtype=np.float64)
        A_ub[:m, :n_vars] = B_act
        A_ub[:m, -1] = 1.0
        A_ub[m:, :n_vars] = -B_act
        A_ub[m:, -1] = 1.0
        b_ub = np.empty(2 * m, dtype=np.float64)
        b_ub[:m] = tol_f[active] - e0[active]
        b_ub[m:] = tol_f[active] + e0[active]
        bounds = [(-1e15, 1e15)] * n_vars + [(None, None)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return {"name": name, "status": "LP_FAIL", "msg": res.message}
        delta = res.x[:n_vars]
        M_lp = float(res.x[-1])

        # Exact separation across ALL 3,133,452 inputs
        viol_idx = []
        min_slack_all = 1e30
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            B = bits_fn(np.arange(s, e, dtype=np.uint64)).astype(np.float64)
            err = e0[s:e] + B @ delta
            sl = tol_f[s:e] - np.abs(err)
            cur_min = float(sl.min())
            if cur_min < min_slack_all:
                min_slack_all = cur_min
            bad = np.flatnonzero(sl < M_lp - 1.0)
            if len(bad):
                if len(bad) > 200:
                    order = np.argpartition(sl[bad], 200)[:200]
                    bad = bad[order]
                viol_idx.append(bad + s)
        if not viol_idx or min_slack_all >= M_lp - 1.0:
            break
        new_idx = np.concatenate(viol_idx)
        prev_len = len(active)
        active = np.unique(np.concatenate([active, new_idx]))
        if len(active) == prev_len:
            break

    # Round angles to integer 2^-64 units and verify EXACTLY in uint64 arithmetic over all 3.13M
    a_int = (init_angles_units.astype(np.int64) + np.rint(delta).astype(np.int64))
    a_u64 = a_int.view(np.uint64)
    min_margin_int = 1 << 64
    worst_ratio_int = 0.0
    worst_x_margin = -1
    worst_x_ratio = -1
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        B = bits_fn(np.arange(s, e, dtype=np.uint64))
        ph = np.zeros(e - s, dtype=np.uint64)
        for j in range(n_vars):
            ph += B[:, j].astype(np.uint64) * a_u64[j]
        err = (ph - target[s:e]).view(np.int64)
        used = np.abs(err).view(np.uint64)
        sl = tol[s:e].astype(np.int64) - used.astype(np.int64)
        cur_min = int(sl.min())
        if cur_min < min_margin_int:
            min_margin_int = cur_min
            worst_x_margin = int(s + int(np.argmin(sl)) + 1)
        rat = used.astype(np.float64) / tol_f[s:e]
        cur_r = float(rat.max())
        if cur_r > worst_ratio_int:
            worst_ratio_int = cur_r
            worst_x_ratio = int(s + int(np.argmax(rat)) + 1)

    return {
        "name": name,
        "n_vars": n_vars,
        "init_margin_units": init_margin,
        "init_worst_ratio": worst_ratio_init,
        "lp_upper_bound_units": M_lp,
        "int_margin_units": min_margin_int,
        "int_worst_ratio": worst_ratio_int,
        "worst_x_margin": worst_x_margin,
        "worst_x_ratio": worst_x_ratio,
        "iters": it + 1,
        "active_constraints": int(len(active)),
        "c_rot_tofeq": rot_cost_tofeq(n_vars, min_margin_int),
    }


def main():
    xs, target, tol = load_or_build_reference()
    results = {}

    print("\n=== 1. EXACT PHASE GEOMETRY & CLIFFORD+T MOD-1/8 REDUCTION ===")
    # Check disjointness of intervals I_x mod 1
    # target[x] is monotonically decreasing for x >= 2 (target[0] = 0 for x=1 since 1/sqrt(1)=1=0 mod 1)
    # Check adjacent gaps for x >= 2
    t_f = target.astype(np.float64) / TWO64
    tol_f = tol.astype(np.float64) / TWO64
    # For x >= 2: 1/sqrt(x) is strictly decreasing in (0, 0.7071...]
    gaps = (target[1:-1] - target[2:]).astype(np.float64) - (tol[1:-1].astype(np.float64) + tol[2:].astype(np.float64))
    min_gap_idx = int(np.argmin(gaps)) + 2  # x value
    min_gap_turns = float(gaps.min()) / TWO64
    print(f"All 3,133,452 tolerance intervals pairwise disjoint mod 1? {gaps.min() > 0}")
    print(f"Smallest gap between adjacent I_x: {min_gap_turns:.6e} turns at x={min_gap_idx:,}")
    print(f"tol(max_x) = {tol[-1]} units = {tol[-1]/TWO64:.6e} turns = 2^{math.log2(tol[-1]/TWO64):.4f}")

    # Per-octave (k=0..10) statistics
    ks = (21 - np.floor(np.log2(xs.astype(np.float64))).astype(np.int32)) // 2
    octave_stats = []
    for k in range(11):
        mask = ks == k
        cnt = int(mask.sum())
        x_lo, x_hi = int(xs[mask][0]), int(xs[mask][-1])
        y_hi = 1.0 / math.sqrt(x_lo)
        y_lo = 1.0 / math.sqrt(x_hi)
        meas = float(2.0 * tol_f[mask].sum())
        max_adj_gap = float(np.max(1.0 / np.sqrt(np.arange(x_lo, x_hi, dtype=np.float64)) -
                                   1.0 / np.sqrt(np.arange(x_lo + 1, x_hi + 1, dtype=np.float64)))) if cnt > 1 else 0.0
        octave_stats.append({
            "k": k, "count": cnt, "x_range": [x_lo, x_hi],
            "y_range": [y_lo, y_hi], "interval_width": y_hi - y_lo,
            "tol_measure": meas, "fill_fraction": meas / (y_hi - y_lo) if y_hi > y_lo else 1.0,
            "max_adj_gap": max_adj_gap,
        })
        print(f"  k={k:2d}: n={cnt:9,d}, y in [{y_lo:.6f}, {y_hi:.6f}], "
              f"fill={octave_stats[-1]['fill_fraction']:.4f}, max_gap={max_adj_gap:.3e}")

    results["geometry"] = {
        "disjoint": bool(gaps.min() > 0),
        "min_gap_turns": min_gap_turns,
        "min_gap_x": min_gap_idx,
        "tol_max_x_units": int(tol[-1]),
        "tol_max_x_turns": float(tol[-1] / TWO64),
        "total_tol_measure": float(2.0 * tol_f.sum()),
        "octaves": octave_stats,
    }

    print("\n=== 2. EXACT COVERING BOUND IN MOD-(1/8) SPACE (8/sqrt(x) mod 1) ===")
    # Modding out Clifford+T (c/8) maps phase to y8 = (8 / sqrt(x)) mod 1 in [0, 1).
    # For x >= 65, 8/sqrt(x) in (0.004519, 1.0) with NO wrap!
    y8 = 8.0 / np.sqrt(xs[64:].astype(np.float64))  # x = 65..MAX_X, descending from ~0.99228 to ~0.004519
    y8_asc = y8[::-1]  # ascending in [0.004519, 0.99228]
    tol8_min = 8.0 * float(tol[-1] / TWO64)  # 2.693758e-10
    print(f"y8 range for x=65..MAX_X: [{y8_asc[0]:.6f}, {y8_asc[-1]:.6f}], tol8(max_x)={tol8_min:.6e}")

    # Exact greedy minimum number of intervals of length W needed to hit EVERY y8 in [y8_asc[0], y8_asc[-1]]
    # This lower-bounds 2^M (the number of coarse translates) if fine angles span width W!
    cover_table = []
    for fine_bits in range(20, 26):
        # Maximum interval length W that `fine_bits` angles can cover at spacing <= 2*tol8_min:
        # Even optimally spaced uniform grid of 2^fine_bits points has span <= 2^fine_bits * 2 * tol8_min
        W_max = (2**fine_bits) * (2.0 * tol8_min)
        # Greedy cover of y8_asc by intervals of length W_max
        n_intervals = 0
        i = 0
        n_pts = len(y8_asc)
        while i < n_pts:
            n_intervals += 1
            right = y8_asc[i] + W_max
            i = int(np.searchsorted(y8_asc, right, side="right"))
        M_min = math.ceil(math.log2(n_intervals))
        total_R = fine_bits + M_min
        cover_table.append({
            "fine_bits": fine_bits,
            "W_max": W_max,
            "min_translates": n_intervals,
            "M_min_coarse_bits": M_min,
            "total_R_min": total_R,
        })
        print(f"  fine={fine_bits:2d} -> W_max={W_max:.6f} -> min_translates={n_intervals:5d} "
              f"-> M_min={M_min:2d} -> TOTAL R >= {total_R}")
    results["split_scale_covering"] = cover_table

    # ALSO test the exact continuous + discrete covering number with variable tolerance tol8(y)
    # Sum over ALL x=65..MAX_X of 1 if next point not within tol8? Wait: points are disjoint so discrete count = 3,133,388
    # What is the minimum number of intervals of variable length? If a single fine-set covers [0, W] with spacing <= 2*tol8(y_lo)
    # Wait: what if `W` is larger because k=7 has HUGE tolerance, while k=0 has TINY tolerance?
    # Let's check exact Fourier / probability density obstruction for ANY R arbitrary angles beta_1..beta_R!
    print("\n=== 3. EXACT ZONOTOPE / SUBSET-SUM DENSITY OBSTRUCTION FOR ARBITRARY ANGLES ===")
    # In I_0 = [0.004519, 0.0078125] (width L_0 = 0.0032935), we MUST have >= 2,084,877 distinct points of S!
    L0 = (8.0 / math.sqrt(2**20)) - (8.0 / math.sqrt(MAX_X))
    N0 = MAX_X - 2**20 + 1
    print(f"k=0 interval I_0 in y8-space: width L_0 = {L0:.6f}, required distinct points N_0 = {N0:,}")
    # For each R from 22..32:
    # Minimum probability mass mu(I_0) >= N_0 / 2^R; ratio to uniform density = (N_0 / 2^R) / L_0.
    zonotope_table = []
    for R in range(22, 33):
        mu_min = N0 / (2**R)
        enrichment = mu_min / L0
        unif_expected_in_tol = (2**R) * (2.0 * tol8_min)
        zonotope_table.append({
            "R": R, "mu_I0_min": mu_min, "enrichment_over_uniform": enrichment,
            "uniform_points_per_2tol_max_x": unif_expected_in_tol,
        })
        print(f"  R={R:2d}: mu(I_0) >= {mu_min:.5f} ({enrichment:6.2f}x uniform), "
              f"uniform pts per 2*tol8(max_x) = {unif_expected_in_tol:.4f}")
    results["zonotope_density"] = zonotope_table

    print("\n=== 4. TEST NON-DYADIC GEOMETRIC BASE r != 2 (CANTOR GAP CHECK) ===")
    # Test bases r in [1.90, 2.15] for R = 28..33 angles: beta_j = c * r^{-j}
    geom_tests = []
    for r in [1.95, 2.0, 2.01, 2.02, 2.05, 2.10]:
        # Smallest angle must be <= 2 * tol8_min (or at least <= 2.5*tol8_min), largest sum >= 1.0
        # Number of angles to span from 2*tol8_min to 1.0:
        # sum_{j=0}^{R-1} r^{-j} * a_min >= 1.0 -> a_min * (r^R - 1)/(r - 1) >= 1.0
        a_min = 2.0 * tol8_min
        R_needed = math.ceil(math.log(1.0 + (r - 1.0) / a_min) / math.log(r))
        # Max Cantor gap fraction when r > 2: first gap is at [sum_{j>0}, beta_0] = width (r-2)/(r-1) * beta_0
        gap_frac = max(0.0, (r - 2.0) / (r - 1.0))
        geom_tests.append({"base_r": r, "R_span": R_needed, "top_cantor_gap_in_y8": gap_frac * 0.5})
        print(f"  base r={r:.2f}: R_span={R_needed:2d}, top Cantor gap in y8 = {gap_frac * 0.5:.5f}")
    results["geometric_base_test"] = geom_tests

    print("\n=== 5. EXACT FULL-DOMAIN (3,133,452) HIGHS LP FOR L=33, 34, 35, 36 POSITIONAL WORDS ===")
    # For a positional word of L bits (weights 2^-1 .. 2^-L):
    # Bit j (1-indexed, weight 2^-j) is bit (64 - j) of rounded target:
    # round(target / 2^(64 - L)) = (target + 2^(63 - L)) >> (64 - L)
    # Wait: bits 1, 2, 3 are Clifford+T (fixed exact angles 2^-1, 2^-2, 2^-3, NOT paid rotations!).
    # Paid rotations are bits 4..L (n_rot = L - 3)!
    lp_results = []
    for L in [33, 34, 35, 36]:
        shift = 64 - L
        half = np.uint64(1 << (shift - 1))
        word_all = ((target + half) >> np.uint64(shift))  # L-bit integer (mod 2^L)
        # Clifford+T part = top 3 bits (weights 2^-1, 2^-2, 2^-3) -> exact phase mod 1
        top3_phase = ((word_all >> np.uint64(L - 3)) & np.uint64(7)) << np.uint64(61)
        # Residual target after removing exact Clifford+T top 3 bits
        rem_target = (target - top3_phase)  # mod 2^64
        n_rot = L - 3

        def make_bits_fn(w_arr, n_r):
            def fn(idx):
                w = w_arr[idx]
                out = np.empty((len(idx), n_r), dtype=np.uint8)
                for j in range(n_r):
                    # j=0 is bit 4 (weight 2^-4), at bit position (n_r - 1 - j) of word
                    out[:, j] = (w >> np.uint64(n_r - 1 - j)) & np.uint64(1)
                return out
            return fn

        init_angles = np.array([1 << (60 - j) for j in range(n_rot)], dtype=np.uint64)
        res = solve_full_domain_lp(
            make_bits_fn(word_all, n_rot), rem_target, tol, n_rot, init_angles,
            f"Positional_L{L}_({n_rot}rot)_nearest_round"
        )
        lp_results.append(res)
        print(f"  L={L} ({n_rot} rot): init_margin={res['init_margin_units']:.0f} "
              f"(C_rot={rot_cost_tofeq(n_rot, res['init_margin_units']):.3f}) -> "
              f"LP_opt_margin={res['int_margin_units']:,} (LP_ub={res['lp_upper_bound_units']:.1f}), "
              f"C_rot={res['c_rot_tofeq']:.3f} Tof-eq, worst_ratio={res['int_worst_ratio']:.6f} @ x={res['worst_x_ratio']}")

    # ALSO test L=34 (31 rot) with FLOOR rounding + free global offset? (Wait: global offset mod 1/8 costs 1 rotation unless it's Clifford+T,
    # Wait: global phase offset is FREE in quantum physics? NO! Verifier checks tracked phase against 1/sqrt(x) mod 1,
    # EXCEPT a constant shift alpha_0 can be folded into NEG (1/2) / S? No, global phase in kickmix only has NEG (1/2)!
    # A non-Clifford global offset requires Z_POW on a constant-|1> qubit, which costs 1 rotation!)
    # Check L=34 with 1 extra constant bias vs no bias, AND check optimal margin when L=34 bits are shifted by -0.5 LSB:
    print("\n=== 6. CHECK L=34 (31 ROT) FLOOR vs ROUNDED & L=35 (32 ROT) DROPPING WEIGHT 2^-4 (T-FOLD TEST) ===")
    # Check if dropping weight 2^-4 from L=35 (31 rot: weights 2^-5..2^-35) is feasible (SPOILER: x in [64, 255] needs 2^-4!)
    # Check which weights in L=35 can be dropped:
    L = 35
    shift = 64 - L
    half = np.uint64(1 << (shift - 1))
    word35 = (target + half) >> np.uint64(shift)
    top3_35 = ((word35 >> np.uint64(L - 3)) & np.uint64(7)) << np.uint64(61)
    rem_t35 = target - top3_35
    # Test dropping bit 35 (gives L=34 truncated instead of rounded -> should fail? Let's check!)
    # Test dropping bit 4 (leaving bits 5..35, 31 rot):
    def bits_drop_b4(idx):
        w = word35[idx]
        out = np.empty((len(idx), 31), dtype=np.uint8)
        for j in range(31):
            out[:, j] = (w >> np.uint64(30 - j)) & np.uint64(1)
        return out
    init_b5_35 = np.array([1 << (59 - j) for j in range(31)], dtype=np.uint64)
    res_drop4 = solve_full_domain_lp(bits_drop_b4, rem_t35, tol, 31, init_b5_35, "L35_drop_bit4_(31rot)")
    print(f"  L35 drop bit 4 (31 rot): LP_ub={res_drop4['lp_upper_bound_units']:.1f}, "
          f"int_margin={res_drop4['int_margin_units']:,} (FEASIBLE={res_drop4['int_margin_units'] > 0})")
    lp_results.append(res_drop4)

    # Test: What if we keep 30 rotations (bits 4..33) + 1 nonlinear feature?
    # Even simpler: check the EXACT count of colliding 33-bit words with disjoint tolerance intervals!
    shift33 = 64 - 33
    word33 = (target + np.uint64(1 << (shift33 - 1))) >> np.uint64(shift33)
    # Count how many pairs (x1, x2) share identical word33 yet have disjoint I_x
    # Since target is monotonic for x >= 2, consecutive x sharing word33 have widest span at endpoints of each run!
    w33_2 = word33[1:]  # x >= 2
    # Find run starts/ends where w33_2 changes
    chg = np.flatnonzero(w33_2[1:] != w33_2[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg - 1, [len(w33_2) - 1]])
    # For each run, check if max(target - tol) <= min(target + tol)
    # Since target is decreasing, target[start] is largest, target[end] is smallest
    lo_bound = target[1 + starts].astype(np.float64) - tol[1 + starts].astype(np.float64)
    hi_bound = target[1 + ends].astype(np.float64) + tol[1 + ends].astype(np.float64)
    infeasible_runs = int((lo_bound > hi_bound).sum())
    worst_run_idx = int(np.argmax(lo_bound - hi_bound))
    x_a = int(starts[worst_run_idx] + 2)
    x_b = int(ends[worst_run_idx] + 2)
    print(f"  L=33 (30 rot) collision proof: {infeasible_runs:,} distinct 33-bit words map to DISJOINT tolerance intervals!")
    print(f"    Worst witness: x={x_a:,} and x={x_b:,} share identical 33-bit word {int(w33_2[starts[worst_run_idx]])}, "
          f"gap = {(lo_bound[worst_run_idx] - hi_bound[worst_run_idx])/TWO64:.3e} turns!")

    results["lp_positional"] = lp_results
    results["L33_collision_witness"] = {
        "infeasible_word_count": infeasible_runs,
        "witness_x_pair": [x_a, x_b],
        "shared_word33": int(w33_2[starts[worst_run_idx]]),
        "disjoint_gap_turns": float((lo_bound[worst_run_idx] - hi_bound[worst_run_idx]) / TWO64),
    }

    # Exact pricing summary table for R = 19..36 at ideal margin tol(max_x) vs realistic margins
    print("\n=== 7. EXACT ROTATION COST CURVE (Tof-eq) ===")
    cost_curve = []
    for n_r in [19, 24, 28, 30, 31, 32, 33]:
        c_ideal = rot_cost_tofeq(n_r, tol[-1])
        c_half = rot_cost_tofeq(n_r, 0.5 * tol[-1])
        c_v30 = rot_cost_tofeq(n_r, 44_650_118)
        cost_curve.append({"n_rot": n_r, "C_rot_ideal_tol": c_ideal, "C_rot_half_tol": c_half, "C_rot_v30_margin": c_v30})
        print(f"  n_rot={n_r:2d}: ideal={c_ideal:7.3f}, half_tol={c_half:7.3f}, V30_margin={c_v30:7.3f}")
    results["cost_curve"] = cost_curve

    out_json = os.path.join(OUT_DIR, "expA_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
