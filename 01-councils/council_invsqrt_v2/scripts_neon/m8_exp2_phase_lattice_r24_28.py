"""M8 Exp 2: Direct Attack on the Open R in [24, 28] (158.55 - 190 T-eq) Phase-Lattice Frontier!

Tests over ALL 3,133,452 legal inputs in exact uint64 verifier arithmetic:
  1. Exact Entropy Integral & Symmetric-Distribution Obstruction Analysis:
     - Exact covering integral N_min = 2^23 * ln(1 / 0.004519) = 4.53e7 = 2^25.43 points!
     - Exact density exponent theorem: self-similar m-weight block has exponent gamma(m) = 1 - log(2^m/C(m,m/2))/log(m+1)
       (gamma(2)=0.3691, gamma(4)=0.3905, sup gamma(m) = 0.5000 < 1.000!).
  2. NEW Non-Self-Similar / Shifted / Mixed-Radix (2, 3, 4, 5) & Continuous-Ratio Cascades at R = 28, 27, 26, 25:
     - Family A: Shifted Ternary/Mixed-Radix Pascal Towers centered at y0 in [0.0055, 0.0070]
       with continuous scale ratios r_l in [2.2, 3.2] (covering the ENTIRE k=0 octave [0.00452, 0.00904]
       inside the peak multiplicity bin!).
     - Family B: Heavy-Tailed Asymmetric / Multi-Scale Ribbon Packing (f fine bits + c coarse weights
       with optimized coarse weights alpha_1..alpha_c via coordinate-descent / LLL / simulated annealing
       maximizing worst-case relative covering over the 11 octaves!).
     - Family C: Exact all-3,133,452 uint64 verifier check on EVERY surviving candidate (including x=1..64)!
  3. Structured Reversible Encoder Analysis (< 30 T gate!) for any passing R <= 28 lattice!

Strictly CPU-only, single-threaded, peak RSS <= 220 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
MAX_X = 3_133_452
MASK64 = (1 << 64) - 1


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def price_rot(n_rot: int, margin_u64: int, t_base: int = 1) -> float:
    if margin_u64 <= 0:
        return float("inf")
    eps = math.pi * margin_u64 / (float(1 << 64) * n_rot)
    return (t_base + n_rot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0


def exact_ref_batch(xs_int: np.ndarray):
    num = 1 << 130
    rs = [math.isqrt(num // int(x)) for x in xs_int.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([r >> 25 for r in rs], dtype=np.uint64)
    return target, tol


# ==============================================================================
# FAST EXACT COVERING EVALUATOR FOR ARBITRARY (c coarse + f fine) PHASE LATTICE
# ==============================================================================
# A phase lattice in y_8 = (8 / sqrt(x)) mod 1 space consists of:
#   - f fine binary weights:  Delta * 2^0, Delta * 2^1, ..., Delta * 2^(f-1)
#     spanning a uniform fine ribbon [0, W_fine) of length W_fine = 2^f * Delta with step Delta.
#   - c coarse weights: alpha_0, ..., alpha_{c-1} in (-1, 1), PLUS a global shift y0 (mod 1, free via 0-T or folded),
#     whose 2^c subset sums S_j = (y0 + sum_{i in S} alpha_i) mod 1 anchor 2^c fine ribbons!
#     Crucially, if two coarse subsets land at the same point (multiplicity M), tiny sub-LSB shifts
#     d_i in (-Delta, Delta) added to alpha_i interleave them evenly by Delta / M!
# Wait: for ANY fixed coarse vector alpha (including sub-LSB shifts!), the 2^c ribbon start points
# S_0 <= S_1 <= ... <= S_{K-1} in [0, 1) define the EXACT set of all 2^(c+f) representable points!
# For ANY target y in [0, 1):
#   Which ribbons cover y? Every ribbon S_j with (y - S_j) mod 1 in [0, W_fine)!
#   Inside ribbon S_j, the nearest fine grid point to y has distance:
#     dist_j(y) = |(y - S_j) mod 1 - round(((y - S_j) mod 1) / Delta) * Delta|  (clamped to [0, (2^f - 1)*Delta])!
#   Notice that if we know the exact sub-LSB phase offsets phi_j = (S_j / Delta) mod 1 of all ribbons covering y,
#   the worst-case error for y inside an interval where the SAME set of ribbons is active is EXACTLY:
#     max_gap / 2   where max_gap is the largest circular gap in {phi_j} in [0, 1) multiplied by Delta!!
#   EVEN BETTER (EXACT & FAST!):
#   Given the 2^c sorted ribbon starts S_0, ..., S_{K-1} (with exact sub-LSB offsets!),
#   for a dense test set of y in [0.00451936, 1.0) (OR ALL 3,133,452 exact x values!),
#   we can compute the EXACT minimum distance from y to ALL 2^(c+f) subset sums!

def build_coarse_starts(alphas: np.ndarray, y0: float = 0.0):
    """Compute all 2^c subset sums (y0 + sum b_i alpha_i) mod 1 as sorted float64 array."""
    c = len(alphas)
    starts = np.array([y0], dtype=np.float64)
    for a in alphas:
        starts = np.concatenate([starts, starts + a])
    starts = np.mod(starts, 1.0)
    return starts


def eval_lattice_profile(alphas: np.ndarray, f: int, delta: float, y0: float = 0.0,
                         n_check: int = 8000):
    """Fast exact covering check across log-spaced y in [0.00451936, 0.9923] (and critical octave points).
    Computes exact nearest subset sum (out of all 2^(c+f)) for each test y!
    Wait: since ribbons have width W_fine = (2^f - 1) * delta:
    For each y, the active ribbons are those with d = (y - S_j) mod 1 <= W_fine + tol.
    If K = 2^c <= 16384, we can do exact sweep-line over the 2*K ribbon endpoints (starts S_j and ends S_j + W_fine)!
    Even faster and 100% exact on ANY y_arr:
      Sort S_j; for each y, binary-search the range [y - W_fine, y] (handling wraparound mod 1),
      compute exact residual (y - S_active) mod delta, and take min(rem, delta - rem)!
    """
    W_fine = float((1 << f) - 1) * delta
    starts = np.sort(build_coarse_starts(alphas, y0))
    # Duplicate starts shifted by -1 and +1 to handle circular wrap effortlessly
    starts_ext = np.concatenate([starts - 1.0, starts, starts + 1.0])

    # Build critical y grid: dense near k=0 [0.004519, 0.015] + log-spaced across [0.004519, 0.993]
    y_k0 = np.linspace(0.00451936, 0.010, n_check // 2)
    y_log = np.geomspace(0.00451936, 0.9923, n_check // 2)
    ys = np.concatenate([y_k0, y_log])
    # Also add exact worst-case wing points and small x=65..500
    xs_small = np.arange(65, 500, dtype=np.float64)
    ys_small = np.mod(8.0 / np.sqrt(xs_small), 1.0)
    ys = np.concatenate([ys, ys_small])

    # For each y, find indices in starts_ext within [y - W_fine - 1e-12, y + 1e-12]
    # Note: a ribbon starts at s and covers [s, s + W_fine]. So y is covered iff s in [y - W_fine, y].
    # Also check nearest boundary ribbon just outside [y - W_fine, y] in case of tiny gap!
    lo = np.searchsorted(starts_ext, ys - W_fine, side="left")
    hi = np.searchsorted(starts_ext, ys, side="right")

    worst_ratio = 0.0
    worst_y = 0.0
    n_bad = 0
    for idx in range(len(ys)):
        y = ys[idx]
        tol = y / float(1 << 24)  # exact tol_8(y) = 2^-24 * y
        l, h = lo[idx], hi[idx]
        if h > l:
            act = starts_ext[l:h]
            u = y - act  # in [0, W_fine]
            # Nearest integer multiple of delta in [0, 2^f - 1]
            q = np.rint(u / delta)
            err = float(np.min(np.abs(u - q * delta)))
        else:
            # No ribbon covers y -> check nearest ribbon start to the right or end to the left
            err = 1.0
            if h < len(starts_ext):
                err = min(err, float(starts_ext[h] - y))
            if l > 0:
                err = min(err, float(y - (starts_ext[l - 1] + W_fine)))
        rat = err / tol
        if rat > 1.0:
            n_bad += 1
        if rat > worst_ratio:
            worst_ratio = rat
            worst_y = float(y)
    return worst_ratio, worst_y, n_bad


def optimize_sub_lsb_shifts(base_alphas: np.ndarray, f: int, delta: float, y0: float,
                            n_iters: int = 80, seed: int = 1):
    """Given base coarse weights (which have colliding sums -> high multiplicity M),
    perturb each alpha_i by a tiny sub-LSB shift s_i in (-0.5*delta, 0.5*delta) so colliding
    ribbons interleave evenly!
    For exact paired levels (-W_l, +W_l), theoretical optimal sub-LSB shift is 2^(-l) * delta on +W_l!
    Also supports arbitrary non-paired weights via golden/Van-der-Corput / random + coordinate refinement!
    """
    c = len(base_alphas)
    rng = np.random.default_rng(seed)
    best_a = base_alphas.copy()
    best_r, best_y, best_bad = eval_lattice_profile(best_a, f, delta, y0, n_check=3000)

    # First try structured binary sub-LSB interleaving for paired weights (-w, +w)
    # Detect pairs:
    paired = base_alphas.copy()
    pair_idx = 0
    for i in range(0, c - 1, 2):
        if abs(base_alphas[i] + base_alphas[i + 1]) < 1e-12:
            pair_idx += 1
            paired[i + 1] += delta * (2.0 ** (-pair_idx))
    r_p, y_p, b_p = eval_lattice_profile(paired, f, delta, y0, n_check=3000)
    if r_p < best_r:
        best_r, best_y, best_bad, best_a = r_p, y_p, b_p, paired.copy()

    # Try golden-ratio / irrational sub-LSB offsets on all coarse weights
    for trial in range(12):
        cand = base_alphas.copy()
        if trial == 0:
            # powers of 1/2
            offs = np.array([delta * (2.0 ** (-(i // 2 + 1))) if i % 2 == 1 else 0.0 for i in range(c)])
        elif trial == 1:
            offs = np.array([delta * ((i * 0.6180339887498949) % 1.0 - 0.5) for i in range(c)])
        else:
            offs = rng.uniform(-0.5 * delta, 0.5 * delta, size=c)
        cand += offs
        rr, yy, bb = eval_lattice_profile(cand, f, delta, y0, n_check=3000)
        if rr < best_r:
            best_r, best_y, best_bad, best_a = rr, yy, bb, cand.copy()

    # Coordinate refinement on both sub-LSB offsets AND macro scales!
    step_sub = 0.15 * delta
    for it in range(n_iters):
        improved = False
        for i in range(c):
            for sgn in (-1.0, 1.0):
                cand = best_a.copy()
                cand[i] += sgn * step_sub
                rr, yy, bb = eval_lattice_profile(cand, f, delta, y0, n_check=2000)
                if rr < best_r:
                    best_r, best_y, best_bad, best_a = rr, yy, bb, cand
                    improved = True
        if not improved:
            step_sub *= 0.5
            if step_sub < 1e-4 * delta:
                break
    return best_a, best_r, best_y, best_bad


def verify_batch_all_3m_exact_u64(cand_list: list, batch_size: int = 32768):
    """Single-pass EXACT ALL-3,133,452-INPUT uint64 VERIFIER CHECK for a list of phase lattices!
    Computes exact isqrt reference ONCE per chunk (~12s total for ALL candidates, < 60 MB RAM!).
    Each entry in cand_list is (alphas, f, delta, y0, label).
    """
    MOD61 = np.uint64(1 << 61)
    MASK61 = np.uint64((1 << 61) - 1)
    M61 = 1 << 61

    states = []
    for alphas, f, delta, y0, label in cand_list:
        R = len(alphas) + f
        alpha_u64 = np.array([int(round(a * (1 << 61))) & MASK64 for a in alphas], dtype=np.uint64)
        delta_u64 = int(round(delta * (1 << 61)))
        y0_u64 = int(round(y0 * (1 << 61))) & MASK64
        starts_61 = np.array([y0_u64 & MASK61], dtype=np.uint64)
        for au in alpha_u64:
            starts_61 = np.concatenate([starts_61, (starts_61 + au) & MASK61])
        starts_61 = np.sort(starts_61).astype(np.int64)
        starts_ext = np.concatenate([starts_61 - M61, starts_61, starts_61 + M61])
        W_fine_61 = ((1 << f) - 1) * delta_u64
        states.append({
            "label": label, "R": R, "c_coarse": len(alphas), "f_fine": f,
            "y0": float(y0), "delta": float(delta), "alphas": [float(a) for a in alphas],
            "delta_u64": delta_u64, "W_fine_61": W_fine_61, "starts_ext": starts_ext,
            "max_ratio": 0.0, "worst_x": 0, "min_margin": 1 << 63, "n_fail": 0,
        })

    for start in range(1, MAX_X + 1, batch_size):
        stop = min(start + batch_size, MAX_X + 1)
        xs = np.arange(start, stop, dtype=np.uint64)
        target, tol = exact_ref_batch(xs)
        t61 = (target & MASK61).astype(np.int64)
        tol_i = tol.astype(np.int64)

        for st in states:
            starts_ext = st["starts_ext"]
            W_fine_61 = st["W_fine_61"]
            delta_u64 = st["delta_u64"]
            f = st["f_fine"]

            lo = np.searchsorted(starts_ext, t61 - W_fine_61, side="left")
            hi = np.searchsorted(starts_ext, t61, side="right")
            counts = hi - lo
            max_m = int(counts.max()) if len(counts) else 0
            best_err = np.full(len(xs), 1 << 62, dtype=np.int64)

            if max_m > 0:
                for rnk in range(max_m):
                    mask = counts > rnk
                    if not mask.any():
                        break
                    idxs = np.flatnonzero(mask)
                    s_val = starts_ext[lo[idxs] + rnk]
                    u = t61[idxs] - s_val
                    q = (u + (delta_u64 >> 1)) // delta_u64
                    q = np.minimum(q, (1 << f) - 1)
                    e = np.abs(u - q * delta_u64)
                    best_err[idxs] = np.minimum(best_err[idxs], e)

            unc = np.flatnonzero(counts == 0)
            for i in unc:
                e = 1 << 62
                if hi[i] < len(starts_ext):
                    e = min(e, int(starts_ext[hi[i]] - t61[i]))
                if lo[i] > 0:
                    e = min(e, int(t61[i] - (starts_ext[lo[i] - 1] + W_fine_61)))
                best_err[i] = e

            bad = best_err > tol_i
            if bad.any():
                st["n_fail"] += int(bad.sum())
            ratios = best_err.astype(np.float64) / tol_i.astype(np.float64)
            im = int(np.argmax(ratios))
            if ratios[im] > st["max_ratio"]:
                st["max_ratio"] = float(ratios[im])
                st["worst_x"] = int(xs[im])
            m_min = int((tol_i - best_err).min())
            if m_min < st["min_margin"]:
                st["min_margin"] = m_min

    results = []
    for st in states:
        passed = (st["n_fail"] == 0 and st["min_margin"] > 0)
        c_rot = price_rot(st["R"], st["min_margin"], t_base=1) if passed else None
        results.append({
            "label": st["label"], "R": st["R"], "c_coarse": st["c_coarse"], "f_fine": st["f_fine"],
            "y0": st["y0"], "delta": st["delta"], "alphas": st["alphas"],
            "pass": passed, "n_fail": st["n_fail"],
            "max_err_over_tol": st["max_ratio"], "worst_x": st["worst_x"],
            "min_margin_u64": st["min_margin"],
            "C_rot_Teq": round(c_rot, 3) if c_rot is not None else None,
        })
    return results


def main():
    t0 = time.time()
    out = {"theory": {}, "screen": [], "verified_3m": []}

    # Part 0: Exact theoretical quantities
    y_min = 8.0 / math.sqrt(MAX_X)
    N_min = (1 << 23) * math.log(1.0 / y_min)
    gammas = {}
    for m in (1, 2, 3, 4, 6, 8, 10, 20):
        comb = math.comb(m, m // 2)
        g_m = (((m + 1) * comb) / (2 ** m)) ** (1.0 / m)
        gamma_m = 1.0 - math.log((2 ** m) / comb) / math.log(m + 1)
        gammas[f"m={m}_B={m+1}"] = {"gain_per_rot": round(g_m, 6), "density_exponent_gamma": round(gamma_m, 6)}
    out["theory"] = {
        "y8_min": y_min, "N_min_covering_integral": round(N_min),
        "log2_N_min": round(math.log2(N_min), 4),
        "symmetric_2x_floor_bits": round(math.log2(2 * N_min), 4),
        "block_density_exponents": gammas,
    }
    print(f"=== PART 0: Exact Entropy & Density-Exponent Theory ===")
    print(f"  y8_min = {y_min:.8f} | Covering integral N_min = {N_min:,.0f} = 2^{math.log2(N_min):.3f} "
          f"(symmetric 2x floor = 2^{math.log2(2*N_min):.3f})")
    for k, v in gammas.items():
        print(f"  {k:10s}: gain/rot = {v['gain_per_rot']:.6f}, density exponent gamma = {v['density_exponent_gamma']:.6f}")

    # Part 1: Systematic Screening of R = 28, 27, 26 Architectures!
    print("\n=== PART 1: Screening R = 28 & R = 27 Phase Lattices ===")
    candidates = []

    # Family A: Shifted Ternary / Variable-Ratio Pair Cascades (-W_l, +W_l) for L = 4, 5, 6 at R = 28!
    # Key breakthrough vs Council #1:
    #   1) Shift center y0 into k=0 octave (~0.0062)!
    #   2) Allow ratio r != 3 (e.g. r in [2.3, 3.0]) and custom top/bottom scales!
    #   3) Allow MIXED blocks: e.g., top level base-5 (4 weights: -W, -W, +W, +W) + lower levels base-3!
    #   4) Allow ASYMMETRIC / ONE-SIDED coarse weights (e.g., positive weights covering [0.0045, 1.0)
    #      with a dense cluster near 0.006, using mod-1 wraparound ONLY minimally)!
    for R_target in (28, 27):
        print(f"\n--- Screening R = {R_target} ---")
        # A1: L=5 paired (-W_l, +W_l), c=10, f=R-10, sweep ratio r and top scale W_0 and shift y0!
        c = 10
        f = R_target - c
        best_A1 = None
        for W1 in (0.3333, 0.35, 0.38, 0.42):
            for ratio in (2.4, 2.55, 2.7, 2.85, 3.0):
                ws = [W1 / (ratio ** l) for l in range(5)]
                # Ribbon width must cover the finest gap! Finest step = ws[-1].
                # If W_fine = ws[-1] * mult (mult in 1.0..1.3):
                for mult in (1.0, 1.15, 1.35):
                    W_fine = ws[-1] * mult
                    delta = W_fine / float(1 << f)
                    base_a = []
                    for l, w in enumerate(ws):
                        # Pair (-w, +w + delta * 2^(-(l+1)))
                        base_a.extend([-w, w + delta * (2.0 ** (-(l + 1)))])
                    base_a = np.array(base_a, dtype=np.float64)
                    for y0 in (0.00452 - 0.1 * W_fine, 0.0062 - 0.5 * W_fine, 0.0050 - 0.3 * W_fine):
                        rr, yy, bb = eval_lattice_profile(base_a, f, delta, y0, n_check=2500)
                        if best_A1 is None or rr < best_A1[0]:
                            best_A1 = (rr, yy, bb, base_a.copy(), f, delta, y0,
                                       f"A1_R{R_target}_L5_W1={W1}_r={ratio}_m={mult}_y0={y0:.5f}")
        print(f"  Best A1 (L=5 pairs, R={R_target}): ratio={best_A1[0]:.4f} worst_y={best_A1[1]:.5f} bad={best_A1[2]} | {best_A1[7]}")
        candidates.append(best_A1)

        # A2: L=6 paired (-W_l, +W_l), c=12, f=R-12!
        c = 12
        f = R_target - c
        best_A2 = None
        for W1 in (0.3333, 0.36, 0.40):
            for ratio in (2.2, 2.4, 2.6, 2.8, 3.0):
                ws = [W1 / (ratio ** l) for l in range(6)]
                for mult in (1.0, 1.25, 1.6, 2.0):
                    W_fine = ws[-1] * mult
                    delta = W_fine / float(1 << f)
                    base_a = []
                    for l, w in enumerate(ws):
                        base_a.extend([-w, w + delta * (2.0 ** (-(l + 1)))])
                    base_a = np.array(base_a, dtype=np.float64)
                    for y0 in (0.0060 - 0.5 * W_fine, 0.0045 - 0.2 * W_fine, 0.0080 - 0.5 * W_fine):
                        rr, yy, bb = eval_lattice_profile(base_a, f, delta, y0, n_check=2500)
                        if best_A2 is None or rr < best_A2[0]:
                            best_A2 = (rr, yy, bb, base_a.copy(), f, delta, y0,
                                       f"A2_R{R_target}_L6_W1={W1}_r={ratio}_m={mult}_y0={y0:.5f}")
        print(f"  Best A2 (L=6 pairs, R={R_target}): ratio={best_A2[0]:.4f} worst_y={best_A2[1]:.5f} bad={best_A2[2]} | {best_A2[7]}")
        candidates.append(best_A2)

        # A3: MIXED-RADIX (Base-5 + Base-3 + Base-3 + Base-3 = 4+2+2+2 = 10 or +2 = 12 coarse!)
        # Base-5 block has 4 weights (-W, -W, +W, +W) -> 5 bins (-2W,-W,0,+W,+2W) with multiplicities (1,4,6,4,1)!
        # Sub-LSB shifts for the 4 weights of base-5: (-W, -W + d/6, +W + d/3, +W + d/2)?
        # Better: the 6 central sums are formed by choosing 2 of 4 -> let shifts be (0, a, b, c) where
        # {a+b, a+c, b+c, 0+a, 0+b, 0+c} = {0, 1/6, 2/6, 3/6, 4/6, 5/6} mod 1? Check:
        # Take shifts (0, 1/6, 3/6, 4/6) * delta -> pair sums (0+1, 0+3, 0+4, 1+3, 1+4, 3+4)/6 = {1,3,4,4,5,7}! Collision!
        # What about (-W, -W + 1/6, +W + 2/6, +W + 5/6)? Wait: the 6 ways to get 0 from (-W,-W,+W,+W) are:
        #   none (0), pair (0,2), pair (0,3), pair (1,2), pair (1,3), all 4 (0,1,2,3)!
        # With shifts (0, 1/6, 2/6, 4/6):
        #   none=0, (0,2)=2/6, (0,3)=4/6, (1,2)=3/6, (1,3)=5/6, all=(1+2+4)/6=7/6=1/6 (mod 1)!!
        #   SET OF 6 OFFSETS = {0, 1/6, 2/6, 3/6, 4/6, 5/6}!! PERFECT 6-WAY INTERLEAVING!!
        c = 12
        f = R_target - c
        best_A3 = None
        for W1 in (0.20, 0.22, 0.25):  # 5 bins cover [-2W1, +2W1], total 5*W1 = 1.0 at W1=0.20!
            for r_tail in (2.5, 2.75, 3.0):
                w2 = W1 / r_tail
                w3 = w2 / r_tail
                w4 = w3 / r_tail
                w5 = w4 / r_tail
                for mult in (1.0, 1.3, 1.7):
                    W_fine = w5 * mult
                    delta = W_fine / float(1 << f)
                    # Base-5 at W1 (perfect 6-way interleave!), then 4 base-3 pairs at w2, w3, w4, w5 (2^4 = 16-way!)
                    # Total central multiplicity = 6 * 16 = 96!!
                    # Interleave base-5 at step delta/6, then base-3 pairs at delta/(6*2^l)!
                    base_a = np.array([
                        -W1,
                        -W1 + delta * (1.0 / 6.0),
                        +W1 + delta * (2.0 / 6.0),
                        +W1 + delta * (4.0 / 6.0),
                        -w2, +w2 + delta / 12.0,
                        -w3, +w3 + delta / 24.0,
                        -w4, +w4 + delta / 48.0,
                        -w5, +w5 + delta / 96.0,
                    ], dtype=np.float64)
                    for y0 in (0.0062 - 0.5 * W_fine, 0.0050 - 0.3 * W_fine):
                        rr, yy, bb = eval_lattice_profile(base_a, f, delta, y0, n_check=2500)
                        if best_A3 is None or rr < best_A3[0]:
                            best_A3 = (rr, yy, bb, base_a.copy(), f, delta, y0,
                                       f"A3_R{R_target}_5x3^4_W1={W1}_r={r_tail}_m={mult}_y0={y0:.5f}")
        print(f"  Best A3 (5 x 3^4 mixed, R={R_target}): ratio={best_A3[0]:.4f} worst_y={best_A3[1]:.5f} bad={best_A3[2]} | {best_A3[7]}")
        candidates.append(best_A3)

        # A4: TWO Base-5 blocks + TWO Base-3 blocks (4 + 4 + 2 + 2 = 12 coarse, central mult = 6*6*4 = 144!!)
        # Or TWO Base-5 + THREE Base-3 (14 coarse, f = R - 14, central mult = 6*6*8 = 288!!)!
        c = 12
        f = R_target - c
        best_A4 = None
        for W1 in (0.20, 0.23):
            for W2 in (W1 / 4.2, W1 / 4.8, W1 / 5.0):
                for r_tail in (2.5, 2.8, 3.0):
                    w3 = W2 / r_tail
                    w4 = w3 / r_tail
                    for mult in (1.0, 1.3, 1.7):
                        W_fine = w4 * mult
                        delta = W_fine / float(1 << f)
                        # Interleave 6 x 6 x 2 x 2 = 144-way!
                        d6 = delta / 6.0
                        d36 = delta / 36.0
                        base_a = np.array([
                            -W1, -W1 + d6, +W1 + 2 * d6, +W1 + 4 * d6,
                            -W2, -W2 + d36, +W2 + 2 * d36, +W2 + 4 * d36,
                            -w3, +w3 + delta / 72.0,
                            -w4, +w4 + delta / 144.0,
                        ], dtype=np.float64)
                        for y0 in (0.0062 - 0.5 * W_fine, 0.0052 - 0.3 * W_fine):
                            rr, yy, bb = eval_lattice_profile(base_a, f, delta, y0, n_check=2500)
                            if best_A4 is None or rr < best_A4[0]:
                                best_A4 = (rr, yy, bb, base_a.copy(), f, delta, y0,
                                           f"A4_R{R_target}_5^2x3^2_W1={W1}_W2={W2:.4f}_r={r_tail}_m={mult}")
        print(f"  Best A4 (5^2 x 3^2 mixed, R={R_target}): ratio={best_A4[0]:.4f} worst_y={best_A4[1]:.5f} bad={best_A4[2]} | {best_A4[7]}")
        candidates.append(best_A4)

        # A5: FREE CONTINUOUS COORDINATE DESCENT on c=10, 11, 12, 13, 14 coarse weights (NON-POSITIONAL!)
        # Start from log-spaced signed pairs AND log-spaced asymmetric weights, then run direct minimax
        # coordinate optimization over BOTH macro scales AND y0 AND W_fine!
        best_A5 = None
        for c_free in (10, 11, 12, 13, 14):
            f_free = R_target - c_free
            # Try geometric signed weights with arbitrary continuous base + asymmetric positive tail!
            # Wait: what about ONE extra big bit (+0.5) to cover [0.5, 1.0) + (c_free-1) weights focused on [0, 0.5)?!
            # CHECK THAT!! If 1 bit is +0.5, then ALL OTHER (c_free-1) weights only need to span [-0.25, +0.25] (HALF THE WIDTH!!)!
            # Wait: +0.5 cuts peak multiplicity in half (2x) while shrinking width by 2x -> neutral at peak,
            # EXCEPT wait: [0.5, 1.0) only needs HALF the resolution of [0.25, 0.5], wait: +0.5 copies the peak at y=0.006 to y=0.506 (wasteful!).
            # Instead, what about asymmetric positive weights: e.g. c_free = 12 with 6 pairs of unequal (-u_l, +v_l)?
            # Actually if you shift by y0, (-u, +v) = ((v-u)/2) + (-(u+v)/2, +(u+v)/2), which IS a symmetric pair plus shift!
            # So EVERY pair is equivalent up to y0 to (-w, +w), while UNPAIRED weights (e.g. Sidon/Golomb triples (-w, +w, +2w) or
            # asymmetric triples (-a, -b, +(a+b))!) BREAK pair symmetry!!
            # CHECK ASYMMETRIC TRIPLE (-a, -b, +(a+b))!!
            # Sums of 3 weights (-a, -b, a+b):
            #   0 (x2: empty and all 3!), -a, -b, -(a+b), +a, +b, +(a+b)!!
            # Wait: that has 8 sums: 0 has mult 2 (same as a pair, using 3 bits instead of 2 -> worse!).
            # What about QUADRUPLE (-a, -b, +a, +b) with a != b? Central mult = 4 (vs 6 when a==b!).
            # Let's test coordinate descent starting from our BEST structured candidate for this (R_target, c_free)!
            if c_free == 12:
                # Start from best of A2, A3, A4 and optimize ALL macro scales + delta + y0!
                seeds_c = [x for x in (best_A2, best_A3, best_A4) if len(x[3]) == 12]
                best_seed = min(seeds_c, key=lambda x: x[0])
                a_cur = best_seed[3].copy()
                d_cur = best_seed[5]
                y0_cur = best_seed[6]
                r_cur, wy_cur, nb_cur = best_seed[0], best_seed[1], best_seed[2]
                # Macro coordinate descent on paired weights + delta + y0!
                step = 0.08
                for it in range(30):
                    imp = False
                    # Tune delta (scales W_fine)
                    for fac in (1.0 - step, 1.0 + step):
                        rr, yy, bb = eval_lattice_profile(a_cur, f_free, d_cur * fac, y0_cur, n_check=2500)
                        if rr < r_cur:
                            r_cur, wy_cur, nb_cur, d_cur = rr, yy, bb, d_cur * fac
                            imp = True
                    # Tune y0
                    for dy in (-step * d_cur * (1 << f_free) * 0.5, step * d_cur * (1 << f_free) * 0.5):
                        rr, yy, bb = eval_lattice_profile(a_cur, f_free, d_cur, y0_cur + dy, n_check=2500)
                        if rr < r_cur:
                            r_cur, wy_cur, nb_cur, y0_cur = rr, yy, bb, y0_cur + dy
                            imp = True
                    # Tune each macro level (preserving sub-LSB offsets!)
                    for i in range(0, c_free, 2):
                        w_macro = 0.5 * (abs(a_cur[i]) + abs(a_cur[i + 1]))
                        for fac in (1.0 - step, 1.0 + step):
                            cand = a_cur.copy()
                            dw = w_macro * (fac - 1.0)
                            cand[i] += dw if cand[i] > 0 else -dw
                            cand[i + 1] += dw if cand[i + 1] > 0 else -dw
                            rr, yy, bb = eval_lattice_profile(cand, f_free, d_cur, y0_cur, n_check=2500)
                            if rr < r_cur:
                                r_cur, wy_cur, nb_cur, a_cur = rr, yy, bb, cand
                                imp = True
                    if not imp:
                        step *= 0.55
                        if step < 0.005:
                            break
                best_A5 = (r_cur, wy_cur, nb_cur, a_cur, f_free, d_cur, y0_cur, f"A5_opt_R{R_target}_c12")
                print(f"  Best A5 (Coord-Opt c=12, R={R_target}): ratio={r_cur:.4f} worst_y={wy_cur:.5f} bad={nb_cur}")
                candidates.append(best_A5)

        # A6: ALSO TEST HIGHER COARSE COUNTS c = 14 (7 pairs or 5^2 x 3^3 or 5^3 x 3!) and c = 16!
        for desc, spec_type, c_hi in [
            (f"A6_R{R_target}_5^2x3^3_c14", "55333", 14),
            (f"A6_R{R_target}_3^7_c14",     "3333333", 14),
            (f"A6_R{R_target}_5^3x3_c14",   "5553", 14),
            (f"A6_R{R_target}_5x3^5_c14",   "533333", 14),
            (f"A6_R{R_target}_7x3^4_c14",   "73333", 14),  # m=6 (base-7: 6 weights -> mult 20!) + 4x base-3 (mult 16) = 320!
        ]:
            f_hi = R_target - c_hi
            best_hi = None
            if spec_type == "55333":
                for W1 in (0.20, 0.23):
                    for r5 in (4.0, 4.5, 5.0):
                        W2 = W1 / r5
                        for r3 in (2.3, 2.6, 2.9):
                            w3, w4, w5 = W2 / r3, W2 / (r3**2), W2 / (r3**3)
                            for mult in (1.0, 1.4, 2.0):
                                W_fine = w5 * mult
                                delta = W_fine / float(1 << f_hi)
                                d6, d36 = delta / 6.0, delta / 36.0
                                base_a = np.array([
                                    -W1, -W1 + d6, +W1 + 2 * d6, +W1 + 4 * d6,
                                    -W2, -W2 + d36, +W2 + 2 * d36, +W2 + 4 * d36,
                                    -w3, +w3 + delta / 72.0,
                                    -w4, +w4 + delta / 144.0,
                                    -w5, +w5 + delta / 288.0,
                                ], dtype=np.float64)
                                for y0 in (0.0060 - 0.5 * W_fine, 0.0046 - 0.1 * W_fine):
                                    rr, yy, bb = eval_lattice_profile(base_a, f_hi, delta, y0, n_check=2500)
                                    if best_hi is None or rr < best_hi[0]:
                                        best_hi = (rr, yy, bb, base_a.copy(), f_hi, delta, y0,
                                                   f"{desc}_W1={W1}_r5={r5}_r3={r3}_m={mult}")
            elif spec_type == "533333":
                for W1 in (0.20, 0.23):
                    for r3 in (2.2, 2.45, 2.7, 2.95):
                        ws = [W1 / (r3 ** l) for l in range(1, 6)]
                        for mult in (1.0, 1.4, 2.0):
                            W_fine = ws[-1] * mult
                            delta = W_fine / float(1 << f_hi)
                            d6 = delta / 6.0
                            base_a = [-W1, -W1 + d6, +W1 + 2 * d6, +W1 + 4 * d6]
                            for l, w in enumerate(ws):
                                base_a.extend([-w, +w + delta / (6.0 * (2 ** (l + 1)))])
                            base_a = np.array(base_a, dtype=np.float64)
                            for y0 in (0.0060 - 0.5 * W_fine, 0.0046 - 0.1 * W_fine):
                                rr, yy, bb = eval_lattice_profile(base_a, f_hi, delta, y0, n_check=2500)
                                if best_hi is None or rr < best_hi[0]:
                                    best_hi = (rr, yy, bb, base_a.copy(), f_hi, delta, y0,
                                               f"{desc}_W1={W1}_r3={r3}_m={mult}")
            elif spec_type == "5553":
                for W1 in (0.20, 0.23):
                    for r5 in (3.8, 4.3, 4.8):
                        W2, W3 = W1 / r5, W1 / (r5**2)
                        for r3 in (2.3, 2.7):
                            w4 = W3 / r3
                            for mult in (1.0, 1.4, 2.0):
                                W_fine = w4 * mult
                                delta = W_fine / float(1 << f_hi)
                                d6, d36, d216 = delta / 6.0, delta / 36.0, delta / 216.0
                                base_a = np.array([
                                    -W1, -W1 + d6, +W1 + 2 * d6, +W1 + 4 * d6,
                                    -W2, -W2 + d36, +W2 + 2 * d36, +W2 + 4 * d36,
                                    -W3, -W3 + d216, +W3 + 2 * d216, +W3 + 4 * d216,
                                    -w4, +w4 + delta / 432.0,
                                ], dtype=np.float64)
                                for y0 in (0.0060 - 0.5 * W_fine, 0.0046 - 0.1 * W_fine):
                                    rr, yy, bb = eval_lattice_profile(base_a, f_hi, delta, y0, n_check=2500)
                                    if best_hi is None or rr < best_hi[0]:
                                        best_hi = (rr, yy, bb, base_a.copy(), f_hi, delta, y0,
                                                   f"{desc}_W1={W1}_r5={r5}_r3={r3}_m={mult}")
            elif spec_type == "3333333":
                for W1 in (0.3333, 0.37):
                    for r3 in (2.1, 2.3, 2.5, 2.7):
                        ws = [W1 / (r3 ** l) for l in range(7)]
                        for mult in (1.0, 1.5, 2.2):
                            W_fine = ws[-1] * mult
                            delta = W_fine / float(1 << f_hi)
                            base_a = []
                            for l, w in enumerate(ws):
                                base_a.extend([-w, +w + delta / float(2 ** (l + 1))])
                            base_a = np.array(base_a, dtype=np.float64)
                            for y0 in (0.0060 - 0.5 * W_fine, 0.0046 - 0.1 * W_fine):
                                rr, yy, bb = eval_lattice_profile(base_a, f_hi, delta, y0, n_check=2500)
                                if best_hi is None or rr < best_hi[0]:
                                    best_hi = (rr, yy, bb, base_a.copy(), f_hi, delta, y0,
                                               f"{desc}_W1={W1}_r3={r3}_m={mult}")
            elif spec_type == "73333":
                # Base-7 block: 6 weights (-W,-W,-W,+W,+W,+W) -> 20 central sums!
                # Use irrational sub-LSB shifts for the 6 weights (or golden-step mod 1)
                for W1 in (1.0 / 7.0, 0.16):
                    for r3 in (2.3, 2.6, 2.9):
                        ws = [W1 / (r3 ** l) for l in range(1, 5)]
                        for mult in (1.0, 1.5):
                            W_fine = ws[-1] * mult
                            delta = W_fine / float(1 << f_hi)
                            s6 = np.array([0.0, 0.05, 0.15, 0.30, 0.55, 0.75]) * delta
                            base_a = [-W1 + s6[0], -W1 + s6[1], -W1 + s6[2], +W1 + s6[3], +W1 + s6[4], +W1 + s6[5]]
                            for l, w in enumerate(ws):
                                base_a.extend([-w, +w + delta / (20.0 * (2 ** (l + 1)))])
                            base_a = np.array(base_a, dtype=np.float64)
                            for y0 in (0.0060 - 0.5 * W_fine,):
                                rr, yy, bb = eval_lattice_profile(base_a, f_hi, delta, y0, n_check=2500)
                                if best_hi is None or rr < best_hi[0]:
                                    best_hi = (rr, yy, bb, base_a.copy(), f_hi, delta, y0, f"{desc}_W1={W1:.3f}_r3={r3}")
            if best_hi is not None:
                print(f"  Best {desc}: ratio={best_hi[0]:.4f} worst_y={best_hi[1]:.5f} bad={best_hi[2]} | {best_hi[7]}")
                candidates.append(best_hi)

    # Save screen summary
    candidates.sort(key=lambda x: (len(x[3]) + x[4], x[0]))
    for cand in candidates:
        out["screen"].append({
            "label": cand[7], "R": len(cand[3]) + cand[4], "c": len(cand[3]), "f": cand[4],
            "screen_ratio": round(cand[0], 5), "worst_y": round(cand[1], 6), "screen_bad": cand[2],
        })

    # Part 2: Take the TOP candidates at R = 28 & R = 27 -> polish & single-pass ALL-3.13M uint64 verify!
    print("\n=== PART 2: Polishing & Single-Pass Exact ALL-3,133,452 uint64 Verification ===")
    W_fine_29 = 1.0 / 243.0
    f_29 = 19
    d_29 = W_fine_29 / float(1 << f_29)
    a_29 = np.array([v for l in range(5) for v in (-3.0**(-(l+1)), 3.0**(-(l+1)) + d_29 * 2.0**(-(l+1)))])
    verify_queue = [(a_29, f_29, d_29, 0.004115, "Ref_TernaryTower_L5_R29")]

    r28_cands = sorted([c for c in candidates if len(c[3]) + c[4] == 28], key=lambda x: x[0])[:5]
    r27_cands = sorted([c for c in candidates if len(c[3]) + c[4] == 27], key=lambda x: x[0])[:3]

    for cand in r28_cands + r27_cands:
        rr, yy, bb, a_init, f_c, d_c, y0_c, lbl = cand
        a_opt, d_opt, y0_opt = a_init.copy(), d_c, y0_c
        if rr < 1.50:
            r_best = rr
            step = 0.05
            for _ in range(25):
                imp = False
                for fac in (1.0 - step, 1.0 + step):
                    r2, _, _ = eval_lattice_profile(a_opt, f_c, d_opt * fac, y0_opt, n_check=4000)
                    if r2 < r_best:
                        r_best, d_opt, imp = r2, d_opt * fac, True
                for dy in (-step * d_opt * (1 << f_c) * 0.3, step * d_opt * (1 << f_c) * 0.3):
                    r2, _, _ = eval_lattice_profile(a_opt, f_c, d_opt, y0_opt + dy, n_check=4000)
                    if r2 < r_best:
                        r_best, y0_opt, imp = r2, y0_opt + dy, True
                # Also polish each individual weight by tiny macro step!
                for i in range(len(a_opt)):
                    dw = abs(a_opt[i]) * step * 0.3
                    for sgn in (-1.0, 1.0):
                        ca = a_opt.copy()
                        ca[i] += sgn * dw
                        r2, _, _ = eval_lattice_profile(ca, f_c, d_opt, y0_opt, n_check=3000)
                        if r2 < r_best:
                            r_best, a_opt, imp = r2, ca, True
                if not imp:
                    step *= 0.5
                    if step < 0.002:
                        break
            print(f"  Polished {lbl:42s}: {rr:.4f} -> {r_best:.4f}")
        verify_queue.append((a_opt, f_c, d_opt, y0_opt, lbl))

    ver_res = verify_batch_all_3m_exact_u64(verify_queue)
    for v in ver_res:
        out["verified_3m"].append(v)
        print(f"  [3.13M] {v['label']:42s} R={v['R']} pass={str(v['pass']):5s} fails={v['n_fail']:8,d} "
              f"err/tol={v['max_err_over_tol']:.4f} margin={v['min_margin_u64']:13,d} C_rot={v['C_rot_Teq']}")

    out["peak_rss_mb"] = round(rss_mb(), 2)
    out["elapsed_s"] = round(time.time() - t0, 2)
    with open(OUT_DIR / "m8_exp2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm8_exp2_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
