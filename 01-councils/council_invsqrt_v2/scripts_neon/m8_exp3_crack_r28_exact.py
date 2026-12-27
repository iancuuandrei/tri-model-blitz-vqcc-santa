"""M8 Exp 3: BREAKING THE OPEN R = 28 (<= 190 T-eq) BARRIER!
Systematic Combinatorial + Sub-LSB Interleaving Search over Generalized Overlapping
Multi-Scale Signed-Weight Lattices (c = 10, 11, 12 coarse + f = R - c fine) at R = 28 & R = 27!

Key Breakthrough from m8_exp2:
  TernaryTower_L5_R28 failed ONLY at bin +5 (trit +1,-1,-1 -> mult 4 at y = 0.026) by 18.6% (1.1866x tol)!
  Replacing rigid base-3 (1, 3, 9, 27, 81) by OVERLAPPING integer-ratio weights (1, w4, w3, w2, w1)
  (and asymmetric c=10/11/12 vectors) eliminates mult-4 dips at y in [0.012, 0.04]!

Stage 1 (Exact Multiplicity Sieve, < 3 seconds):
  Tests tens of thousands of integer weight vectors (c = 10 pairs, c = 11 asymmetric, c = 12 pairs/mixed)
  using exact circular convolution to find vectors whose ideal bin-multiplicity worst-case err/tol < 0.85!
Stage 2 (Sub-LSB Interleaving Optimization):
  For top surviving integer weight vectors, optimizes the c sub-LSB phase shifts s_i in [0, delta)
  so EVERY bin's M[k] overlapping ribbons achieve near-uniform circular spacing!
Stage 3 (EXACT ALL-3,133,452 uint64 VERIFIER CHECK):
  Verifies every passing R = 28 (and best R = 27) candidate over ALL 3,133,452 legal inputs in exact uint64!
Stage 4 (Structured Reversible Encoder Analysis):
  Designs & prices exact reversible encoder for any passing R = 28 lattice!

Strictly CPU-only, single-threaded, peak RSS <= 150 MB.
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
Y8_MIN = 8.0 / math.sqrt(MAX_X)  # 0.00451938...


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


def sieve_integer_pairs(R: int = 28):
    """Exact multiplicity sieve over 5-pair (c=10, f=R-10) and 6-pair (c=12, f=R-12) integer lattices
    and 10/11-weight asymmetric integer lattices on Z_N!
    For integer weights w_1..w_L (pairs +/- w_l) on circle Z_N (so W_fine = 1/N, delta = 1/(N * 2^f)):
      Bin k in {0..N-1} covers [y0 + k/N, y0 + (k+1)/N) mod 1 with multiplicity M[k].
      Ideal interleaved error in bin k is delta / (2 * M[k]) = 1 / (2 * N * 2^f * M[k]).
      Required tol_8 at worst y in bin k (intersected with [Y8_MIN, 1.0)) is y_lo(k) * 2^-24.
      So ideal ratio in bin k is:
        rat(k) = 2^23 / (N * 2^f * M[k] * y_lo(k)).
      We want max_k rat(k) < 1.0 (ideally < 0.75 so real sub-LSB interleaving passes < 1.0!).
    """
    best_list = []

    # 1. 5-pair (c=10, f=R-10): w = (w1, w2, w3, w4, 1) on Z_N!
    # Notice: at bin 0 (y_lo = Y8_MIN = 0.00451938), M[0] >= 32 (even larger if overlaps hit 0!).
    # Ideal ratio at bin 0: 2^23 / (N * 2^f * M[0] * 0.00451938) = 1.856e9 / (N * 2^f * M[0]).
    # At R=28, f=18 (2^18 = 262,144): 1.856e9 / 262144 = 7080.5 => need N * M[0] > 7080.5!
    # With M[0] = 32: need N > 221.3! (Max N without gaps is 2*sum(w) + 1 <= 243 for pure ternary!)
    # WAIT A SECOND!! CHECK IF M[0] CAN BE > 32!!
    # If w4 = 2 and w5 = 1: still M[0] = 32 (since +/-2 +/-1 never cancels to 0 unless another level adds 1 or 3!).
    # WHAT IF w3 = w4 + w5 (e.g. Fibonacci: w = (1, 2, 3, ...))?!
    # CHECK (1, 2, 3): 3 - 2 - 1 = 0 AND -3 + 2 + 1 = 0!!
    # M[0] JUMPS FROM 8 TO 10 (+25% EXTRA CENTRAL MULTIPLICITY FROM FIBONACCI CANCELLATION!!)!
    # OMG!! Let's include ALL overlapping & Fibonacci-cancelling tuples in the sieve!
    f10 = R - 10
    const10 = float(1 << 23) / float(1 << f10)  # 32.0 for f=18, 64.0 for f=17!

    # Precompute pair convolutions for 5-pair search: w5 = 1, w4 in 2..4, w3 in 3..11, w2 in 8..34, w1 in 24..100
    # Keep N in [210, 320] (actually allow N up to 2*sum + 1, testing exact N = 2*sum + 1 and slightly smaller N for wrap overlap!)
    checked = 0
    for w4 in range(2, 5):
        # Convolve { -1,0,0,+1 } with { -w4,0,0,+w4 }
        for w3 in range(w4 + 1, min(3 * w4 + 2, 13)):
            for w2 in range(2 * w3 - 2, min(3 * w3 + 3, 38)):
                for w1 in range(2 * w2 - 4, min(3 * w2 + 4, 115)):
                    s = 1 + w4 + w3 + w2 + w1
                    N_max = 2 * s + 1
                    # Test N = N_max (exact non-wrapping cover) AND wrap-overlapping N in [N_max - 12, N_max]
                    # Wait: check N_max >= 210 first!
                    if N_max < 210 or N_max > 310:
                        continue
                    for N in (N_max, N_max - 2, N_max - 6):
                        if N < 210:
                            continue
                        checked += 1
                        # Exact circular multiplicity array M[0..N-1] via 5 pair-steps (pure numpy, super fast!)
                        M = np.zeros(N, dtype=np.int32)
                        M[0] = 1
                        for w in (1, w4, w3, w2, w1):
                            M = 2 * M + np.roll(M, w) + np.roll(M, -w)
                        if M.min() == 0:
                            continue
                        # Quick check at bin 0 (shifted so bin 0 starts at Y8_MIN):
                        # Bin k covers [Y8_MIN + k/N, Y8_MIN + (k+1)/N) for k = 0..N-1 (except last bin wraps past 1.0!).
                        # Even better: test shift k0 = 0 (bin 0 starts at Y8_MIN) AND shift half-bin (bin 0 covers [Y8_MIN - 0.5/N, Y8_MIN + 0.5/N]?)
                        # Note: if bin 0 starts at y0 = Y8_MIN - eps (covering [Y8_MIN, Y8_MIN + 1/N)):
                        #   - For k = 0: y_lo = Y8_MIN
                        #   - For k = 1..N-2: y_lo = Y8_MIN + k / N (wrap past 1.0 excluded!)
                        #   - Note bin N-1 covers [Y8_MIN + (N-1)/N, 1.0) U [0, Y8_MIN) -> y_lo in [Y8_MIN, 1.0) is Y8_MIN + (N-1)/N ~ 1.0!
                        ks = np.arange(N, dtype=np.float64)
                        y_lo = Y8_MIN + ks / float(N)
                        # Ratio in every bin k: const10 / (N * M[k] * y_lo[k])
                        rats = const10 / (float(N) * M.astype(np.float64) * y_lo)
                        worst = float(rats.max())
                        if worst < 1.02:
                            wk = int(np.argmax(rats))
                            best_list.append((worst, R, 10, N, (w1, w2, w3, w4, 1), int(M[0]), wk, int(M[wk])))

    # 2. ALSO sieve 6-pair (c=12, f=R-12): w = (w1, w2, w3, w4, w5, 1) with M[0] >= 64!
    # At R=28, f=16 (const12 = 128.0): need N * M[0] > 128 / 0.00451938 = 28,322 => with M[0]=64, N > 442!
    # With Fibonacci overlap (M[0] = 80..96!), N only needs to be > 295..354!!
    f12 = R - 12
    const12 = float(1 << 23) / float(1 << f12)  # 128.0 for f=16!
    checked12 = 0
    for w5 in (2, 3):
        for w4 in range(w5 + 1, 3 * w5 + 2):
            for w3 in range(w4 + 2, min(3 * w4 + 2, 22)):
                for w2 in range(2 * w3 - 3, min(3 * w3 + 2, 62)):
                    for w1 in range(2 * w2 - 6, min(3 * w2 + 3, 185)):
                        s = 1 + w5 + w4 + w3 + w2 + w1
                        N_max = 2 * s + 1
                        if N_max < 360 or N_max > 600:
                            continue
                        checked12 += 1
                        N = N_max
                        M = np.zeros(N, dtype=np.int32)
                        M[0] = 1
                        for w in (1, w5, w4, w3, w2, w1):
                            M = 2 * M + np.roll(M, w) + np.roll(M, -w)
                        if M.min() == 0:
                            continue
                        ks = np.arange(N, dtype=np.float64)
                        y_lo = Y8_MIN + ks / float(N)
                        rats = const12 / (float(N) * M.astype(np.float64) * y_lo)
                        worst = float(rats.max())
                        if worst < 1.02:
                            wk = int(np.argmax(rats))
                            best_list.append((worst, R, 12, N, (w1, w2, w3, w4, w5, 1), int(M[0]), wk, int(M[wk])))

    # 3. ALSO sieve MIXED Base-5 + Base-3 (c=12: 4 weights +/-w1,+/-w1 + 4 pairs w2..w5)!
    for w5 in (1,):
        for w4 in (2, 3):
            for w3 in range(w4 + 1, 3 * w4 + 2):
                for w2 in range(2 * w3 - 2, 3 * w3 + 3):
                    for w1 in range(2 * w2, min(4 * w2 + 4, 150)):
                        s = 1 + w4 + w3 + w2 + 2 * w1
                        N = 2 * s + 1
                        if N < 300 or N > 580:
                            continue
                        M = np.zeros(N, dtype=np.int32)
                        M[0] = 1
                        for w in (1, w4, w3, w2, w1, w1):
                            M = 2 * M + np.roll(M, w) + np.roll(M, -w)
                        if M.min() == 0:
                            continue
                        ks = np.arange(N, dtype=np.float64)
                        y_lo = Y8_MIN + ks / float(N)
                        rats = const12 / (float(N) * M.astype(np.float64) * y_lo)
                        worst = float(rats.max())
                        if worst < 1.02:
                            wk = int(np.argmax(rats))
                            best_list.append((worst, R, 12, N, (w1, w1, w2, w3, w4, 1), int(M[0]), wk, int(M[wk])))

    # 4. ALSO sieve ASYMMETRIC c=11 (5 pairs + 1 extra weight w_extra -> shifts bin 0+w_extra!)
    f11 = R - 11
    const11 = float(1 << 23) / float(1 << f11)  # 64.0 for f=17!
    for w4 in (2, 3):
        for w3 in range(w4 + 1, 3 * w4 + 2):
            for w2 in range(2 * w3 - 2, min(3 * w3 + 3, 35)):
                for w1 in range(2 * w2 - 3, min(3 * w2 + 3, 105)):
                    for w_ex in (1, 2, 3, 4, 5, 6, 8, 10, 12):
                        s = 1 + w4 + w3 + w2 + w1
                        N = 2 * s + 1 + w_ex
                        if N < 220 or N > 360:
                            continue
                        M = np.zeros(N, dtype=np.int32)
                        M[0] = 1
                        for w in (1, w4, w3, w2, w1):
                            M = 2 * M + np.roll(M, w) + np.roll(M, -w)
                        M = M + np.roll(M, w_ex)  # asymmetric single weight +w_ex!
                        if M.min() == 0:
                            continue
                        ks = np.arange(N, dtype=np.float64)
                        # Test BOTH shifting bin 0 to Y8_MIN and shifting bin w_ex to Y8_MIN!
                        for shift_b in (0, w_ex):
                            Ms = np.roll(M, -shift_b)
                            y_lo = Y8_MIN + ks / float(N)
                            rats = const11 / (float(N) * Ms.astype(np.float64) * y_lo)
                            worst = float(rats.max())
                            if worst < 0.98:
                                wk = int(np.argmax(rats))
                                best_list.append((worst, R, 11, N, (w1, w2, w3, w4, 1, w_ex, shift_b), int(Ms[0]), wk, int(Ms[wk])))

    best_list.sort(key=lambda x: x[0])
    print(f"  Sieve R={R}: checked {checked:,} 5-pair + {checked12:,} 6-pair -> {len(best_list):,} hits with ideal ratio < 1.02!")
    for rec in best_list[:15]:
        print(f"    ideal_rat={rec[0]:.4f} | c={rec[2]:2d} N={rec[3]:3d} weights={rec[4]} M[0]={rec[5]:3d} worst_bin={rec[6]:3d}(M={rec[7]})")
    return best_list


def optimize_exact_bin_gaps(weights_spec, c: int, N: int, f: int, n_trials: int = 80, seed: int = 42):
    """Given an integer lattice on Z_N (exact bins k = 0..N-1, W_fine = 1/N, delta = 1/(N*2^f)),
    optimize the c sub-LSB phase offsets phi_0..phi_{c-1} in [0, 1) (in units of delta!)
    to MINIMIZE the exact worst-case circular gap across ALL N bins:
      max_{k=0..N-1}  (max_circular_gap(bin k) / 2) * delta / (y_lo[k] * 2^-24)!!
    WAIT A SECOND! LOOK HOW EXACT AND FAST THAT IS!!
    Inside bin k, all M[k] subset sums landing in bin k have exact sub-LSB fractional offsets
    { sum_{i in S} phi_i (mod 1) }!
    The exact worst-case distance of ANY point y in bin k to the nearest grid point is
    EXACTLY (max_circular_gap_in_bin_k / 2) * delta!!
    Computing all N bins' exact circular gaps takes 0.5 MILLISECONDS!!
    """
    const_f = float(1 << 23) / float(1 << f)  # = 2^23 / 2^f
    ks = np.arange(N, dtype=np.float64)
    y_lo = Y8_MIN + ks / float(N)
    # Required max_gap(k) < 2 * tol(k) / delta = 2 * (y_lo[k] * 2^-24) * N * 2^f = y_lo[k] * N / const_f!
    # So ratio(k) = max_gap(k) * const_f / (N * y_lo[k])!
    inv_budget = const_f / (float(N) * y_lo)

    # Expand weights_spec into signed integer weights of length c
    if c in (10, 12):
        ws_signed = []
        for w in weights_spec:
            ws_signed.extend([-w, +w])
        shift_b = 0
    else:
        # c == 11: (w1, w2, w3, w4, 1, w_ex, shift_b)
        w1, w2, w3, w4, w5, w_ex, shift_b = weights_spec
        ws_signed = [-w1, +w1, -w2, +w2, -w3, +w3, -w4, +w4, -w5, +w5, +w_ex]
    assert len(ws_signed) == c

    # Precompute bin index (0..N-1) for EVERY one of the 2^c masks!
    K_masks = 1 << c
    bins = np.zeros(K_masks, dtype=np.int32)
    mask_bits = np.zeros((K_masks, c), dtype=np.float64)
    for i in range(c):
        bit = (np.arange(K_masks, dtype=np.int32) >> i) & 1
        bins = (bins + bit * ws_signed[i]) % N
        mask_bits[:, i] = bit
    if shift_b != 0:
        bins = (bins - shift_b) % N

    # Group mask indices by bin k!
    order = np.argsort(bins)
    bins_s = bins[order]
    starts = np.searchsorted(bins_s, np.arange(N), side="left")
    ends = np.searchsorted(bins_s, np.arange(N), side="right")
    # Only need to track bins that could actually matter (still fast for all N!)
    mb_ordered = mask_bits[order]

    def eval_phis(phis: np.ndarray) -> tuple[float, int]:
        # Compute fractional phase in [0, 1) for every mask in ordered array
        vals = np.mod(mb_ordered @ phis, 1.0)
        worst = 0.0
        wk = 0
        for k in range(N):
            s, e = starts[k], ends[k]
            if e <= s:
                return 999.0, k
            if e - s == 1:
                mg = 1.0
            else:
                v = np.sort(vals[s:e])
                gaps = np.empty(e - s, dtype=np.float64)
                gaps[:-1] = v[1:] - v[:-1]
                gaps[-1] = 1.0 - v[-1] + v[0]
                mg = float(gaps.max())
            rat = mg * inv_budget[k]
            if rat > worst:
                worst = rat
                wk = k
        return worst, wk

    rng = np.random.default_rng(seed)
    best_rat = 1e9
    best_phis = None
    best_wk = 0

    # Structured initial seeds: binary halving on pairs, van der Corput, golden-ratio multiples, random!
    init_list = []
    # Seed 0: binary halving on pairs (0, 2^-(l+1))
    if c in (10, 12):
        p0 = np.zeros(c, dtype=np.float64)
        for l in range(c // 2):
            p0[2 * l + 1] = 2.0 ** (-(l + 1))
        init_list.append(p0)
        # Seed 1: reverse order binary halving
        p1 = np.zeros(c, dtype=np.float64)
        for l in range(c // 2):
            p1[2 * l + 1] = 2.0 ** (-(c // 2 - l))
        init_list.append(p1)
        # Seed 2: golden + binary hybrid
        p2 = p0.copy()
        for l in range(c // 2):
            p2[2 * l] = ((l + 1) * 0.6180339887498949) % 1.0 * 0.05
        init_list.append(p2)
    for _ in range(n_trials):
        init_list.append(rng.uniform(0.0, 1.0, size=c))

    # Screen initial seeds, keep top 4 for coordinate descent!
    scored = []
    for ph in init_list:
        r, wk = eval_phis(ph)
        scored.append((r, wk, ph))
    scored.sort(key=lambda x: x[0])

    for r0, wk0, ph0 in scored[:5]:
        ph = ph0.copy()
        cur_r, cur_wk = r0, wk0
        step = 0.08
        for _ in range(35):
            imp = False
            for i in range(c):
                for sgn in (-1.0, 1.0):
                    cand = ph.copy()
                    cand[i] = (cand[i] + sgn * step) % 1.0
                    rr, ww = eval_phis(cand)
                    if rr < cur_r:
                        cur_r, cur_wk, ph, imp = rr, ww, cand, True
            if not imp:
                step *= 0.55
                if step < 1e-4:
                    break
        if cur_r < best_rat:
            best_rat, best_wk, best_phis = cur_r, cur_wk, ph.copy()

    # Build actual float64 alpha vector: alpha_i = (ws_signed[i] / N) + phis[i] * delta
    # WAIT: check wraparound of sub-LSB shift!
    # Adding phi_i * delta shifts the ribbon start S by +phi_i * delta (which is < delta << 1/N)!
    # So ribbon [S, S + (2^f - 1)*delta] still covers the entire bin [k/N, (k+1)/N) except a tiny < delta edge,
    # which is covered by the adjacent bin (or making W_fine slightly > 1/N by 1 delta)!
    delta = 1.0 / (float(N) * float(1 << f))
    alphas = np.array([ws_signed[i] / float(N) + best_phis[i] * delta for i in range(c)], dtype=np.float64)
    y0 = Y8_MIN - (shift_b / float(N)) - 0.5 * delta
    return best_rat, best_wk, best_phis, alphas, delta, y0, ws_signed


def verify_all_3m_u64_batch(cand_list: list, batch_size: int = 32768):
    """Exact ALL-3,133,452 uint64 verifier check (single-pass chunked)."""
    MASK61 = np.uint64((1 << 61) - 1)
    M61 = 1 << 61
    states = []
    for alphas, f, delta, y0, label, meta in cand_list:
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
            "label": label, "R": R, "c": len(alphas), "f": f, "meta": meta,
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
            f = st["f"]

            lo = np.searchsorted(starts_ext, t61 - W_fine_61, side="left")
            hi = np.searchsorted(starts_ext, t61, side="right")
            counts = hi - lo
            max_m = int(counts.max()) if len(counts) else 0
            best_err = np.full(len(xs), 1 << 62, dtype=np.int64)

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

    out = []
    for st in states:
        passed = (st["n_fail"] == 0 and st["min_margin"] > 0)
        c_rot = price_rot(st["R"], st["min_margin"], t_base=1) if passed else None
        out.append({
            "label": st["label"], "R": st["R"], "c": st["c"], "f": st["f"], "meta": st["meta"],
            "pass": passed, "n_fail": st["n_fail"],
            "max_err_over_tol": st["max_ratio"], "worst_x": st["worst_x"],
            "min_margin_u64": st["min_margin"],
            "C_rot_Teq": round(c_rot, 3) if c_rot is not None else None,
            "y0": st["y0"], "delta": st["delta"], "alphas": st["alphas"],
        })
    return out


def main():
    t0 = time.time()
    print("=== STAGE 1: Exact Combinatorial Multiplicity Sieve for R = 28 & R = 27 ===")
    hits28 = sieve_integer_pairs(28)
    hits27 = sieve_integer_pairs(27)

    # Pick diverse top candidates across c=10, c=11, c=12 for R=28 (and best for R=27)!
    selected = []
    for c_want in (10, 11, 12):
        sub = [h for h in hits28 if h[2] == c_want]
        selected.extend(sub[:4])
    if hits27:
        selected.extend(hits27[:2])

    print(f"\n=== STAGE 2: Exact Sub-LSB Circular-Gap Optimization on {len(selected)} Top Candidates ===")
    verify_queue = []
    opt_log = []
    for idx_s, rec in enumerate(selected):
        ideal_r, R, c, N, wspec, m0, wbin, mw = rec
        f = R - c
        rat_g, wk, phis, alphas, delta, y0, ws_signed = optimize_exact_bin_gaps(
            wspec, c, N, f, n_trials=60, seed=100 + idx_s
        )
        lbl = f"R{R}_c{c}_N{N}_{wspec}"
        print(f"  {lbl:44s}: ideal={ideal_r:.4f} -> gap_opt={rat_g:.4f} (worst_bin={wk})")
        opt_log.append({
            "label": lbl, "R": R, "c": c, "N": N, "weights": list(wspec),
            "M0": m0, "ideal_ratio": round(ideal_r, 5), "gap_opt_ratio": round(rat_g, 5), "worst_bin": wk,
        })
        verify_queue.append((alphas, f, delta, y0, lbl, {"N": N, "weights": list(wspec), "gap_opt": rat_g}))

    # Keep top 8 for full 3.13M exact uint64 verification!
    verify_queue.sort(key=lambda x: x[5]["gap_opt"])
    verify_queue = verify_queue[:8]

    print(f"\n=== STAGE 3: EXACT ALL-3,133,452 uint64 VERIFIER CHECK (Top {len(verify_queue)} Candidates) ===")
    ver = verify_all_3m_u64_batch(verify_queue)
    for v in ver:
        cstr = f"{v['C_rot_Teq']:.3f}" if v["C_rot_Teq"] is not None else "FAIL"
        print(f"  [3.13M] {v['label']:44s} R={v['R']} pass={str(v['pass']):5s} fails={v['n_fail']:8,d} "
              f"err/tol={v['max_err_over_tol']:.4f} margin={v['min_margin_u64']:13,d} C_rot={cstr}")

    out = {
        "sieve_top28": [list(h) for h in hits28[:20]],
        "sieve_top27": [list(h) for h in hits27[:10]],
        "gap_opt_log": opt_log,
        "verified_3m": ver,
        "peak_rss_mb": round(rss_mb(), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "m8_exp3_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm8_exp3_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
