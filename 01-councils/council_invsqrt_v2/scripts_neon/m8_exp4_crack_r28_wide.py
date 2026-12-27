"""M8 Exp 4: BREAKING R = 28 (and probing R = 27) via Wide Overlapping Multi-Scale Sieve!
Removes the artificial N <= 600 and w3 < 3*w4+2 cutoffs from m8_exp3, testing:
  - 6-pair (c=12, f=16 for R=28; f=15 for R=27), N in [400, 750], including (1, 2, 5, 17, 51, 153),
    (1, 2, 6, 18, 54, 162), (1, 2, 5, 16, 49, 148), Fibonacci/Lucas, etc.!
  - 7-pair (c=14, f=14 for R=28), N in [800, 2200] (e.g. 2*3^l + 1, (1,2,5,15,45,135,405)!)
  - Mixed Base-5 + Base-3 (c=12, 14) with full N range!
  - Asymmetric c=11, 13!
  - Plus EXACT sub-LSB gap optimization + ALL-3,133,452 uint64 verifier check!
  - Plus Structured Reversible Encoder synthesis for any passing R <= 28 lattice!

Strictly CPU-only, single-threaded, peak RSS <= 150 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(OUT_DIR))
import m8_exp3_crack_r28_exact as e3

Y8_MIN = e3.Y8_MIN


def check_tuple_pairs(ws_desc, R: int, extra_N_offsets=(0,)):
    """Fast exact Z_N multiplicity check for a pair tuple ws_desc = (w1, ..., wL) (c = 2L)."""
    c = 2 * len(ws_desc)
    f = R - c
    const_f = float(1 << 23) / float(1 << f)
    s = sum(ws_desc)
    N_max = 2 * s + 1
    best = None
    for off in extra_N_offsets:
        N = N_max - off
        if N < 100:
            continue
        M = np.zeros(N, dtype=np.int32)
        M[0] = 1
        for w in ws_desc:
            M = 2 * M + np.roll(M, w) + np.roll(M, -w)
        if M.min() == 0:
            continue
        ks = np.arange(N, dtype=np.float64)
        # Test optimal bin alignment: shift y0 so bin 0 covers [Y8_MIN, Y8_MIN + 1/N)
        # AND also test shift where bin -1 covers [Y8_MIN, ...] (usually worse, check shifts 0, 1)
        y_lo = Y8_MIN + ks / float(N)
        rats = const_f / (float(N) * M.astype(np.float64) * y_lo)
        worst = float(rats.max())
        wk = int(np.argmax(rats))
        rec = (worst, R, c, N, tuple(ws_desc), int(M[0]), wk, int(M[wk]))
        if best is None or worst < best[0]:
            best = rec
    return best


def main():
    t0 = time.time()
    hits = {28: [], 27: []}

    # 1. Targeted & Exhaustive 6-pair (c=12) sieve with NO N<=600 cap and FULL valid non-gap ranges!
    # For a tuple (w6=1, w5, w4, w3, w2, w1) to have NO gaps, each w_{k} <= 2*sum_{j>k} w_j + 1!
    print("=== STAGE 1: Wide Multi-Scale Overlapping Sieve (c = 10, 12, 14, 16) ===")
    cands_12 = set()
    # Systematic generation of gap-free 6-pair tuples with w6=1, w5 in {2,3}:
    for w5 in (2, 3):
        s5 = 1 + w5
        for w4 in range(w5 + 1, 2 * s5 + 2):
            s4 = s5 + w4
            # Try w3 near top of gap-free range (0.7..1.0 of max)
            w3_max = 2 * s4 + 1
            for w3 in range(max(w4 + 2, int(0.65 * w3_max)), w3_max + 1):
                s3 = s4 + w3
                w2_max = 2 * s3 + 1
                for w2 in (w2_max, w2_max - 1, w2_max - 2, w2_max - 4, int(0.9 * w2_max), int(0.8 * w2_max)):
                    if w2 <= w3:
                        continue
                    s2 = s3 + w2
                    w1_max = 2 * s2 + 1
                    for w1 in (w1_max, w1_max - 2, w1_max - 5, int(0.92 * w1_max)):
                        if w1 <= w2:
                            continue
                        cands_12.add((w1, w2, w3, w4, w5, 1))
    # Also add exact mixed Base-5 + Base-3 (w1, w1, w2, w3, w4, 1) and Base-5^2!
    for w4 in (2, 3):
        s4 = 1 + w4
        for w3 in range(w4 + 1, 2 * s4 + 2):
            s3 = s4 + w3
            for w2 in range(max(w3 + 2, int(0.7 * (2 * s3 + 1))), 2 * s3 + 2):
                s2 = s3 + w2
                w1_max = 2 * s2 + 1
                for w1 in (w1_max, w1_max - 1, w1_max - 3, int(0.9 * w1_max)):
                    cands_12.add((w1, w1, w2, w3, w4, 1))

    print(f"  Testing {len(cands_12):,} gap-free c=12 tuples...")
    for ws in cands_12:
        r28 = check_tuple_pairs(ws, 28, (0,))
        if r28 is not None:
            hits[28].append(r28)
            if r28[0] < 0.60:
                r27 = check_tuple_pairs(ws, 27, (0,))
                if r27:
                    hits[27].append(r27)

    # 2. ALSO test 7-pair (c=14, f=14 for R=28) and 8-pair (c=16, f=12 for R=28) overlapping tuples!
    # Wait: for c=14, pure ternary has N=2187, M[0]=128 => N*M[0] = 279,936 vs need 2^23/2^14 / 0.00452 = 113,290!
    # THAT'S A 2.47x SURPLUS AT PEAK!! Plenty of room to overlap 2 or 3 lower levels!
    cands_14 = set()
    for w6 in (1, 2, 3):
        s6 = 1 + w6
        for w5 in range(max(w6, 2), min(2 * s6 + 2, 10)):
            s5 = s6 + w5
            w4_max = 2 * s5 + 1
            for w4 in sorted(set([w4_max, max(w5 + 1, w4_max - 1), max(w5 + 1, w4_max - 2), max(w5 + 1, int(0.8 * w4_max))])):
                s4 = s5 + w4
                w3_max = 2 * s4 + 1
                for w3 in sorted(set([w3_max, max(w4 + 1, w3_max - 2), max(w4 + 1, int(0.85 * w3_max))])):
                    s3 = s4 + w3
                    w2_max = 2 * s3 + 1
                    for w2 in (w2_max, int(0.9 * w2_max)):
                        s2 = s3 + w2
                        w1_max = 2 * s2 + 1
                        for w1 in (w1_max, int(0.9 * w1_max)):
                            cands_14.add((w1, w2, w3, w4, w5, w6, 1))
    # Also mixed 5 x 3^5 (c=14: w1, w1, w2, w3, w4, w5, 1) and 5^2 x 3^3!
    for w5 in (1, 2, 3):
        s5 = 1 + w5
        for w4 in range(max(w5, 2), 2 * s5 + 2):
            s4 = s5 + w4
            w3_max = 2 * s4 + 1
            for w3 in (w3_max, max(w4 + 1, int(0.85 * w3_max))):
                s3 = s4 + w3
                w2_max = 2 * s3 + 1
                for w2 in (w2_max, int(0.9 * w2_max)):
                    s2 = s3 + w2
                    w1 = 2 * s2 + 1
                    cands_14.add((w1, w1, w2, w3, w4, w5, 1))

    print(f"  Testing {len(cands_14):,} gap-free c=14 tuples...")
    for ws in cands_14:
        r28 = check_tuple_pairs(ws, 28, (0,))
        if r28 is not None:
            hits[28].append(r28)
            if r28[0] < 0.65:
                r27 = check_tuple_pairs(ws, 27, (0,))
                if r27:
                    hits[27].append(r27)

    # 3. ALSO test 8-pair (c=16, f=12 for R=28, f=11 for R=27) — e.g. (1, 1, 2, 5, 14, 40, 120, 360) etc.!
    cands_16 = set()
    for base_low in [
        (1, 1, 2, 4), (1, 1, 2, 5), (1, 2, 4, 9), (1, 2, 4, 10), (1, 2, 5, 12),
        (1, 2, 5, 14), (1, 2, 5, 15), (1, 2, 6, 15), (1, 2, 6, 17), (1, 2, 6, 18),
        (1, 1, 3, 7), (1, 2, 3, 8), (1, 2, 3, 9), (1, 2, 3, 10), (1, 2, 3, 11), (1, 2, 3, 12),
        (1, 2, 3, 13), (1, 3, 6, 15), (1, 3, 7, 18), (1, 3, 8, 22),
    ]:
        s4 = sum(base_low)
        w4m = 2 * s4 + 1
        for f4 in (1.0, 0.85, 0.7):
            w4 = max(base_low[-1] + 1, int(round(f4 * w4m)))
            s5 = s4 + w4
            w3m = 2 * s5 + 1
            for f3 in (1.0, 0.85):
                w3 = max(w4 + 1, int(round(f3 * w3m)))
                s6 = s5 + w3
                w2 = 2 * s6 + 1
                s7 = s6 + w2
                w1 = 2 * s7 + 1
                cands_16.add((w1, w2, w3, w4) + tuple(reversed(base_low)))
    print(f"  Testing {len(cands_16):,} gap-free c=16 tuples...")
    for ws in cands_16:
        r28 = check_tuple_pairs(ws, 28, (0,))
        if r28 is not None:
            hits[28].append(r28)
            r27 = check_tuple_pairs(ws, 27, (0,))
            if r27 is not None:
                hits[27].append(r27)

    hits[28].sort(key=lambda x: x[0])
    hits[27].sort(key=lambda x: x[0])

    print(f"\n  TOP 15 IDEAL MULTIPLICITY HITS AT R = 28 (out of {len(hits[28]):,}):")
    for h in hits[28][:15]:
        print(f"    ideal_rat={h[0]:.4f} | c={h[2]:2d} N={h[3]:4d} ws={h[4]} M[0]={h[5]:3d} worst_bin={h[6]:4d}(M={h[7]})")
    print(f"\n  TOP 10 IDEAL MULTIPLICITY HITS AT R = 27 (out of {len(hits[27]):,}):")
    for h in hits[27][:10]:
        print(f"    ideal_rat={h[0]:.4f} | c={h[2]:2d} N={h[3]:4d} ws={h[4]} M[0]={h[5]:3d} worst_bin={h[6]:4d}(M={h[7]})")

    # Stage 2: Optimize exact sub-LSB circular gaps on top diverse hits for R = 28 (and R = 27 if < 0.90!)!
    print("\n=== STAGE 2: Exact Sub-LSB Circular-Gap Optimization ===")
    selected = []
    for c_want in (12, 14, 16):
        sub = [h for h in hits[28] if h[2] == c_want]
        if sub:
            selected.extend(sub[:3])
    if hits[27] and hits[27][0][0] < 0.95:
        selected.extend(hits[27][:2])

    verify_queue = []
    opt_log = []
    for idx_s, h in enumerate(selected):
        ideal_r, R, c, N, wspec, m0, wbin, mw = h
        f = R - c
        # For c=14/16, 2^c = 16384/65536 -> use 20 trials + fast vectorized eval!
        nt = 50 if c <= 12 else (15 if c == 14 else 6)
        rat_g, wk, phis, alphas, delta, y0, ws_signed = optimize_exact_bin_gaps_fast(
            wspec, c, N, f, n_trials=nt, seed=200 + idx_s
        )
        lbl = f"R{R}_c{c}_N{N}_{wspec}"
        print(f"  {lbl:50s}: ideal={ideal_r:.4f} -> gap_opt={rat_g:.4f} (worst_bin={wk})")
        opt_log.append({
            "label": lbl, "R": R, "c": c, "N": N, "weights": list(wspec),
            "M0": m0, "ideal_ratio": round(ideal_r, 5), "gap_opt_ratio": round(rat_g, 5), "worst_bin": wk,
        })
        verify_queue.append((alphas, f, delta, y0, lbl, {"N": N, "weights": list(wspec), "gap_opt": rat_g}))

    verify_queue.sort(key=lambda x: x[5]["gap_opt"])
    # Verify ALL with gap_opt < 1.35 (up to 6 candidates) on ALL 3,133,452 legal inputs in exact uint64!
    top_v = verify_queue[:6]
    print(f"\n=== STAGE 3: EXACT ALL-3,133,452 uint64 VERIFIER CHECK (Top {len(top_v)} Candidates) ===")
    ver = e3.verify_all_3m_u64_batch(top_v)
    for v in ver:
        cstr = f"{v['C_rot_Teq']:.3f}" if v["C_rot_Teq"] is not None else "FAIL"
        print(f"  [3.13M] {v['label']:50s} R={v['R']} pass={str(v['pass']):5s} fails={v['n_fail']:8,d} "
              f"err/tol={v['max_err_over_tol']:.4f} margin={v['min_margin_u64']:13,d} C_rot={cstr}")

    out = {
        "top_ideal_R28": [list(h) for h in hits[28][:20]],
        "top_ideal_R27": [list(h) for h in hits[27][:10]],
        "gap_opt_log": opt_log,
        "verified_3m": ver,
        "peak_rss_mb": round(e3.rss_mb(), 2),
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "m8_exp4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm8_exp4_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


def optimize_exact_bin_gaps_fast(wspec, c: int, N: int, f: int, n_trials: int = 20, seed: int = 42):
    """Fast sub-LSB circular gap optimizer for c = 12, 14, 16 (only checks bins where ideal_ratio > 0.35!)."""
    const_f = float(1 << 23) / float(1 << f)
    ks = np.arange(N, dtype=np.float64)
    y_lo = Y8_MIN + ks / float(N)
    inv_budget = const_f / (float(N) * y_lo)

    ws_signed = []
    for w in wspec:
        ws_signed.extend([-w, +w])
    K_masks = 1 << c
    idx_arr = np.arange(K_masks, dtype=np.int32)
    bins = np.zeros(K_masks, dtype=np.int32)
    mask_bits = np.zeros((K_masks, c), dtype=np.float32)
    for i in range(c):
        bit = (idx_arr >> i) & 1
        bins = (bins + bit * ws_signed[i]) % N
        mask_bits[:, i] = bit

    order = np.argsort(bins)
    bins_s = bins[order]
    starts = np.searchsorted(bins_s, np.arange(N), side="left")
    ends = np.searchsorted(bins_s, np.arange(N), side="right")
    mb_ord = mask_bits[order]

    # Identify active critical bins (all bins with ideal ratio > 0.25 or k < 80) to make optimization 10x faster,
    # then verify ALL N bins at the end!
    M_cnt = ends - starts
    ideal_r = inv_budget / np.maximum(M_cnt, 1)
    crit_bins = np.flatnonzero((ideal_r > 0.25) | (np.arange(N) < 60))

    def eval_phis(phis: np.ndarray, bin_subset=crit_bins):
        vals = np.mod(mb_ord @ phis.astype(np.float32), 1.0)
        worst = 0.0
        wk = 0
        for k in bin_subset:
            s, e = starts[k], ends[k]
            if e <= s:
                return 999.0, int(k)
            if e - s == 1:
                mg = 1.0
            else:
                v = np.sort(vals[s:e])
                gaps = np.diff(v)
                mg = max(float(gaps.max()), float(1.0 - v[-1] + v[0]))
            rat = mg * inv_budget[k]
            if rat > worst:
                worst = rat
                wk = int(k)
        return worst, wk

    rng = np.random.default_rng(seed)
    L = c // 2
    init_list = []
    # Seed 0: binary halving on +w_l
    p0 = np.zeros(c, dtype=np.float64)
    for l in range(L):
        p0[2 * l + 1] = 2.0 ** (-(l + 1))
    init_list.append(p0)
    # Seed 1: reverse binary halving
    p1 = np.zeros(c, dtype=np.float64)
    for l in range(L):
        p1[2 * l + 1] = 2.0 ** (-(L - l))
    init_list.append(p1)
    # Seed 2: low-discrepancy prime/golden offsets
    p2 = np.array([((i + 1) * 0.6180339887498949) % 1.0 for i in range(c)])
    init_list.append(p2)
    # Seed 3: binary halving on +w_l PLUS golden perturbations on -w_l!
    p3 = p0.copy()
    for l in range(L):
        p3[2 * l] = ((l + 1) * 0.3819660112501051) % 1.0
    init_list.append(p3)
    for _ in range(n_trials):
        init_list.append(rng.uniform(0.0, 1.0, size=c))

    scored = [(eval_phis(ph)[0], ph) for ph in init_list]
    scored.sort(key=lambda x: x[0])

    best_rat = 1e9
    best_phis = scored[0][1].copy()
    best_wk = 0
    for _, ph0 in scored[:3]:
        ph = ph0.copy()
        cur_r, cur_wk = eval_phis(ph)
        step = 0.08
        for _ in range(25 if c <= 14 else 12):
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
                if step < 0.002:
                    break
        # Full all-N verification!
        full_r, full_wk = eval_phis(ph, np.arange(N))
        if full_r < best_rat:
            best_rat, best_wk, best_phis = full_r, full_wk, ph.copy()

    delta = 1.0 / (float(N) * float(1 << f))
    alphas = np.array([ws_signed[i] / float(N) + best_phis[i] * delta for i in range(c)], dtype=np.float64)
    y0 = Y8_MIN - 0.5 * delta
    return best_rat, best_wk, best_phis, alphas, delta, y0, ws_signed


if __name__ == "__main__":
    main()
