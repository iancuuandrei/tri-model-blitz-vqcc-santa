"""Bridge #1: optimal GF(2) address-quotient (coset) frames on the real layout  a = 76 + rho*B + b.

Facts used (proved in ROUND2_CRITIQUE_FABLE.md):
  * every 0-Toffoli quotient is a coset partition  a ~ a ^ s, s in K <= GF(2)^ab; an affine map L a + c gives the
    SAME partition (c only relabels the ids), and within-group / one-body row permutations do not change which
    ADDRESSES collide, so the whole design space is the set of subspaces K;
  * a one-body address a < 76 collides with a ^ s whenever a ^ s < A.  If s has the top address bit clear this
    always happens, and every K of dimension d contains at least 2^(d-1) - 1 such non-zero masks, hence
        forced slots >= 76 * (2^(d-1) - 1)        (0 for d = 1, 76 for d = 2, 228 for d = 3, 532 for d = 4);
    the forced two-body slots must carry h1' eigenvectors.  They add no row; here they are counted as WASTED
    (removed from the pair count), which is conservative.

Search: exhaustive for dim 1; random sampling + single-bit hill climbing for dim 2..4.
Objective: maximise distinct pair terms  2*pairs + n  subject to  76 + n <= row budget (1024 or 512).

usage: python b1_quotient_search.py [samples=900] [quick]
"""
import itertools
import math
import sys
import time

import _paths
import fx_common as fx
import fx_cost
import numpy as np

N1 = 76
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 900
QUICK = "quick" in sys.argv


def evaluate(R, B, masks):
    n_addr = N1 + R * B
    span = {0}
    for k in masks:
        span |= {s ^ k for s in span}
    if len(span) != 1 << len(masks):
        return None                                           # dependent generators
    a = np.arange(N1, n_addr)
    key = a.copy()
    forced = np.zeros(a.size, dtype=bool)
    for s in sorted(span)[1:]:
        x = a ^ s
        forced |= x < N1
        ok = (x >= N1) & (x < n_addr)
        key = np.where(ok & (x < key), x, key)
    live = ~forced
    uniq, inv = np.unique(key[live], return_inverse=True)
    n = uniq.size
    grp = ((a - N1) // B)[live]
    inc = np.zeros((R, n), dtype=np.float32)
    inc[grp, inv] = 1.0
    dup = int(live.sum() - inc.sum())
    co = inc.T @ inc
    pairs = int(np.count_nonzero(np.triu(co, 1)))
    mult = inc.sum(axis=0)
    ov = inc @ inc.T                                          # group-overlap matrix
    off = ov[~np.eye(R, dtype=bool)]
    return {"masks": [int(m) for m in masks], "n": int(n), "rows_total": int(n + N1), "pairs": pairs,
            "terms": 2 * pairs + n, "forced": int(forced.sum()), "dup": dup,
            "mean_multiplicity": float(mult.mean()), "max_multiplicity": int(mult.max()),
            "overlap_mean": float(off.mean()), "overlap_max": int(off.max()),
            "partners_per_group_mean": float((ov > 0).sum(axis=1).mean() - 1)}


def better(x, y, budget):
    """Is design x better than y for this row budget?"""
    if y is None:
        return True
    fx_ok, fy_ok = x["rows_total"] <= budget, y["rows_total"] <= budget
    if fx_ok != fy_ok:
        return fx_ok
    if not fx_ok:
        return x["rows_total"] < y["rows_total"]
    return (x["terms"], -x["forced"]) > (y["terms"], -y["forced"])


def search(R, B, dim, budget, rng):
    bits = math.ceil(math.log2(N1 + R * B))
    top = 1 << (bits - 1)
    best, evals = None, 0
    if dim == 1:
        for k in range(1, 1 << bits):
            d = evaluate(R, B, [k])
            evals += 1
            if better(d, best, budget):
                best = d
        return best, evals
    seeds = []
    for _ in range(SAMPLES):
        # bias: generators with the top bit set push one-body rows out of range (fewer forced slots)
        ks = [int(top | rng.integers(0, top)) if rng.random() < 0.7 else int(rng.integers(1, 1 << bits)) for _ in range(dim)]
        d = evaluate(R, B, ks)
        evals += 1
        if d is None:
            continue
        seeds.append(d)
        if better(d, best, budget):
            best = d
    seeds.sort(key=lambda d: (d["rows_total"] > budget, -d["terms"]))
    for seed in seeds[: (3 if QUICK else 6)]:
        cur = seed
        for _ in range(6):
            improved = False
            for gi in range(dim):
                for b in range(bits):
                    ks = list(cur["masks"])
                    ks[gi] ^= 1 << b
                    if ks[gi] == 0:
                        continue
                    d = evaluate(R, B, ks)
                    evals += 1
                    if d is not None and better(d, cur, budget):
                        cur, improved = d, True
            if not improved:
                break
        if better(cur, best, budget):
            best = cur
    return best, evals


def nominal_cost(R, B):
    best = None
    for C in range(max(1, math.ceil(400 / R)), max(1, math.ceil(400 / R)) + 5):
        h = fx_cost.heuristic(R, B, C, 7)
        if h is None or C > B:
            continue
        q = fx_cost.q_total(R, B, C, 7, 5)
        if best is None or h[0] * q < best[1] * best[2]:
            best = (C, h[0], q)
    return best


def main():
    rng = np.random.default_rng(20261226)
    plan = []
    for B in (127, 111, 95):
        for bits in (11, 12, 13):
            rmax = ((1 << bits) - N1) // B
            rmin = ((1 << (bits - 1)) - N1) // B + 1
            for R in sorted({rmax, (rmax + rmin) // 2}):
                for budget in (1024, 512):
                    dim = bits - (10 if budget == 1024 else 9)
                    if dim < 1 or dim > 4:
                        continue
                    if QUICK and (B != 127 or bits == 13):
                        continue
                    plan.append((R, B, dim, budget))
    plan += [(10, 127, 1, 1024), (13, 127, 1, 1024)]
    out = {"forced_lower_bound_per_dim": {str(d): 76 * (2 ** (d - 1) - 1) for d in (1, 2, 3, 4)}, "designs": []}
    t0 = time.time()
    for R, B, dim, budget in plan:
        best, evals = search(R, B, dim, budget, rng)
        cost = nominal_cost(R, B)
        row = {"R": R, "B": B, "dim": dim, "row_budget": budget, "address_bits": math.ceil(math.log2(N1 + R * B)),
               "slots": R * B, "unshared_terms": R * B * B, "evals": evals, **best,
               "C": cost[0], "T_heur": cost[1], "Q_J5": cost[2], "feasible": best["rows_total"] <= budget}
        out["designs"].append(row)
        fx.dump_json(_paths.RESULTS / "b1_quotient_search.json", out)
        print(f"({R:2d},{B},{cost[0]:2d}) dim {dim} budget {budget}: rows {best['rows_total']:5d} terms {best['terms']:7d} "
              f"forced {best['forced']:4d} dup {best['dup']:3d} mult {best['mean_multiplicity']:.2f} partners {best['partners_per_group_mean']:.1f} "
              f"T_h {cost[1]} Q {cost[2]} masks {best['masks']} [{evals} evals, {time.time() - t0:.0f}s]", flush=True)


main()
