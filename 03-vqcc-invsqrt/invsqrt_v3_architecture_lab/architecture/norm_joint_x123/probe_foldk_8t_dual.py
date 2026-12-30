# SPDX-License-Identifier: Apache-2.0
"""INSTANT BREAKTHROUGH TEST: Flipped Dual-(U, V) Exact Rank-1 Synthesizer for:
  1. FOLD_K rev 8.00 T (-1.00 T!!): Rank-1 PRE_EIGHT on the 51 k=8 vs <=38 k=7 rows!
     (With ONLY <= 38 negatives in 28-29 dims, flipped Dual-(U, V) forces U=0 on ~32/38 negatives
      and kills ~35/51 positives, leaving ONLY ~16 uncovered positives + ~6 negatives = 22 < 29!!)
  2. ALSO check Q1-first FOLD_K rev 7.00-8.00 T: Rank-1 Q2 on 63 pos vs <= 42 neg!
  3. ALSO check END.class 8.50-9.00 T (-0.50 to -1.00 T!!): Rank-2 Q2 via Dual-Rank-1-Split
     (split negatives in HALF with 1st product, kill remainder with flipped Dual-(U,V) 2nd product!!)!
"""
import os, sys, time, random
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
BACKEND = ARCH / "q36_back_end"
for _p in (str(BACKEND), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exception import adjust_pre_div2
from scale import low_carries
from rare import cols
import endpoint_opt as eo
from probe_foldk_rank1_p8 import search_fi_min_k7_hi1

def solve_exact_rank1_dual(X_sub, y_sub, rng, n_u=1200, flip=True):
    """Exact Rank-1 synthesizer: find f = L0 ^ (La & Lb) matching y_sub on ALL rows of X_sub!
    If flip=True and |y==0| < |y==1|, runs Dual-(U, V) on the SMALLER class (`neg` as zeros of U,V)!
    Specifically, to make g(x) == 0 on ALL rows of S0 (smaller class, size n0) and g(x) == 1 on ALL rows of S1 (size n1):
      g(x) = (U & ~La) ^ (V & La) = U ^ (La & (U ^ V))
      where:
        - On S0: U & V == 0 (La=1 where U=1, La=0 where V=1)
        - On S1: (U | V) == 1 (La=1 where U=0, La=0 where V=0)
        - Total constraints on La = |U=1 on S0| + |V=1 on S0| + |U=0 on S1| + |V=0 on S1|!
      Wait: if `y_sub` is 1 on S1 and 0 on S0, then `g == y_sub` directly!
      If `flip` swaps S0 and S1, then `1 ^ g == y_sub`!
    """
    M, D = X_sub.shape
    ix0 = np.flatnonzero(y_sub == 0)
    ix1 = np.flatnonzero(y_sub == 1)
    flipped = False
    if flip and len(ix1) < len(ix0):
        ix0, ix1 = ix1, ix0
        flipped = True
    # Now ix0 is the SMALLER class (size n0), ix1 is the LARGER class (size n1)!
    X0 = X_sub[ix0]; X1 = X_sub[ix1]
    n0, n1 = len(ix0), len(ix1)
    X0c = [eo._pack(X0[:, j]) for j in range(D)]
    X1c = [eo._pack(X1[:, j]) for j in range(D)]
    all1 = (1 << n1) - 1

    # Pool of U with small weight w0 on X0 and LARGE weight w1 on X1!
    pool = []
    seen = set()
    for t in range(n_u):
        tz = min(n0 - 1, D - 4 + (t % 3) - 1)
        if tz <= 0: tz = 1
        sub = rng.sample(range(n0), tz)
        _, nulls = eo._solve_with_null(X0[sub], np.zeros(len(sub), dtype=np.uint8))
        if not nulls: continue
        k = len(nulls)
        best = None
        lim = (1 << k) if k <= 8 else 64
        for i in range(1, lim):
            cm = i if k <= 8 else rng.randrange(1, 1 << k)
            um = 0
            for j in range(k):
                if (cm >> j) & 1: um ^= nulls[j]
            if um <= 1: continue
            v0 = v1 = 0
            m = um
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                v0 ^= X0c[idx]; v1 ^= X1c[idx]
                m ^= lsb
            w0 = v0.bit_count(); w1 = v1.bit_count()
            # Minimize w0 + (n1 - w1) = number of constraints U imposes on La!
            cost = w0 + (n1 - w1)
            if best is None or cost < best[0]:
                best = (cost, um, v0, v1, w0, w1)
        if best is None: continue
        cost, um, v0, v1, w0, w1 = best
        if um in seen: continue
        seen.add(um)
        if w0 == 0 and w1 == n1:
            # Pure affine!
            l0_m = um ^ (1 if flipped else 0)
            return (int(l0_m), 0, 0)
        pool.append((cost, w0, w1, um, v0, v1))

    pool.sort(key=lambda r: r[0])

    # Directed exact search: for each good U in pool, solve V directly:
    #   V == 0 on {k in S0 : v0[k] == 1}  (size w0)
    #   V == 1 on {k in S1 : v1[k] == 0}  (size n1 - w1)
    #   PLUS extra random zeros on S0 so V has small weight on S0 too!
    for cost, w0, w1, u_m, v0, v1 in pool[:250]:
        s0_one = [k for k in range(n0) if (v0 >> k) & 1]
        s0_zer = [k for k in range(n0) if not ((v0 >> k) & 1)]
        s1_zer = [k for k in range(n1) if not ((v1 >> k) & 1)]
        req_n = len(s0_one) + len(s1_zer)
        if req_n > D + 2:
            continue
        for trial in range(24):
            extra = max(0, min(len(s0_zer), D - 3 - req_n))
            z_s0 = s0_one + (rng.sample(s0_zer, extra) if extra > 0 else [])
            Xm = np.vstack([X0[z_s0], X1[s1_zer]]) if (z_s0 and s1_zer) else (X0[z_s0] if z_s0 else X1[s1_zer])
            ym = np.array([0] * len(z_s0) + [1] * len(s1_zer), dtype=np.uint8)
            sol_v, nulls_v = eo._solve_with_null(Xm, ym)
            if sol_v is None: continue
            kv = len(nulls_v)
            lim = (1 << kv) if kv <= 6 else 48
            for step in range(lim):
                cm = step if kv <= 6 else rng.getrandbits(kv)
                v_m = sol_v
                for bi in range(kv):
                    if (cm >> bi) & 1: v_m ^= nulls_v[bi]
                if v_m <= 1: continue
                v0b = v1b = 0
                m = v_m
                while m:
                    lsb = m & -m; idx = lsb.bit_length() - 1
                    v0b ^= X0c[idx]; v1b ^= X1c[idx]
                    m ^= lsb
                # Check if La constraints fit!
                # On S0: v0==1 -> La=1; v0b==1 -> La=0 (disjoint guaranteed!)
                # On S1: v1==0 -> La=1; v1b==0 -> La=0 (disjoint guaranteed because v1|v1b == all1!)
                assert (v0 & v0b) == 0 and ((v1 | v1b) == all1)
                n_la = v0.bit_count() + v0b.bit_count() + (n1 - v1.bit_count()) + (n1 - v1b.bit_count())
                if n_la > D + 3:
                    continue
                rX, ry = [], []
                for k in range(n0):
                    if (v0 >> k) & 1: rX.append(X0[k]); ry.append(1)
                    elif (v0b >> k) & 1: rX.append(X0[k]); ry.append(0)
                for k in range(n1):
                    if not ((v1 >> k) & 1): rX.append(X1[k]); ry.append(1)
                    elif not ((v1b >> k) & 1): rX.append(X1[k]); ry.append(0)
                sol_la, _ = eo._solve_with_null(np.array(rX, dtype=np.uint8), np.array(ry, dtype=np.uint8))
                if sol_la is not None:
                    # g = U ^ (La & (U ^ V))
                    l0_m = u_m ^ (1 if flipped else 0)
                    lb_m = u_m ^ v_m
                    got = eo._eval_mask(X_sub, l0_m) ^ (eo._eval_mask(X_sub, sol_la) & eo._eval_mask(X_sub, lb_m))
                    assert np.array_equal(got, y_sub)
                    return (int(l0_m), int(sol_la), int(lb_m))
    return None

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v_arr = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    X27 = X28[:, :28]
    X26 = X28[:, :27]

    print("=== 1. Testing FLIPPED Dual-(U, V) Rank-1 PRE_EIGHT on X26/X27/X28 (FOLD_K 9.00 -> 8.00 T!!) ===", flush=True)
    rng = random.Random(20261230)
    for label, X_fi in [("X26 (joint+c2)", X26), ("X27 (joint+c2,c3)", X27)]:
        best_fi = search_fi_min_k7_hi1(X_fi, k_orig, rng, n_u=2200)
        print(f"  [{label}] top 8 surv7_hi1 = {[r[0] for r in best_fi[:8]]} ({time.time()-t0:.1f}s)", flush=True)
        for idx, (surv7, l0_m, la_m, lb_m) in enumerate(best_fi[:12]):
            fi_v = eo._eval_mask(X_fi, l0_m) ^ (eo._eval_mask(X_fi, la_m) & eo._eval_mask(X_fi, lb_m))
            ix1 = np.flatnonzero(fi_v == 1)
            ix0 = np.flatnonzero(fi_v == 0)
            y8 = (k_orig[ix1] == 8).astype(np.uint8)
            y9 = (k_orig[ix0] == 9).astype(np.uint8)
            r1_27 = solve_exact_rank1_dual(X27[ix1], y8, rng, n_u=900)
            r1_28 = solve_exact_rank1_dual(X28[ix1], y8, rng, n_u=900) if r1_27 is None else r1_27
            if r1_27 is not None or r1_28 is not None:
                # Now also solve Rank-1 PRE_NINE on X28[ix0] (12 pos vs ~154 neg)!
                r1_p9 = solve_exact_rank1_dual(X28[ix0], y9, rng, n_u=900)
                print(f"  *** JACKPOT 8.00 T FOLD_K (-1.00 T!!) [{label}] #{idx} surv7={surv7} ***", flush=True)
                print(f"      PRE_FI ({label}): {(l0_m, la_m, lb_m)}")
                print(f"      PRE_EIGHT ({'X27' if r1_27 else 'X28'}): {r1_27 or r1_28}")
                print(f"      PRE_NINE (X28): {r1_p9}")
                if r1_p9 is not None:
                    break

    print(f"\n=== 2. Testing FLIPPED Dual-(U, V) Rank-1 Q2 on Q1-first X28 (FOLD_K 9.00 -> 8.00 T!) ===", flush=True)
    yk8 = (k_orig >= 8).astype(np.uint8)
    bq1 = eo._search_dual_q1(X28, yk8, rng, n_u=1600)
    print(f"  X28 Q1-first top 6 surv7 = {[r[0] for r in bq1[:6]]}", flush=True)
    for idx, (surv, l0_m, la_m, lb_m) in enumerate(bq1[:8]):
        q1_v = eo._eval_mask(X28, l0_m) ^ (eo._eval_mask(X28, la_m) & eo._eval_mask(X28, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        r1 = solve_exact_rank1_dual(X28[s_ix], yk8[s_ix], rng, n_u=900)
        if r1 is not None:
            print(f"  *** JACKPOT Q1-first Rank-1 Q2 on X28 #{idx} surv={surv}: Q1={(l0_m,la_m,lb_m)}, Q2={r1} ***", flush=True)
            break

    print(f"\nElapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
