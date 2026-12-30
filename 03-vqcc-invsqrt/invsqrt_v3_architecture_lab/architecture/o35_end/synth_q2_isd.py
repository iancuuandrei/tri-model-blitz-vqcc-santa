# SPDX-License-Identifier: Apache-2.0
r"""ISD-guided synthesis of Q1 (rank 1) & Q2 (rank 1, rank 2, or 2-product stump)
for m=6, F1=5, F2=1, j=0 Q35 END.

Key insight for Q2 on surviving set S (|S| ~ 110-125):
1. Find L0_base minimizing error set E = {x in S : L0_base(x) != y(x)} (target |E| <= 26).
2. For Rank-1 Q2 = L0_base ^ (A1 & B1):
   Find A1 = 1 on all of E, minimizing |{x in S\E : A1(x)=1}|.
   If total {A1=1} <= 29..32, solve B1 = [x in E] on {A1=1} -> EXACT RANK-1 Q2!
3. For 2-product Stump Q2 = L0_base ^ (w & (L0 ^ (La & Lb))):
   Same w = A1 (=1 on all E, small on S\E); if total {w=1} <= 65, fit rank-1 on {w=1} -> EXACT STUMP Q2!
4. For Rank-2 Q2 = L0_base ^ (A1 & B1) ^ (A2 & B2):
   Partition E = E1 u E2 (or cover E with A1=1 on E1, A2=1 on E2, each minimizing S\E support).
   Solve linearly for (B1, B2) (2*D = 60 vars!) on {A1 | A2 = 1} -> EXACT RANK-2 Q2!
"""
import os, sys, json, random, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import numpy as np
import short_end
from prefix import solve
from synth_classifiers_v2 import pack, eval_mask, solve_with_null, search_dual_q1, try_rank1_q2

def find_low_error_affine(X, y, rng, n_trials=2000):
    """ISD search for affine L0_base minimizing Hamming distance to y on X."""
    M, D = X.shape
    cols = [pack(X[:, j]) for j in range(D)]
    yt = pack(y)
    best = [] # (err_cnt, mask, err_bits)
    seen = set()
    for t in range(n_trials):
        # Pick D-2 random rows and force L0_base == y on them!
        k_sub = min(D - 1, M - 1) if t % 2 == 0 else min(D - 3, M - 1)
        sub = rng.sample(range(M), k_sub)
        sol, nulls = solve_with_null(X[sub], y[sub])
        if sol is None:
            continue
        # Evaluate sol + combinations of nulls
        base_v = 0
        m = sol
        while m:
            lsb = m & -m
            base_v ^= cols[lsb.bit_length() - 1]
            m ^= lsb
        nvecs = []
        for nm in nulls:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols[lsb.bit_length() - 1]
                m ^= lsb
            nvecs.append(vv)
        kn = len(nulls)
        lim = (1 << kn) if kn <= 6 else 32
        for step in range(lim):
            cm = step if kn <= 6 else rng.getrandbits(kn)
            v = base_v
            lm = sol
            for bi in range(kn):
                if (cm >> bi) & 1:
                    v ^= nvecs[bi]
                    lm ^= nulls[bi]
            err = v ^ yt
            ec = err.bit_count()
            # Also check complemented ~L0_base (err ^ all_ones) -> Wait: complementing L0_base is already in col 0!
            if ec <= 38 and lm not in seen:
                seen.add(lm)
                best.append((ec, lm, err))
    best.sort(key=lambda x: x[0])
    # Also do 1-bit + 2-bit greedy coordinate polish on top 20!
    polished = []
    seen2 = set()
    for ec, lm, err in best[:40]:
        improved = True
        while improved:
            improved = False
            for j in range(D):
                ne = err ^ cols[j]
                nec = ne.bit_count()
                if nec < ec:
                    ec, lm, err = nec, lm ^ (1 << j), ne
                    improved = True
        if lm not in seen2:
            seen2.add(lm)
            polished.append((ec, lm, err))
    polished.sort(key=lambda x: x[0])
    return polished[:30]

def find_sparse_cover_affine(X, must_ones_idx, avoid_idx, rng, n_samples=16):
    """Find affine masks A such that A=1 on must_ones_idx and as few 1s as possible on avoid_idx."""
    M, D = X.shape
    sol, nulls = solve_with_null(X[must_ones_idx], np.ones(len(must_ones_idx), dtype=np.uint8))
    if sol is None:
        return []
    X_av = X[avoid_idx]
    av_cols = [pack(X_av[:, j]) for j in range(D)]
    base_v = 0
    m = sol
    while m:
        lsb = m & -m
        base_v ^= av_cols[lsb.bit_length() - 1]
        m ^= lsb
    nvecs = []
    for nm in nulls:
        vv = 0
        m = nm
        while m:
            lsb = m & -m
            vv ^= av_cols[lsb.bit_length() - 1]
            m ^= lsb
        nvecs.append(vv)
    kn = len(nulls)
    results = []
    if kn <= 11:
        # Exhaustive!
        v = base_v
        am = sol
        best_list = [(v.bit_count(), am, v)]
        for step in range(1, 1 << kn):
            bi = (step & -step).bit_length() - 1
            v ^= nvecs[bi]
            am ^= nulls[bi]
            w = v.bit_count()
            if len(best_list) < n_samples or w < best_list[-1][0]:
                best_list.append((w, am, v))
                best_list.sort(key=lambda x: x[0])
                best_list = best_list[:n_samples]
        return best_list
    # Greedy from random starts
    seen = set()
    for _ in range(max(n_samples * 4, 64)):
        r = rng.getrandbits(kn)
        v = base_v
        am = sol
        for bi in range(kn):
            if (r >> bi) & 1:
                v ^= nvecs[bi]
                am ^= nulls[bi]
        w = v.bit_count()
        improved = True
        while improved:
            improved = False
            for bi in range(kn):
                nv = v ^ nvecs[bi]
                nw = nv.bit_count()
                if nw < w:
                    w, v, am = nw, nv, am ^ nulls[bi]
                    improved = True
        if am not in seen:
            seen.add(am)
            results.append((w, am, v))
    results.sort(key=lambda x: x[0])
    return results[:n_samples]

def synth_q2_on_surv(Xs, ys, rng):
    """Try to synthesize Rank-1, Rank-2, and 2-prod Stump Q2 on (Xs, ys)."""
    M, D = Xs.shape
    cols = [pack(Xs[:, j]) for j in range(D)]
    yt = pack(ys)
    found = {}

    low_err = find_low_error_affine(Xs, ys, rng, n_trials=2500)
    print(f"    Low-error L0_base on {M} rows: best |E| = {[x[0] for x in low_err[:8]]}", flush=True)

    # 1. Try Rank-1 and Stump from each low-error L0_base!
    for ec, l0_base, err_bits in low_err[:15]:
        if ec > D - 1:
            continue
        E_idx = [i for i in range(M) if (err_bits >> i) & 1]
        G_idx = [i for i in range(M) if not ((err_bits >> i) & 1)]
        covers = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=16)
        if not covers:
            continue
        best_av, best_wm, _ = covers[0]
        tot_w1 = ec + best_av
        print(f"      L0 |E|={ec:2d} -> best w has |w=1|={tot_w1:2d} (E={ec}, extra={best_av})", flush=True)
        for av_w, wm, _ in covers:
            w_val = eval_mask(Xs, wm)
            w1_ix = np.flatnonzero(w_val == 1)
            y_res = ys[w1_ix] ^ eval_mask(Xs[w1_ix], l0_base)
            # Check Rank-1 (F affine!)
            if "rank1" not in found:
                f_sol, _ = solve_with_null(Xs[w1_ix], y_res)
                if f_sol is not None:
                    q2 = eval_mask(Xs, l0_base) ^ (eval_mask(Xs, wm) & eval_mask(Xs, f_sol))
                    assert np.array_equal(q2, ys)
                    print(f"      *** JACKPOT!! EXACT RANK-1 Q2 FOUND!! (|E|={ec}, |w=1|={len(w1_ix)}) ***", flush=True)
                    found["rank1"] = dict(L0=l0_base, A1=wm, B1=f_sol, E_size=ec, w1_size=len(w1_ix))
            # Check 2-prod Stump (F rank-1 on w1_ix!)
            if "stump" not in found and len(w1_ix) <= 72:
                res = try_rank1_q2(Xs[w1_ix], y_res, rng, n_trials=2000)
                if res is not None:
                    la_m, l0_m, lb_m, sub_t = res
                    q2 = eval_mask(Xs, l0_base) ^ (
                        eval_mask(Xs, wm) & (eval_mask(Xs, l0_m) ^ (eval_mask(Xs, la_m) & eval_mask(Xs, lb_m)))
                    )
                    assert np.array_equal(q2, ys)
                    print(f"      *** FOUND 2-PROD STUMP Q2!! (|E|={ec}, |w=1|={len(w1_ix)}, sub_t={sub_t}) ***", flush=True)
                    found["stump"] = dict(L0_base=l0_base, w=wm, L0=l0_m, La=la_m, Lb=lb_m, E_size=ec, w1_size=len(w1_ix), sub_trial=sub_t)
            if "rank1" in found:
                break
        if "rank1" in found:
            break

    # 2. Try Rank-2 Q2 = L0_base ^ (A1 & B1) ^ (A2 & B2)!!
    # Split E into E1 u E2, find sparse A1 (1 on E1) and sparse A2 (1 on E2), solve (B1, B2) on {A1|A2=1}!
    if "rank2" not in found:
        for ec, l0_base, err_bits in low_err[:12]:
            E_idx = [i for i in range(M) if (err_bits >> i) & 1]
            G_idx = [i for i in range(M) if not ((err_bits >> i) & 1)]
            # Also try random partitions of E into two parts E1, E2 of size <= D-10!
            for part_t in range(40):
                e_shuf = list(E_idx)
                rng.shuffle(e_shuf)
                split = len(e_shuf) // 2
                E1 = e_shuf[:split]
                E2 = e_shuf[split:]
                # Avoid G_idx (and optionally E2 for A1, E1 for A2 -> cleaner!)
                c1 = find_sparse_cover_affine(Xs, E1, G_idx + E2, rng, n_samples=4)
                c2 = find_sparse_cover_affine(Xs, E2, G_idx + E1, rng, n_samples=4)
                if not c1 or not c2:
                    continue
                for _, a1m, _ in c1:
                    A1_arr = eval_mask(Xs, a1m)
                    for _, a2m, _ in c2:
                        A2_arr = eval_mask(Xs, a2m)
                        act_ix = np.flatnonzero((A1_arr | A2_arr) == 1)
                        if len(act_ix) > 2 * D + 4:
                            continue
                        # Solve (A1 & B1) ^ (A2 & B2) == y_res on act_ix!
                        # Note: we can even allow L0_base to adjust on G_idx\act_ix? No, keep L0_base fixed so outside act_ix stays 0!
                        Xa = Xs[act_ix]
                        A1p = pack(A1_arr[act_ix])
                        A2p = pack(A2_arr[act_ix])
                        ya = pack(ys[act_ix] ^ eval_mask(Xa, l0_base))
                        acols = [pack(Xa[:, j]) for j in range(D)]
                        s = solve([A1p & c for c in acols] + [A2p & c for c in acols], ya)
                        if s is not None:
                            b1m = s & ((1 << D) - 1)
                            b2m = (s >> D) & ((1 << D) - 1)
                            q2 = eval_mask(Xs, l0_base) ^ (eval_mask(Xs, a1m) & eval_mask(Xs, b1m)) ^ (eval_mask(Xs, a2m) & eval_mask(Xs, b2m))
                            assert np.array_equal(q2, ys)
                            print(f"      *** JACKPOT!! EXACT RANK-2 Q2 FOUND!! (|E|={ec}, |A1|A2=1|={len(act_ix)}, part_t={part_t}) ***", flush=True)
                            found["rank2"] = dict(L0=l0_base, A1=a1m, B1=b1m, A2=a2m, B2=b2m, E_size=ec, active_size=len(act_ix))
                            break
                    if "rank2" in found:
                        break
                if "rank2" in found:
                    break
            if "rank2" in found:
                break

    return found

def main():
    t0 = time.time()
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    u, v, k, y, r = short_end.data(cfg, slice(0, 255))
    post_cols = [(w >> b) & 1 for w, n in [(y, 25), (v, 2), (r, 2)] for b in range(n)]
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post_cols])
    yk8 = (k >= 8).astype(np.uint8)
    rng = random.Random(20261231)

    print("=== Step 1: Dual (U, V) -> La search for ultra-selective rank-1 Q1 ===", flush=True)
    best_q1 = search_dual_q1(X, yk8, rng, n_u=1800)
    # Deduplicate by surviving neg set!
    unique_q1 = []
    seen_surv = set()
    for item in best_q1:
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        key = pack(q1)
        if key not in seen_surv:
            seen_surv.add(key)
            unique_q1.append(item)
    for idx, item in enumerate(unique_q1[:10]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        print(f"  Unique Q1 #{idx}: neg_surv={surv:3d}/192 (total_surv={63+surv:3d}), wp=({wp1},{wp2}), wn=({wn1},{wn2})", flush=True)

    print("\n=== Step 2: ISD synthesis of Q2 (rank-1, rank-2, 2-prod stump) ===", flush=True)
    all_sols = {}
    for idx, item in enumerate(unique_q1[:6]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        s_ix = np.flatnonzero(q1 == 1)
        print(f"\n  Testing Q1 #{idx} (total_surv={len(s_ix)}, neg_surv={surv}):", flush=True)
        found = synth_q2_on_surv(X[s_ix], yk8[s_ix], rng)
        for kind, q2_sol in found.items():
            if kind not in all_sols:
                all_sols[kind] = dict(q1=dict(L0=l0, La=la, Lb=lb, neg_surv=surv), q2=q2_sol)
        if "rank1" in all_sols:
            break

    all_sols["elapsed"] = time.time() - t0
    Path(__file__).with_name("synth_q2_isd_out.json").write_text(json.dumps(all_sols, indent=2) + "\n")
    print("\n=== SUMMARY ===", list(all_sols.keys()), "elapsed:", round(time.time() - t0, 2), "s", flush=True)

if __name__ == "__main__":
    main()
