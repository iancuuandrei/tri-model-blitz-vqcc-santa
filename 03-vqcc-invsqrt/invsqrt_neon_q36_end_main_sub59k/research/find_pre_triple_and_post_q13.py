# SPDX-License-Identifier: Apache-2.0
"""1) Find exact PRE (26b) Q1(1) & Q2(1) & Q3(1) (saves extra -0.50T in FOLD_K!).
2) Push POST (30b) Q1(1) past 132/192 kills for Q1(1) & Q2(3) (saves -1.50T in END!)."""
import random, time
import numpy as np
from oracle import words
from rare import cols
from prefix import solve
from climb_q1_and_triple import make_helper, search_q2, hill_climb_q1, build_signals

def main():
    t0 = time.time()
    k, pre, pre_ext, post = build_signals()
    one255 = (1 << 255) - 1
    ones_mask = (1 << 63) - 1
    zeros_mask = one255 ^ ones_mask

    # === PART A: Exact PRE (26b) Q1(1) & Q2(1) & Q3(1) ===
    print("=== PART A: PRE (26b) exact Q1(1) & Q2(1) & Q3(1) ===", flush=True)
    n, bp, _, _, _, eval_A = make_helper(pre)
    # Collect a diverse pool of 60 strong Q1(1) on pre (26b)
    rng = random.Random(777)
    pool = []
    seen = set()
    for _ in range(15000):
        m = rng.getrandbits(n)
        if not m: continue
        kk, L0, L1, qv = eval_A(m, zeros_mask)
        if kk >= 100 and qv not in seen:
            seen.add(qv)
            pool.append((kk, m, L0, L1, qv))
    pool.sort(key=lambda t: -t[0])
    pool = pool[:120]
    print(f"PRE (26b) pool size={len(pool)}, top kill={pool[0][0]}/192", flush=True)

    # Find best pairs (lowest surviving zeros!)
    pairs = []
    for i in range(len(pool)):
        qi = pool[i][4] & zeros_mask
        for j in range(i + 1, len(pool)):
            rem = qi & pool[j][4]
            rc = rem.bit_count()
            if rc <= 24:
                pairs.append((rc, i, j, rem))
    pairs.sort(key=lambda t: t[0])
    print(f"Found {len(pairs)} pairs with surv<=24, best={pairs[0][0] if pairs else 'none'}", flush=True)

    found_triple = None
    for rc, i, j, rem2 in pairs[:15]:
        # Try climbing Q3(1) specifically on rem2!
        k3, info3 = hill_climb_q1(pre, rem2, n_restarts=30, max_steps=40, seed=1000 + i * 17 + j)
        rem3 = rem2 & info3[3]
        print(f"  pair({i},{j}) surv2={rc} -> Q3 killed {k3}/{rc}, rem3={rem3.bit_count()}", flush=True)
        if rem3 == 0:
            found_triple = (pool[i][1:4], pool[j][1:4], info3[:3])
            print("*** FOUND EXACT PRE (26b) Q1(1) & Q2(1) & Q3(1)!! ***", flush=True)
            print("  Q1 =", found_triple[0], flush=True)
            print("  Q2 =", found_triple[1], flush=True)
            print("  Q3 =", found_triple[2], flush=True)
            break

    # === PART B: Push POST (30b) Q1(1) past 132/192 kills ===
    print("\n=== PART B: Push POST (30b) Q1(1) for Q2(3) ===", flush=True)
    # Try SA + multi-restart on POST with biased low-Hamming / high-nullspace starts!
    nP, bpP, _, _, _, eval_AP = make_helper(post)
    # Check bias of each single post bit on 63 ones vs 192 zeros
    biases = []
    for j in range(nP):
        c1 = (bpP[j] & ones_mask).bit_count()
        z1 = (bpP[j] & zeros_mask).bit_count()
        biases.append((abs(c1 - 31.5), c1, z1, j))
    biases.sort(reverse=True)
    print("Most biased POST bits on 63 ones:", biases[:8], flush=True)

    # Search 30,000 masks including combos of biased bits + hill-climb top 20!
    rng2 = random.Random(2027)
    topP = []
    seenP = set()
    # Add all weight-1, weight-2 masks + random masks
    cands = [1 << j for j in range(nP)] + [(1 << i) | (1 << j) for i in range(nP) for j in range(i + 1, nP)]
    cands += [rng2.getrandbits(nP) for _ in range(15000)]
    for m in cands:
        if not m: continue
        kk, L0, L1, qv = eval_AP(m, zeros_mask)
        if kk >= 115 and qv not in seenP:
            seenP.add(qv)
            topP.append((kk, m, L0, L1, qv))
    topP.sort(key=lambda t: -t[0])
    print(f"POST scan top={topP[0][0] if topP else 0}/192 (n_cand={len(topP)})", flush=True)
    bestP = topP[0] if topP else None
    # Climb from top 15 distinct starting masks with 2-bit kicks!
    for idx in range(min(15, len(topP))):
        cur_k, cur_m, cur_L0, cur_L1, cur_qv = topP[idx]
        for step in range(40):
            improved = False
            for b in range(nP):
                nm = cur_m ^ (1 << b)
                if not nm: continue
                kk, L0, L1, qv = eval_AP(nm, zeros_mask)
                if kk > cur_k:
                    cur_k, cur_m, cur_L0, cur_L1, cur_qv = kk, nm, L0, L1, qv
                    improved = True
            if not improved:
                break
        if bestP is None or cur_k > bestP[0]:
            bestP = (cur_k, cur_m, cur_L0, cur_L1, cur_qv)
            print(f"  POST climb improved -> killed={cur_k}/192 (surv={192-cur_k}, rows={63+192-cur_k}) A={cur_m}", flush=True)

    if bestP and bestP[0] >= 126:
        cur_k, cur_m, cur_L0, cur_L1, cur_qv = bestP
        print(f"Testing Q2(3) on POST surv={192-cur_k} (rows={63+192-cur_k})...", flush=True)
        res = search_q2(post, cur_qv, 3, n_trials=2000, seed=99)
        if res is not None:
            print(f"*** FOUND POST Q1(1) & Q2(3) in {res[2]} trials!! ***", flush=True)
            print(f"    Q1=({cur_m}, {cur_L0}, {cur_L1}) Q2_masks={res[0]}", flush=True)
    print(f"\nElapsed: {time.time()-t0:.2f}s", flush=True)

if __name__ == '__main__':
    main()
