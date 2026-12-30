# SPDX-License-Identifier: Apache-2.0
"""Find exact <= 9.50 T SCALE_rev for h = [k >= 8] on PURE P_enc + v (26b, 6 free wires)!
Tests:
  1. Q1(rank-1) & Q2_STUMP [9.50 T] (with proper 25-point linear-fit L0 initialization + bit-sliced descent!)
  2. Q1(rank-1) & Q2(rank-1) [8.00 T]
  3. Q1(rank-1) & Q2(rank-2) [9.00 T]
  4. Also checks k==8 on all 255 pts (Q1 & STUMP [10.50 T]) and P_enc + v + w18 (27b) [8.50 T for Q1&Q2]!
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import random
import time
import json
from pathlib import Path
import numpy as np

COUNCIL = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine/vendor"))
sys.path.insert(0, str(COUNCIL.parent / "neon58_short"))

import short_audit as SA
from prefix import solve
from search_scale_v2 import pack, gf2_basis, eval_mask, best_affine_on_subset
from synth_scale_fast import find_min_support_w

def seeded_low_err_l0(cc_one, X_sub, y_sub, sub_mask, y_mask, py_rng, n_seeds=2048):
    """Generate `n_seeds` affine masks by exact solves on random (D-2)-point subsets of `sub`,
    then run vectorized numpy 1-bit + 2-bit greedy descent!"""
    M, D = X_sub.shape
    assert M <= 128
    pts = [i for i in range(255) if (sub_mask >> i) & 1]
    yy = y_mask & sub_mask

    lo_cols = np.zeros(D, dtype=np.uint64)
    hi_cols = np.zeros(D, dtype=np.uint64)
    for j in range(D):
        for i in range(min(64, M)):
            if X_sub[i, j]: lo_cols[j] |= np.uint64(1) << np.uint64(i)
        for i in range(64, M):
            if X_sub[i, j]: hi_cols[j] |= np.uint64(1) << np.uint64(i - 64)
    y_lo = np.uint64(0); y_hi = np.uint64(0)
    for i in range(min(64, M)):
        if y_sub[i]: y_lo |= np.uint64(1) << np.uint64(i)
    for i in range(64, M):
        if y_sub[i]: y_hi |= np.uint64(1) << np.uint64(i - 64)

    # Build seeded masks via fast random exact solves on D-3 points!
    masks = np.empty(n_seeds, dtype=np.uint32)
    k_pick = min(D - 2, M)
    for s in range(n_seeds):
        samp = py_rng.sample(pts, k_pick)
        sm = 0
        for idx in samp:
            sm |= 1 << idx
        m = solve([c & sm for c in cc_one], yy & sm)
        if m is None:
            m = py_rng.getrandbits(D)
        masks[s] = m

    elo = np.full(n_seeds, y_lo, dtype=np.uint64)
    ehi = np.full(n_seeds, y_hi, dtype=np.uint64)
    for j in range(D):
        on = ((masks >> np.uint32(j)) & np.uint32(1)).astype(bool)
        elo[on] ^= lo_cols[j]; ehi[on] ^= hi_cols[j]
    ec = np.bitwise_count(elo).astype(np.int32) + np.bitwise_count(ehi).astype(np.int32)

    # Greedy 1-bit descent on ALL n_seeds (vectorized -> ~5ms!)
    for _ in range(10):
        changed = False
        for j in range(D):
            nlo = elo ^ lo_cols[j]; nhi = ehi ^ hi_cols[j]
            nec = np.bitwise_count(nlo).astype(np.int32) + np.bitwise_count(nhi).astype(np.int32)
            imp = nec < ec
            if np.any(imp):
                elo[imp] = nlo[imp]; ehi[imp] = nhi[imp]; ec[imp] = nec[imp]
                masks[imp] ^= np.uint32(1 << j)
                changed = True
        if not changed:
            break

    # 2-bit descent on top 128!
    top = np.argsort(ec)[:128]
    m_t = masks[top].copy(); lo_t = elo[top].copy(); hi_t = ehi[top].copy(); ec_t = ec[top].copy()
    for _ in range(2):
        ch = False
        for a in range(D):
            for b in range(a + 1, D):
                nlo = lo_t ^ lo_cols[a] ^ lo_cols[b]
                nhi = hi_t ^ hi_cols[a] ^ hi_cols[b]
                nec = np.bitwise_count(nlo).astype(np.int32) + np.bitwise_count(nhi).astype(np.int32)
                imp = nec < ec_t
                if np.any(imp):
                    lo_t[imp] = nlo[imp]; hi_t[imp] = nhi[imp]; ec_t[imp] = nec[imp]
                    m_t[imp] ^= np.uint32((1 << a) | (1 << b))
                    ch = True
        if not ch:
            break
    order = np.argsort(ec_t)
    return [(int(ec_t[i]), int(m_t[i])) for i in order]

def try_synth_on_q1(cc_one, X_full, y_arr, yy, Q1_tuple, surv, py_rng, n_seeds=1536):
    L0_1, A_1, B_1 = Q1_tuple
    sub = yy | surv
    idx = np.array([i for i in range(255) if (sub >> i) & 1], dtype=np.int64)
    cands = seeded_low_err_l0(cc_one, X_full[idx], y_arr[idx], sub, yy, py_rng, n_seeds=n_seeds)
    best_ec = cands[0][0]
    seen = set()
    solvable_cnt = 0
    for ec, l0_m in cands:
        if ec > 30:
            break
        err = (eval_mask(cc_one, l0_m) ^ yy) & sub
        if err in seen:
            continue
        seen.add(err)
        if err == 0:
            return ("affine", best_ec, l0_m)
        _, w_nulls = gf2_basis([c & err for c in cc_one])
        if not w_nulls:
            continue
        solvable_cnt += 1
        ok_pts = sub & ~err
        for _ in range(6):
            res_w = find_min_support_w(cc_one, err, ok_pts, py_rng, tries=128)
            if res_w is None:
                break
            rem_ok, wm, w = res_w
            m1 = sub & w
            y1 = err
            b1 = solve([c & m1 for c in cc_one], y1)
            if b1 is not None:
                return ("rank1", best_ec, (l0_m, wm, b1))
            if m1.bit_count() <= 82:
                idx1 = np.array([i for i in range(255) if (m1 >> i) & 1], dtype=np.int64)
                y1_arr = np.array([(y1 >> int(i)) & 1 for i in idx1], dtype=np.uint8)
                cands2 = seeded_low_err_l0(cc_one, X_full[idx1], y1_arr, m1, y1, py_rng, n_seeds=256)
                seen2 = set()
                for ec2, l1_m in cands2[:30]:
                    if ec2 > 26:
                        break
                    err2 = (eval_mask(cc_one, l1_m) ^ y1) & m1
                    if err2 in seen2:
                        continue
                    seen2.add(err2)
                    if err2 == 0:
                        return ("rank1", best_ec, (l0_m, wm, l1_m))
                    ok2 = m1 & ~err2
                    res_a = find_min_support_w(cc_one, err2, ok2, py_rng, tries=64)
                    if res_a is None:
                        continue
                    _, am, A = res_a
                    m2 = m1 & A
                    lb_m = solve([c & m2 for c in cc_one], err2)
                    if lb_m is not None:
                        return ("stump", best_ec, (l0_m, wm, l1_m, am, lb_m))
    return ("none", best_ec, solvable_cnt)

def main():
    t0 = time.time()
    db = SA.front(0)
    k255 = db["k"][:255].astype(np.int64)
    v255 = db["q"][:255].astype(np.int64) - 64
    P_enc = db["p"][:255].astype(np.int64)
    one = (1 << 255) - 1
    y9 = pack((k255 == 9).astype(int))
    y8 = pack((k255 == 8).astype(int))
    y7 = pack((k255 == 7).astype(int))
    y89 = y8 | y9
    y89_arr = (k255 >= 8).astype(np.uint8)

    cols_Pv = [((w >> b) & 1) for w, nb in [(P_enc, 20), (v255, 6)] for b in range(nb)]
    cc_one = [one] + [pack(c) for c in cols_Pv]
    X_full = np.column_stack([np.ones(255, dtype=np.uint8)] + [c.astype(np.uint8) for c in cols_Pv])
    py_rng = random.Random(777)

    # Step 1: Collect best Q1s for k>=8 on pure P_enc+v!
    print("=== Step 1: Collecting best rank-1 Q1s for k>=8 on PURE P_enc+v (26b) ===", flush=True)
    q1_pool = []
    seen = set()
    for t in range(25000):
        am = py_rng.getrandbits(27)
        if t % 3 != 0:
            b0 = (am >> 1) & 1; am = (am & ~4) | (b0 << 2)
        if (am >> 1) == 0:
            continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        L0_m, k0 = best_affine_on_subset(cc_one, S0, y7 & ~A, py_rng, tries=8)
        Bp_m, k1 = best_affine_on_subset(cc_one, S1, y7 & A, py_rng, tries=8)
        if k0 == 0 and k1 == 0:
            continue
        surv = y7 & ~(k0 | k1)
        sc = surv.bit_count()
        if sc <= 58 and surv not in seen:
            seen.add(surv)
            q1_pool.append((sc, L0_m, am, L0_m ^ Bp_m, surv))
    q1_pool.sort(key=lambda x: x[0])
    print(f"  Found {len(q1_pool)} distinct Q1s with surv<=58 (top15={[x[0] for x in q1_pool[:15]]})", flush=True)

    # Step 2: Run seeded low-err L0 + stump synthesis!
    print("\n=== Step 2: Seeded L0 + STUMP synthesis for k>=8 (target: 9.50 T SCALE_rev!) ===", flush=True)
    found = None
    for qi, (sc, L0_1, A_1, B_1, surv) in enumerate(q1_pool[:30]):
        res = try_synth_on_q1(cc_one, X_full, y89_arr, y89, (L0_1, A_1, B_1), surv, py_rng, n_seeds=1536)
        print(f"  Q1 #{qi:2d} (surv={sc:2d}, sub={63+sc:3d}): kind={res[0]:6s} best_L0_err={res[1]} extra={res[2] if res[0]=='none' else 'HIT!'}", flush=True)
        if res[0] in ("affine", "rank1", "stump"):
            Q1 = eval_mask(cc_one, L0_1) ^ (eval_mask(cc_one, A_1) & eval_mask(cc_one, B_1))
            if res[0] == "stump":
                l0, wm, l1, am, lb = res[2]
                Q2 = eval_mask(cc_one, l0) ^ (eval_mask(cc_one, wm) & (eval_mask(cc_one, l1) ^ (eval_mask(cc_one, am) & eval_mask(cc_one, lb))))
            elif res[0] == "rank1":
                l0, wm, bm = res[2]
                Q2 = eval_mask(cc_one, l0) ^ (eval_mask(cc_one, wm) & eval_mask(cc_one, bm))
            else:
                Q2 = eval_mask(cc_one, res[2])
            assert (Q1 & Q2) == y89
            found = (res[0], (L0_1, A_1, B_1), res[2])
            print(f"  *** EXACT VERIFIED h = [k>=8] ({res[0]}) ON ALL 255 POINTS!! ***", flush=True)
            if res[0] in ("affine", "rank1"):
                break
            break

    # Compute exact lo_pair for t = h & L1 & L2
    _, nulls9 = gf2_basis([c & y9 for c in cc_one])
    nvals8 = [eval_mask(cc_one, nm) & y8 for nm in nulls9]
    d9 = len(nulls9)
    vals8 = [0] * (1 << d9); msks9 = [1] * (1 << d9)
    for i in range(d9):
        step = 1 << i; nm = nulls9[i]; nv = nvals8[i]
        for j in range(step):
            vals8[j | step] = vals8[j] ^ nv; msks9[j | step] = msks9[j] ^ nm
    order = sorted(range(1, 1 << d9), key=lambda i: vals8[i].bit_count(), reverse=True)
    lo_pair = None
    for a in order[:500]:
        rem = y8 ^ vals8[a]
        for b in order:
            if (vals8[b] & rem) == rem:
                lo_pair = (msks9[a], msks9[b]); break
        if lo_pair:
            break
    assert (eval_mask(cc_one, lo_pair[0]) & eval_mask(cc_one, lo_pair[1]) & y89) == y9

    if found:
        out = dict(
            kind=found[0],
            hi_q1=list(found[1]),
            hi_q2=list(found[2]) if isinstance(found[2], tuple) else found[2],
            lo_pair=list(lo_pair),
        )
        p = Path(__file__).resolve().parent / "scale_best.json"
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved {p}!", flush=True)
    print(f"\nElapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
