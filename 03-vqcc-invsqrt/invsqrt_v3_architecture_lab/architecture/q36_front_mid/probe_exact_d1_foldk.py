# SPDX-License-Identifier: Apache-2.0
"""1. Identify the exact DIV1 row & carry of skip's affine_erase hit (line#5917: CCX q4 q15 q26).
2. Test FOLD_K compression with seeded_low_err_l0 (from o35_div2/find_scale_killer.py) on 32 features (D+v+c2..c8):
   - Can Path A (Q1 & Q2 + lo_pair) hit 8.00 T (Q2 rank-1)?
   - Can Path B (fi + affine PRE_NINE + stump PRE_EIGHT) hit 8.00 T or 7.00 T?
   - Can Path C (2-hyperplane/rank-1 PRE_NINE + rank-1 PRE_EIGHT) hit 8.00 T?
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, random, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(ARCH / "o35_div2"))
sys.path.insert(0, str(ARCH / "o36_div2"))

import core, front
from exception import adjust_pre_div2
from prefix import solve
from probe_skip import j1_carries, cols, pack
from search_scale_v2 import gf2_basis, eval_mask, best_affine_on_subset
from synth_scale_fast import find_min_support_w


def seeded_low_err_l0_u64(cc_one, X_sub, y_sub, sub_mask, y_mask, py_rng, n_seeds=1024):
    M, D = X_sub.shape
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
    masks = np.empty(n_seeds, dtype=np.uint64)
    k_pick = min(D - 2, M)
    for s in range(n_seeds):
        samp = py_rng.sample(pts, k_pick)
        sm = 0
        for idx in samp: sm |= 1 << idx
        m = solve([c & sm for c in cc_one], yy & sm)
        if m is None: m = py_rng.getrandbits(D)
        masks[s] = np.uint64(m)
    elo = np.full(n_seeds, y_lo, dtype=np.uint64)
    ehi = np.full(n_seeds, y_hi, dtype=np.uint64)
    for j in range(D):
        on = ((masks >> np.uint64(j)) & np.uint64(1)).astype(bool)
        elo[on] ^= lo_cols[j]; ehi[on] ^= hi_cols[j]
    ec = np.bitwise_count(elo).astype(np.int32) + np.bitwise_count(ehi).astype(np.int32)
    for _ in range(8):
        changed = False
        for j in range(D):
            nlo = elo ^ lo_cols[j]; nhi = ehi ^ hi_cols[j]
            nec = np.bitwise_count(nlo).astype(np.int32) + np.bitwise_count(nhi).astype(np.int32)
            imp = nec < ec
            if np.any(imp):
                elo[imp] = nlo[imp]; ehi[imp] = nhi[imp]; ec[imp] = nec[imp]
                masks[imp] ^= np.uint64(1) << np.uint64(j)
                changed = True
        if not changed: break
    order = np.argsort(ec)
    return [(int(ec[i]), int(masks[i])) for i in order[:128]]


def find_div1_hit():
    c = core.Tape(36)
    F, d, v = front.front_start(c)
    b0 = len(c.blocks)
    i0 = len(c.ops)
    D = front.div1(c, d, v)
    b1 = len(c.blocks)
    print(f"=== 1. DIV1 EXACT BLOCK CONTAINING (4, 15, 26) (d={d[:5]}.., v={v}) ===")
    for idx in range(i0, len(c.ops)):
        op = c.ops[idx]
        if op[0] in ("CCX", "AND_C") and 4 in op[1:4] and 15 in op[1:4]:
            print(f"  FWD op#{idx}: {op}")
    for bid in range(b0, b1):
        for idx, op in enumerate(c.blocks[bid]):
            if op[0] in ("CCX", "AND_C") and 4 in op[1:4] and 15 in op[1:4]:
                print(f"  REV block {bid - b0} (j={bid - b0 + 1}): op#{idx} = {op}")
    # Also check j=1..5 forward ops directly
    for idx, op in enumerate(c.ops[i0:]):
        if op[0] == "AND_C" and (op[1] == 4 or op[2] == 4) and (op[1] == 15 or op[2] == 15):
            print(f"  FWD AND_C: {op}")
    # Check exact block boundaries in c.ops + c.rev(c.ops)
    c.variant = 'root'; c.fold_e_phase = c.bit()
    import scale
    F2 = scale.saturate(c, F, D, v)
    P = front.div2(c, D, v)
    ops_all = c.ops + c.rev(c.ops)
    for k, op in enumerate(ops_all):
        if op[0] in ("CCX", "AND_C") and set(op[1:3]) == {4, 15} and op[3] == 26:
            print(f"  EXACT MATCH at op#{k}: {op}")
        if op[0] in ("CCX", "AND_C") and set(op[1:3]) == {12, 28} and op[3] == 30:
            print(f"  EXACT MATCH D2 at op#{k}: {op}")


def search_fold_k_deep(n_c=7):
    t0 = time.perf_counter()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v = q_in - 128
    base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    carries = j1_carries(D_in, v)
    feats = base + carries[:n_c]
    nf = len(feats)
    one = (1 << 255) - 1
    cc_one = [one] + [pack(f) for f in feats]
    X_full = np.column_stack([np.ones(255, dtype=np.uint8)] + [f.astype(np.uint8) for f in feats])
    y9 = pack((k_orig == 9).astype(np.uint8))
    y8 = pack((k_orig == 8).astype(np.uint8))
    y7 = pack((k_orig == 7).astype(np.uint8))
    y89 = y8 | y9
    y89_arr = (k_orig >= 8).astype(np.uint8)
    y8_arr = (k_orig == 8).astype(np.uint8)
    rng = random.Random(314159 + n_c)

    print(f"\n=== 2. DEEP FOLD_K SEARCH (n_c={n_c}, {nf} features) ===", flush=True)
    # Path A: Q1(rank-1) & Q2(rank-1) for g=[k>=8] + lo_pair(2 hyperplanes) -> 8.00 T!
    q1_pool = []
    seen = set()
    for t in range(15000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        L0_m, k0 = best_affine_on_subset(cc_one, S0, y7 & ~A, rng, tries=8)
        Bp_m, k1 = best_affine_on_subset(cc_one, S1, y7 & A, rng, tries=8)
        if k0 == 0 and k1 == 0: continue
        surv = y7 & ~(k0 | k1)
        sc = surv.bit_count()
        if sc <= 52 and surv not in seen:
            seen.add(surv)
            q1_pool.append((sc, L0_m, am, L0_m ^ Bp_m, surv))
    q1_pool.sort(key=lambda z: z[0])
    print(f"  Path A Q1 pool: {len(q1_pool)} hits, top10={[z[0] for z in q1_pool[:10]]}", flush=True)
    for qi, (sc, L0_1, A_1, B_1, surv) in enumerate(q1_pool[:25]):
        sub = y89 | surv
        idx = np.array([i for i in range(255) if (sub >> i) & 1], dtype=np.int64)
        cands = seeded_low_err_l0_u64(cc_one, X_full[idx], y89_arr[idx], sub, y89, rng, n_seeds=1024)
        best_ec = cands[0][0]
        seen_e = set()
        hit = None
        for ec, l0_m in cands[:60]:
            if ec > 26: break
            err = (eval_mask(cc_one, l0_m) ^ y89) & sub
            if err in seen_e: continue
            seen_e.add(err)
            if err == 0:
                hit = ("affine", l0_m); break
            rw = find_min_support_w(cc_one, err, sub & ~err, rng, tries=64)
            if rw is None: continue
            _, wm, w = rw
            b1 = solve([c & (sub & w) for c in cc_one], err)
            if b1 is not None:
                hit = ("rank1", (l0_m, wm, b1)); break
        if hit:
            print(f"  *** HIT Path A ({hit[0]} -> {'7.00' if hit[0]=='affine' else '8.00'} T!!): Q1 #{qi} surv={sc} best_ec={best_ec} ***", flush=True)
            print(f"      Q1={(L0_1, A_1, B_1)} Q2={hit[1]}", flush=True)
            break
        elif qi < 5:
            print(f"    Q1 #{qi} (surv={sc}, |sub|={sub.bit_count()}): best_L0_err={best_ec} -> no rank-1", flush=True)

    # Path B: fi(rank-1) = [k!=9 on k>=8], minimizing |y7 & fi| so PRE_EIGHT is rank-1 (8.00 T!)
    # AND testing seeded_low_err_l0 for PRE_EIGHT!
    print(f"  Path B: searching small |y7 & fi| for rank-1 PRE_EIGHT (-1.0 T -> 8.00 T!):", flush=True)
    b_pool = []
    seen_b = set()
    for t in range(10000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        p0 = solve([c & S0 for c in cc_one], y8 & S0)
        p1 = solve([c & S1 for c in cc_one], y8 & S1)
        if p0 is None or p1 is None: continue
        _, n0 = gf2_basis([c & S0 for c in cc_one])
        _, n1 = gf2_basis([c & S1 for c in cc_one])
        v0 = eval_mask(cc_one, p0) & (y7 & ~A); m0 = p0
        for nv in n0:
            vv = eval_mask(cc_one, nv) & (y7 & ~A)
            if (v0 ^ vv).bit_count() < v0.bit_count(): v0 ^= vv; m0 ^= nv
        v1 = eval_mask(cc_one, p1) & (y7 & A); m1 = p1
        for nv in n1:
            vv = eval_mask(cc_one, nv) & (y7 & A)
            if (v1 ^ vv).bit_count() < v1.bit_count(): v1 ^= vv; m1 ^= nv
        s8 = v0 | v1
        sc = s8.bit_count()
        if sc <= 58 and s8 not in seen_b:
            seen_b.add(s8)
            b_pool.append((sc, m0, am, m0 ^ m1, s8))
    b_pool.sort(key=lambda z: z[0])
    print(f"  Path B pool (|y7&fi|<=58): {len(b_pool)} hits, top10={[z[0] for z in b_pool[:10]]}", flush=True)
    for bi, (sc, m0, am, bm, s8) in enumerate(b_pool[:15]):
        sub8 = y8 | s8
        idx = np.array([i for i in range(255) if (sub8 >> i) & 1], dtype=np.int64)
        cands = seeded_low_err_l0_u64(cc_one, X_full[idx], y8_arr[idx], sub8, y8, rng, n_seeds=1024)
        best_ec = cands[0][0]
        seen_e = set()
        hit = None
        for ec, l0_m in cands[:60]:
            if ec > 26: break
            err = (eval_mask(cc_one, l0_m) ^ y8) & sub8
            if err in seen_e: continue
            seen_e.add(err)
            if err == 0: hit = ("affine", l0_m); break
            rw = find_min_support_w(cc_one, err, sub8 & ~err, rng, tries=64)
            if rw is None: continue
            _, wm, w = rw
            b1 = solve([c & (sub8 & w) for c in cc_one], err)
            if b1 is not None:
                hit = ("rank1", (l0_m, wm, b1)); break
        if hit:
            # Also check PRE_NINE cost on sub9 = y9 | (y7 & ~s8)!
            sub9 = y9 | (y7 & ~s8)
            p9_aff = solve([c & sub9 for c in cc_one], y9) is not None
            print(f"  *** HIT Path B PRE_EIGHT ({hit[0]} -> 8.00 T!!): B#{bi} |s8|={sc} best_ec={best_ec} p9_aff={p9_aff} ***", flush=True)
            print(f"      fi={(m0, am, bm)} PRE_EIGHT={hit[1]}", flush=True)
            break
        elif bi < 5:
            print(f"    B#{bi} (|s8|={sc}, |sub8|={sub8.bit_count()}): best_L0_err={best_ec} -> no rank-1", flush=True)
    print(f"  Done in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    find_div1_hit()
    search_fold_k_deep(n_c=7)
