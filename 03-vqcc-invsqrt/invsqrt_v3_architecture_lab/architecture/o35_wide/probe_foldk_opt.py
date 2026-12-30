#!/usr/bin/env python3
"""Probe FOLD_K compression on 28-bit pre-DIV2 signals (D[0..17] + v[0..6] + c2,c3,c4)
AND 26-bit (D[0..17] + v[0..6] + c2) — remember in FOLD_K:
  Baseline Q35: 9.50 T (e=2, aux_i=1, e1=1, PRE_NINE=2, PRE_EIGHT=3, HMR(e1) CCZ=0.5).
Can we drop FOLD_K to 7.0 - 8.0 T by:
  1. Finding PRE_FI (rank-1) on 26 bits (or 28 bits) such that:
     - PRE_FI = 1 on ALL k==8 (51 rows), PRE_FI = 0 on ALL k==9 (12 rows)
     - On PRE_FI==0 (12 k==9 + S0 of k==7): PRE_NINE is AFFINE (1.0 T instead of 2.0 T!)
       OR rank-1 (2.0 T), AND
     - On PRE_FI==1 (51 k==8 + S1 of k==7): PRE_EIGHT is RANK-1 (2.0 T instead of 3.0 T!!),
       which ALSO keeps aux_i live so e1 erases at 0.0 T (-0.5 T more!!)?!
  2. OR swapping roles: Q1 = [k>=8] filter -> Q2_stump -> P9 (just like o35_div2's SCALE = 9.5 T,
     but here e=2 + Q1/Q2/P9 — wait, let's check BOTH architectures!)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "o35_end"))

import scale, exception as E
from rare import cols
from synth_classifiers_v2 import pack, eval_mask, solve_with_null, try_rank1_q2

x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
v255 = q_in - 128
pre25 = cols(D_in & ((1 << 18) - 1), 18) + cols(v255, 7)
carries = scale.low_carries(pre25)  # [c2, c3, c4]
pre28 = pre25 + carries
pre26 = pre25 + carries[:1]

X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in pre28])
X26 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in pre26])

# Check current PRE_FI, PRE_NINE, PRE_EIGHT stats!
fi_v = eval_mask(X26, scale.PRE_FI[0]) ^ (eval_mask(X26, scale.PRE_FI[1]) & eval_mask(X26, scale.PRE_FI[2]))
print(f"Current PRE_FI (26-bit): on k==9: {fi_v[k_orig==9].sum()}/12, on k==8: {fi_v[k_orig==8].sum()}/51, on k==7: {fi_v[k_orig==7].sum()}/192 (0s on k==7: {(fi_v[k_orig==7]==0).sum()})")

# Look! On k==7, fi_v==1 has ~N1 rows, fi_v==0 has ~N0 rows!
# Notice TWO golden possibilities:
# (A) Make PRE_FI == 1 on k==8 (51 rows), PRE_FI == 0 on k==9 (12 rows) AND as FEW k==7 as possible (S1 small!),
#     so on (k==8 U S1), PRE_EIGHT is a SINGLE PRODUCT (A & B -> 2.0 T instead of 3.0 T, AND keeps aux_i live -> -0.5 T on e1 = -1.50 T TOTAL!!)!
#     Wait: if S1 is small (~10-20 rows -> total 61-71 rows in 26-bit or 28-bit space!), can PRE_EIGHT be RANK-1 (L0 ^ A&B)?!
#     Wait: for PRE_EIGHT = L0 ^ A&B: `t = A & B` (1 T), `t ^= L0` (0 T), `ccx(e1, t, i_r)` (1 T), `and_erase(t)` (0 T) -> 2.0 T & ONLY 1 TEMP WIRE!!
#     (Even better: what if PRE_EIGHT is A & B with L0=0?! Same 2.0 T!)
#     AND meanwhile, on (k==9 U S0) (size ~180), PRE_NINE is STILL a 1-product A & B (just like now, 2.0 T! Wait: in current skip,
#     PRE_NINE is A & B with L0=0 on 28-bit space! Wait: why is A & B = [k==9] on 12 + 100 rows even possible?!
#     BECAUSE k==9 ONLY HAS 12 ROWS!! For ANY 12 rows in 28-bit space, nullspace(12 rows) has dim 17!
#     Pick A == 1 on all 12 rows (kills half of S0 -> ~90 left), pick B == 1 on all 12 rows AND 0 on remaining? Wait: 12 + 17 = 29,
#     so pick A == 1 on all 12 rows with MINIMUM weight on S0 -> only ~15 rows of S0 survive A==1!!
#     Then 12 + 15 = 27 <= 29 -> solve B == 1 on 12 rows, B == 0 on those 15 rows -> EXACT A & B = [k==9] EVEN WHEN |S0| = 192 (ALL OF k==7!!)!!)
#
# WAIT A SECOND!! STOP EVERYTHING!! READ WHAT I JUST WROTE!!
# Check if A & B = [k == 9] works on ALL 255 ROWS (12 rows of k==9 vs ALL 243 rows of k in {7, 8}!!) — ZERO PRE_FI NEEDED FOR PRE_NINE!!
print("\n=== TEST 1: Does a 1-product (A & B) separate k==9 (12 rows) from ALL 243 (k in {7,8}) on X28?! ===")
rng = random.Random(2026)
m9 = np.flatnonzero(k_orig == 9)
m78 = np.flatnonzero(k_orig != 9)
m7 = np.flatnonzero(k_orig == 7)
m8 = np.flatnonzero(k_orig == 8)

from synth_q2_isd import find_sparse_cover_affine
cov9 = find_sparse_cover_affine(X28, m9.tolist(), m78.tolist(), rng, n_samples=16)
print(f"  Best A=1 on all 12 k==9 rows (avoiding ALL 243 k!=9): min extra 1s = {[c[0] for c in cov9[:8]]}")
for av_w, am, _ in cov9[:10]:
    a_ix = np.flatnonzero(eval_mask(X28, am) == 1)
    y9_sub = (k_orig[a_ix] == 9).astype(np.uint8)
    bm, _ = solve_with_null(X28[a_ix], y9_sub)
    if bm is not None:
        got = eval_mask(X28, am) & eval_mask(X28, bm)
        assert np.array_equal(got, (k_orig == 9).astype(np.uint8))
        print(f"  *** BOOM!! EXACT A & B == [k==9] ON ALL 255 ROWS!! (|A=1|={len(a_ix)}) masks=({am}, {bm}) ***", flush=True)
        break

# ALSO TEST 2: Search PRE_FI (rank-1 on X26) with PRE_FI == 1 on k==8 (51 rows), PRE_FI == 0 on k==9 (12 rows),
# and MINIMAL survivors on k==7! If neg_surv <= 25 (total <= 76), check if PRE_EIGHT is RANK-1 (2.0 T!) or AFFINE (1.0 T!!)!
print("\n=== TEST 2: Dual (U,V)->La search for PRE_FI on X26 (k==8 -> 1, k==9 -> 0, min k==7) ===")
# Wait: on X26 (27 cols), k==8 has 51 rows! Same Dual (U,V)->La on pos=k==8 (51 rows!), neg=k==7 U k==9 (204 rows),
# requiring Q1 == 0 on ALL 12 k==9 rows (or just ignoring k==9 since we can compute [k==9] FIRST on X28!!)!
# WAIT A SECOND!! IF [k==9] = e & (A & B) IS COMPUTED FIRST ON X28 (WITHOUT NEEDING PRE_FI OR e1 AT ALL!!):
#   1. e = a & b & d (2.0 T)
#   2. g = e & (A & B) = [k == 9] (2.0 T, using X28 = D+v+c2,c3,c4)
#   3. c.cx(g, e)  --> NOW e = [k in {7, 8}] (ONLY 243 ROWS, k==9 IS ALREADY GONE!!)
#   4. retire(c4, c3) -> frees 2 wires! Now we have D+v+c2 (26 bits) and 4 FREE WIRES!!
#   5. NOW compute i_r = e & [k == 8] on the 243 rows (51 pos, 192 neg)!
#      Wait: on 243 rows (51 pos, 192 neg) in 26-bit space:
#      - First filter: Q1(rank-1) = 1 on ALL 51 k==8 rows -> how few k==7 survive?!
#        On 51 pos rows in 27-col space, U can vanish on 26 pos rows (leaving ONLY 25 -> wait, even wp <= 12!!)!
#        Let's measure how few k==7 survive Q1 on 51 pos rows in X26!
#      - If Q1 leaves ONLY <= 35 k==7 rows (total <= 86 rows), check if Q2 is RANK-1 (2.0 T!)!!
#      - COUNT TOTAL FOLD_K COST:
#        e (2.0 T) + [k==9] (2.0 T) + Q1 (1.0 T) + e1 = e & Q1 (1.0 T) + Q2_rank1 (2.0 T) + and_erase(e1) (0.0 T) = **8.00 T**!!
#        (Wait: -1.50 T BELOW Q35 9.50 T AND -1.00 T BELOW Q36 skip 9.00 T!!)
#      - AND WHAT IF [k==8] = Q1 & Q2_affine?! **7.00 T** (-2.50 T)!!
X26_pos = X26[m8]   # 51 rows!
X26_neg = X26[m7]   # 192 rows!
D26 = X26.shape[1]  # 27
Xp_c = [pack(X26_pos[:, j]) for j in range(D26)]
Xn_c = [pack(X26_neg[:, j]) for j in range(D26)]
all_n7 = (1 << len(m7)) - 1

pool = []; seen = set()
for t in range(1800):
    tz = 23 if t % 3 == 0 else (24 if t % 3 == 1 else 22)
    sub = rng.sample(range(51), tz)
    _, nulls = solve_with_null(X26_pos[sub], np.zeros(tz, dtype=np.uint8))
    if not nulls: continue
    k = len(nulls)
    for step in range(1, min(1 << k, 32)):
        cm = step if k <= 5 else rng.randrange(1, 1 << k)
        um = 0
        for bi in range(k):
            if (cm >> bi) & 1: um ^= nulls[bi]
        if um <= 1 or um in seen: continue
        vp = 0; m = um
        while m:
            lsb = m & -m; vp ^= Xp_c[lsb.bit_length() - 1]; m ^= lsb
        wp = vp.bit_count()
        if 1 <= wp <= 15:
            vn = 0; m = um
            while m:
                lsb = m & -m; vn ^= Xn_c[lsb.bit_length() - 1]; m ^= lsb
            seen.add(um); pool.append((wp, vn.bit_count(), um, vp, vn))
pool.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
print(f"  X26 (51 pos) pool size={len(pool)}, min wp={min(x[0] for x in pool)}, max wn={max(x[1] for x in pool)}")

best_q1 = []
top = pool[:300]
for i in range(len(top)):
    wp1, wn1, u_m, vp1, vn1 = top[i]
    for j in range(i + 1, len(top)):
        wp2, wn2, v_m, vp2, vn2 = top[j]
        if (vp1 & vp2) != 0 or wp1 + wp2 > 26: continue
        su = [k for k in range(51) if (vp1 >> k) & 1]
        sv = [k for k in range(51) if (vp2 >> k) & 1]
        sol_la, nulls_la = solve_with_null(np.vstack([X26_pos[su], X26_pos[sv]]), np.array([1]*len(su) + [0]*len(sv), dtype=np.uint8))
        if sol_la is None: continue
        base_la = 0; m = sol_la
        while m:
            lsb = m & -m; base_la ^= Xn_c[lsb.bit_length() - 1]; m ^= lsb
        nvecs = []
        for nm in nulls_la:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= Xn_c[lsb.bit_length() - 1]; m ^= lsb
            nvecs.append(vv)
        kn = len(nulls_la); lim = (1 << kn) if kn <= 8 else 128
        bk = -1; blam = sol_la
        for step in range(lim):
            cm = step if kn <= 8 else rng.getrandbits(kn)
            vla = base_la; lam = sol_la
            for bi in range(kn):
                if (cm >> bi) & 1: vla ^= nvecs[bi]; lam ^= nulls_la[bi]
            kills = (((all_n7 ^ vla) & vn1) | (vla & vn2)).bit_count()
            if kills > bk: bk = kills; blam = lam
        surv7 = 192 - bk
        if len(best_q1) < 15 or surv7 < best_q1[-1][0]:
            best_q1.append((surv7, u_m ^ 1, blam, (u_m ^ 1) ^ (v_m ^ 1)))
            best_q1.sort(); best_q1 = best_q1[:15]

print(f"  Top X26 Q1_8 neg_surv (out of 192 k==7): {[x[0] for x in best_q1[:10]]} (total M = {[51+x[0] for x in best_q1[:10]]})", flush=True)
for idx, (surv7, l0, la, lb) in enumerate(best_q1[:8]):
    q1v = eval_mask(X26, l0) ^ (eval_mask(X26, la) & eval_mask(X26, lb))
    assert np.all(q1v[m8] == 1)
    # Restrict to k in {7, 8} (243 rows) where q1v == 1
    s_ix = np.array([i for i in range(255) if k_orig[i] != 9 and q1v[i] == 1])
    y8_sub = (k_orig[s_ix] == 8).astype(np.uint8)
    # Check affine first!
    aff, _ = solve_with_null(X26[s_ix], y8_sub)
    if aff is not None:
        print(f"  *** SUPER JACKPOT!! AFFINE Q2_8 ON M={len(s_ix)} (FOLD_K = 7.00 T!!) ***", flush=True)
        break
    # Check rank-1 Q2_8!
    r1 = try_rank1_q2(X26[s_ix], y8_sub, rng, n_trials=6000)
    if r1 is not None:
        print(f"  *** JACKPOT!! RANK-1 Q2_8 ON M={len(s_ix)} (FOLD_K = 8.00 T!! -1.50 T vs Q35, -1.00 T vs Q36!!) ***", flush=True)
        print(f"    Q1_8 = {(l0, la, lb)}")
        print(f"    Q2_8 = {(r1[1], r1[0], r1[2])} (found in {r1[3]} trials)")
        break
    else:
        # Also try ISD low-error affine -> rank-1!
        cov_test = None
        for _ in range(30):
            sub = rng.sample(range(len(s_ix)), 26)
            lm, _ = solve_with_null(X26[s_ix[sub]], y8_sub[sub])
            if lm is None: continue
            err = eval_mask(X26[s_ix], lm) ^ y8_sub
            if int(err.sum()) <= 25:
                ei = np.flatnonzero(err == 1).tolist(); gi = np.flatnonzero(err == 0).tolist()
                cs = find_sparse_cover_affine(X26[s_ix], ei, gi, rng, n_samples=8)
                for _, wm, _ in cs:
                    w1 = np.flatnonzero(eval_mask(X26[s_ix], wm) == 1)
                    fs, _ = solve_with_null(X26[s_ix[w1]], y8_sub[w1] ^ eval_mask(X26[s_ix[w1]], lm))
                    if fs is not None:
                        print(f"  *** JACKPOT (ISD)!! RANK-1 Q2_8 ON M={len(s_ix)} (FOLD_K = 8.00 T!!) ***", flush=True)
                        print(f"    Q1_8 = {(l0, la, lb)}")
                        print(f"    Q2_8 = {(lm, wm, fs)}")
                        cov_test = True; break
            if cov_test: break
        if cov_test: break
