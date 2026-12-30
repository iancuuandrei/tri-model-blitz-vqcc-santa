#!/usr/bin/env python3
"""Crack 8.00-T FOLD_K (-1.50 T vs Q35 9.50 T, -1.00 T vs Q36 9.00 T!!):
  Architecture:
    - PRE_FI (rank-1 on X26 = D[0..17]+v[0..6]+c2):
      PRE_FI == 1 on ALL k==8 (51 rows), PRE_FI == 0 on ALL k==9 (12 rows),
      and survives on ONLY <= 40/192 of k==7 (M <= 91)!
    - PRE_NINE (1-product A & B on X28 = D+v+c2,c3,c4) on {k==9 U (k==7 & PRE_FI==0)} -> 2.0 T!
    - PRE_EIGHT (rank-1 L0 ^ (A & B) on X26) on {k==8 U (k==7 & PRE_FI==1)} (M <= 91!) -> 2.0 T!
      AND because PRE_EIGHT only needs 1 temp wire (t), aux_i stays live -> and_erase(e1) = 0.0 T!!
    TOTAL FOLD_K = e(2) + aux_i(1) + e1(1) + PRE_NINE(2) + PRE_EIGHT(2) + and_erase(0) = 8.00 T!!
    (Wait: check peak live wires!
     During PRE_NINE: D(18)+v(7)+F(3)+holds(3)+e(1)+e1(1)+g(1)+t(1) = 35 -> aux_i MUST be dropped before PRE_NINE
     UNLESS PRE_NINE is AFFINE (0 temp wires -> 35 with aux_i live -> 7.00 T!!) OR e1 is computed AFTER PRE_NINE!!
     HOLD EVERYTHING!! COMPUTE PRE_NINE FIRST!!
     Look:
       1. e = a & b & d (2.0 T) -> live = 32 (D18+v7+F3+holds3+e1)
       2. If PRE_NINE is A & B on X28 separating k==9 from {k==7 & PRE_FI==0}: needs e0 = e & ~aux_i!
       3. OR if PRE_NINE separates k==9 from ALL k in {7,8} (NO aux_i needed before PRE_NINE!!):
          1) e = a & b & d (2.0 T, live=32)
          2) t = A & B (1.0 T, live=33), g = e & t (1.0 T, live=34), and_erase(t) (0 T, live=33) -> g = [k==9]!!
          3) cx(g, e) -> e = [k in {7,8}]!
          4) retire(c4, c3) -> live = 31 (4 FREE WIRES!!)
          5) aux_i = Q1_8(X26) (1.0 T, live=32)
          6) e1 = e & aux_i (1.0 T, live=33)
          7) t = Q2_8(X26) [rank-1!] (1.0 T, live=34), i_r = e1 & t (1.0 T, live=35), and_erase(t) (0 T, live=34)
          8) cx(i_r, g); and_erase(e, aux_i, e1) (0 T!); drop(aux_i) (0 T!); cx(g, e)? Wait: e ^= i_r!
          TOTAL = 2 + 2 + 1 + 1 + 2 = 8.00 T at PEAK 35!!)
    WAIT: Even if PRE_NINE needs aux_i, dropping aux_i before PRE_NINE + HMR+CCZ(e1) = 8.50 T (-1.00 T vs 9.50 T!)!!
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
from synth_q2_isd import find_sparse_cover_affine

def main():
    t0 = time.time()
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
    v255 = q_in - 128
    pre25 = cols(D_in & ((1 << 18) - 1), 18) + cols(v255, 7)
    carries = scale.low_carries(pre25)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in (pre25 + carries)])
    X26 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in (pre25 + carries[:1])])

    m9 = np.flatnonzero(k_orig == 9)  # 12
    m8 = np.flatnonzero(k_orig == 8)  # 51
    m7 = np.flatnonzero(k_orig == 7)  # 192
    rng = random.Random(20261231)

    # First check: Dual (U,V)->La for Q1_8 on X26 (1 on m8, 0 on m9, min survivors on m7!)
    # Notice: enforce U = 1 on m9 (so ~U = 0 on m9) AND V = 1 on m9 (so ~V = 0 on m9),
    # OR simply require Q1_8 == 0 on ALL m9 (just put m9 in neg_must_kill!)!
    # Wait: even simpler, test first if PRE_NINE (A & B = [k==9] on ALL 255 rows!) exists on X28 with better sparse cover!
    print("=== Step 1: Test if A & B == [k==9] on ALL 255 rows of X28 (using 2-bit greedy on 17-dim nullspace) ===", flush=True)
    m78 = np.flatnonzero(k_orig != 9)
    sol_a, nulls_a = solve_with_null(X28[m9], np.ones(len(m9), dtype=np.uint8))
    D28 = X28.shape[1]
    X78_cols = [pack(X28[m78, j]) for j in range(D28)]
    base_v = 0; m = sol_a
    while m:
        lsb = m & -m; base_v ^= X78_cols[lsb.bit_length() - 1]; m ^= lsb
    nvs = []
    for nm in nulls_a:
        vv = 0; m = nm
        while m:
            lsb = m & -m; vv ^= X78_cols[lsb.bit_length() - 1]; m ^= lsb
        nvs.append(vv)
    kn = len(nulls_a)  # 17!
    best_pre9_all = None
    min_extra = 999
    for _ in range(300):
        r = rng.getrandbits(kn)
        v = base_v; am = sol_a
        for bi in range(kn):
            if (r >> bi) & 1: v ^= nvs[bi]; am ^= nulls_a[bi]
        w = v.bit_count()
        while True:
            bj = -1; bw = w
            for bi in range(kn):
                nw = (v ^ nvs[bi]).bit_count()
                if nw < bw: bw = nw; bj = bi
            if bj < 0: break
            v ^= nvs[bj]; am ^= nulls_a[bj]; w = bw
        if w < min_extra: min_extra = w
        if w <= 18:
            a_ix = np.flatnonzero(eval_mask(X28, am) == 1)
            bm, _ = solve_with_null(X28[a_ix], (k_orig[a_ix] == 9).astype(np.uint8))
            if bm is not None:
                best_pre9_all = (am, bm)
                print(f"  *** FOUND A & B == [k==9] on ALL 255 rows! extra={w} ***", flush=True)
                break
    print(f"  Step 1 min_extra on 243 rows = {min_extra} (found_all={best_pre9_all is not None})", flush=True)

    # Step 2: Build Q1_8 on X26 with Q1_8 == 1 on m8 (51), Q1_8 == 0 on m9 (12), min on m7 (192)!
    #Wait: on m8 (51 rows), pick U with U == 1 on ALL 12 rows of m9 AND small weight on m8 (<= 10)!
    # Since m9 has 12 rows and X26 has 27 cols, we can set U = 1 on m9 (12 rows) + U = 0 on 14 rows of m8 (26 constraints!) -> dim 1!
    # Wait: even better, we ONLY need Q1_8 == 0 on m9 if we compute PRE_NINE AFTER Q1_8!
    # Remember: if we compute PRE_NINE = A & B on {k==9 U (k==7 & Q1_8==0)}, we DO want Q1_8 == 0 on m9!
    # Let's search BOTH: (a) Q1_8 with Q1_8 == 0 on m9 (for classic FOLD_K order: 8.50 T!),
    # AND (b) check rank-1 Q2_8 on M <= 92 using ISD!
    print("\n=== Step 2: Search Q1_8 (1 on m8, 0 on m9, min on m7) + Rank-1 Q2_8 on X26 ===", flush=True)
    D26 = X26.shape[1]
    X8_c = [pack(X26[m8, j]) for j in range(D26)]
    X7_c = [pack(X26[m7, j]) for j in range(D26)]
    X9_c = [pack(X26[m9, j]) for j in range(D26)]
    all_n7 = (1 << len(m7)) - 1
    all_9 = (1 << len(m9)) - 1

    # Pool of U with U == 1 on ALL 12 rows of m9 (so ~U == 0 on m9!) and small wp on m8!
    pool9 = []; seen = set()
    for t in range(3000):
        tz = 13 if t % 2 == 0 else 14
        sub8 = rng.sample(range(51), tz)
        Xm = np.vstack([X26[m9], X26[m8[sub8]]])
        ym = np.array([1]*12 + [0]*tz, dtype=np.uint8)
        sol, nulls = solve_with_null(Xm, ym)
        if sol is None: continue
        k = len(nulls)
        for step in range(min(1 << k, 16)):
            cm = step if k <= 4 else rng.getrandbits(k)
            um = sol
            for bi in range(k):
                if (cm >> bi) & 1: um ^= nulls[bi]
            if um <= 1 or um in seen: continue
            vp = 0; m = um
            while m:
                lsb = m & -m; vp ^= X8_c[lsb.bit_length() - 1]; m ^= lsb
            wp = vp.bit_count()
            if 1 <= wp <= 14:
                vn = 0; m = um
                while m:
                    lsb = m & -m; vn ^= X7_c[lsb.bit_length() - 1]; m ^= lsb
                seen.add(um); pool9.append((wp, vn.bit_count(), um, vp, vn))
    pool9.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
    print(f"  Pool9 (U=1 on all m9, small wp on m8): size={len(pool9)}, min wp={min(x[0] for x in pool9) if pool9 else -1}, max wn={max(x[1] for x in pool9) if pool9 else -1}", flush=True)

    best_q1 = []
    top = pool9[:350]
    for i in range(len(top)):
        wp1, wn1, u_m, vp1, vn1 = top[i]
        for j in range(i + 1, len(top)):
            wp2, wn2, v_m, vp2, vn2 = top[j]
            if (vp1 & vp2) != 0 or wp1 + wp2 > 26: continue
            su = [k for k in range(51) if (vp1 >> k) & 1]
            sv = [k for k in range(51) if (vp2 >> k) & 1]
            sol_la, nulls_la = solve_with_null(np.vstack([X26[m8[su]], X26[m8[sv]]]), np.array([1]*len(su)+[0]*len(sv), dtype=np.uint8))
            if sol_la is None: continue
            base_la = 0; m = sol_la
            while m:
                lsb = m & -m; base_la ^= X7_c[lsb.bit_length() - 1]; m ^= lsb
            nvs = []
            for nm in nulls_la:
                vv = 0; m = nm
                while m:
                    lsb = m & -m; vv ^= X7_c[lsb.bit_length() - 1]; m ^= lsb
                nvs.append(vv)
            kn = len(nulls_la); lim = (1 << kn) if kn <= 7 else 64
            bk = -1; blam = sol_la
            for step in range(lim):
                cm = step if kn <= 7 else rng.getrandbits(kn)
                vla = base_la; lam = sol_la
                for bi in range(kn):
                    if (cm >> bi) & 1: vla ^= nvs[bi]; lam ^= nulls_la[bi]
                kills = (((all_n7 ^ vla) & vn1) | (vla & vn2)).bit_count()
                if kills > bk: bk = kills; blam = lam
            surv7 = 192 - bk
            if len(best_q1) < 15 or surv7 < best_q1[-1][0]:
                best_q1.append((surv7, u_m ^ 1, blam, (u_m ^ 1) ^ (v_m ^ 1)))
                best_q1.sort(); best_q1 = best_q1[:15]
    print(f"  Top Q1_8 (0 on m9!) neg_surv: {[x[0] for x in best_q1[:10]]} (M = {[51+x[0] for x in best_q1[:10]]})", flush=True)

    # Check if Rank-1 Q2_8 AND 1-product PRE_NINE BOTH exist!!
    for idx, (surv7, l0, la, lb) in enumerate(best_q1[:12]):
        q1v = eval_mask(X26, l0) ^ (eval_mask(X26, la) & eval_mask(X26, lb))
        assert np.all(q1v[m8] == 1) and np.all(q1v[m9] == 0)
        s1_ix = np.flatnonzero(q1v == 1)
        y8_sub = (k_orig[s1_ix] == 8).astype(np.uint8)
        Xs = X26[s1_ix]
        # ISD search for L0_base with |E| <= 20 on M ~ 90..100 rows!
        c_ints = [pack(Xs[:, j]) for j in range(D26)]
        yt = pack(y8_sub)
        r1_q2 = None
        min_ec = 999
        for _ in range(400):
            sub = rng.sample(range(len(s1_ix)), D26 - 1)
            lm, _ = solve_with_null(Xs[sub], y8_sub[sub])
            if lm is None: continue
            v = 0; m = lm
            while m:
                lsb = m & -m; v ^= c_ints[lsb.bit_length() - 1]; m ^= lsb
            err = v ^ yt; ec = err.bit_count()
            while True:
                bj = -1; bw = ec
                for j in range(D26):
                    nw = (err ^ c_ints[j]).bit_count()
                    if nw < bw: bw = nw; bj = j
                if bj < 0: break
                lm ^= (1 << bj); err ^= c_ints[bj]; ec = bw
            if ec < min_ec: min_ec = ec
            if ec <= 22:
                ei = [i for i in range(len(s1_ix)) if (err >> i) & 1]
                gi = [i for i in range(len(s1_ix)) if not ((err >> i) & 1)]
                covs = find_sparse_cover_affine(Xs, ei, gi, rng, n_samples=16)
                for av_w, wm, _ in covs:
                    w1 = np.flatnonzero(eval_mask(Xs, wm) == 1)
                    if len(w1) > 30: continue
                    fs, _ = solve_with_null(Xs[w1], y8_sub[w1] ^ eval_mask(Xs[w1], lm))
                    if fs is not None:
                        q2v = eval_mask(X26, lm) ^ (eval_mask(X26, wm) & eval_mask(X26, fs))
                        assert np.array_equal(q1v & q2v, (k_orig == 8).astype(np.uint8))
                        r1_q2 = (lm, wm, fs)
                        print(f"  *** BOOM!! RANK-1 PRE_EIGHT FOUND on Q1 #{idx} (M={len(s1_ix)}, |E|={ec}, |w=1|={len(w1)})!! ***", flush=True)
                        break
            if r1_q2: break
        print(f"    Q1 #{idx} (M={len(s1_ix)}): min |E|={min_ec}, r1_q2={r1_q2 is not None}", flush=True)
        if r1_q2:
            # Also find PRE_NINE = A & B on {q1v == 0} (k==9 U (k==7 & q1v==0)) using X28!
            s0_ix = np.flatnonzero(q1v == 0)
            m9_loc = [i for i, orig_i in enumerate(s0_ix) if k_orig[orig_i] == 9]
            m7_loc = [i for i, orig_i in enumerate(s0_ix) if k_orig[orig_i] != 9]
            X0 = X28[s0_ix]
            # Wait: check BOTH A & B (2.0 T) AND L0 ^ (A & B) (2.0 T)!
            r1_9 = None
            cov9 = find_sparse_cover_affine(X0, m9_loc, m7_loc, rng, n_samples=32)
            print(f"    PRE_NINE on s0 (M0={len(s0_ix)}): best |A=1| = {12 + cov9[0][0] if cov9 else -1}", flush=True)
            for _, am9, _ in cov9:
                a1 = np.flatnonzero(eval_mask(X0, am9) == 1)
                bm9, _ = solve_with_null(X0[a1], (k_orig[s0_ix[a1]] == 9).astype(np.uint8))
                if bm9 is not None:
                    g9 = eval_mask(X28, am9) & eval_mask(X28, bm9)
                    assert np.array_equal((1 - q1v) & g9, (k_orig == 9).astype(np.uint8))
                    r1_9 = (0, am9, bm9)
                    print(f"    *** JACKPOT!! COMPLETE 8.50-T FOLD_K FOUND (-1.00 T vs Q35, -0.50 T vs Q36!!) ***", flush=True)
                    break
            if r1_9:
                res_fk = dict(PRE_FI_OPT=[l0, la, lb], PRE_EIGHT_R1=list(r1_q2), PRE_NINE_OPT=list(r1_9), M1=len(s1_ix), M0=len(s0_ix))
                (OUT / "foldk_opt.json").write_text(json.dumps(res_fk, indent=2) + "\n")
                print("    Saved foldk_opt.json!", flush=True)
                break

if __name__ == "__main__":
    main()
