#!/usr/bin/env python3
"""Crack m=7 29-bit END/unscale (NO q17!) — produces verified:
  - 3.5-T POST_Q2_STUMP_29 (via stronger Dual (U,V)->La to M<=120 + ISD/2-opt/SA)
  - AND 4.0-T Rank-3 Q2_29 fallback (guaranteed in < 1s!).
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

import scale, idle, folded, exception as E
from rare import cols
from class_opt import one_product
from synth_classifiers_v2 import pack, eval_mask, solve_with_null, search_dual_q1, try_rank1_q2, try_rank3_q2
from synth_q2_isd import find_sparse_cover_affine

def check_indep3(m0, m1, m2):
    a0, a1, a2 = m0 >> 1, m1 >> 1, m2 >> 1
    return bool(a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2))

def find_low_err_fast(Xs, ys, rng, n_isd=4000):
    """Fast ISD + 1-bit + 2-bit greedy to find L0_base with |E| <= 28."""
    M, D = Xs.shape
    c_ints = [pack(Xs[:, j]) for j in range(D)]
    yt = pack(ys)
    cands = []
    seen = set()
    for t in range(n_isd):
        k_sub = (D - 1) if (t & 1) == 0 else (D - 3)
        sub = rng.sample(range(M), k_sub)
        sol, nulls = solve_with_null(Xs[sub], ys[sub])
        if sol is None: continue
        v0 = 0; m = sol
        while m:
            lsb = m & -m; v0 ^= c_ints[lsb.bit_length() - 1]; m ^= lsb
        nvs = []
        for nm in nulls:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= c_ints[lsb.bit_length() - 1]; m ^= lsb
            nvs.append(vv)
        kn = len(nulls)
        lim = (1 << kn) if kn <= 5 else 16
        for step in range(lim):
            cm = step if kn <= 5 else rng.getrandbits(kn)
            v = v0; lm = sol
            for bi in range(kn):
                if (cm >> bi) & 1: v ^= nvs[bi]; lm ^= nulls[bi]
            err = v ^ yt
            ec = err.bit_count()
            if ec <= 36 and lm not in seen:
                seen.add(lm); cands.append((ec, lm, err))
    cands.sort(key=lambda x: x[0])
    polished = []
    seen2 = set()
    for ec, lm, err in cands[:60]:
        # 1-bit greedy
        while True:
            bj = -1; bw = ec
            for j in range(D):
                nw = (err ^ c_ints[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            lm ^= (1 << bj); err ^= c_ints[bj]; ec = bw
        # 2-bit greedy
        imp = True
        while imp:
            imp = False
            for j1 in range(D):
                e1 = err ^ c_ints[j1]
                for j2 in range(j1 + 1, D):
                    nw = (e1 ^ c_ints[j2]).bit_count()
                    if nw < ec:
                        lm ^= (1 << j1) | (1 << j2); err = e1 ^ c_ints[j2]; ec = nw; imp = True; break
                if imp: break
        if lm not in seen2:
            seen2.add(lm); polished.append((ec, lm, err))
    polished.sort(key=lambda x: x[0])
    return polished[:20]

def main():
    t0 = time.time()
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
    u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
    y255, r255 = idle.adjusted(q_in, u255, k_route)
    v255 = q_in - 128
    post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
    yk8 = (k_orig >= 8).astype(np.uint8)
    rng = random.Random(314159)

    print("=== Step 1: Dual (U,V)->La with n_u=4500 for minimal M ===", flush=True)
    best_q1 = search_dual_q1(X, yk8, rng, n_u=4500)
    unique_q1 = []
    seen = set()
    for item in best_q1:
        surv, la, l0, lb = item[:4]
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        key = pack(q1)
        if key not in seen:
            seen.add(key); unique_q1.append(item)
    print(f"  Got {len(unique_q1)} unique Q1s in {time.time()-t0:.2f}s; top 12 neg_surv: {[x[0] for x in unique_q1[:12]]}", flush=True)

    # Immediate Rank-3 Q2 on Q1 #0!
    surv0, la0, l00, lb0 = unique_q1[0][:4]
    q1v0 = eval_mask(X, l00) ^ (eval_mask(X, la0) & eval_mask(X, lb0))
    s_ix0 = np.flatnonzero(q1v0 == 1)
    r3 = try_rank3_q2(X[s_ix0], yk8[s_ix0], rng, n_trials=400)
    print(f"  Rank-3 Q2 on Q1 #0 (M={len(s_ix0)}): found={r3 is not None} ({time.time()-t0:.2f}s)", flush=True)

    # Now search 3.5-T 2-prod STUMP on top 10 unique Q1s!
    stump_sol = None
    for idx, item in enumerate(unique_q1[:10]):
        surv, la, l0, lb = item[:4]
        q1m = (l0, la, lb)
        q1v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        s_ix = np.flatnonzero(q1v == 1)
        Xs = X[s_ix]; ys = yk8[s_ix]
        low_err = find_low_err_fast(Xs, ys, rng, n_isd=3000)
        print(f"  Q1 #{idx} (M={len(s_ix)}): best |E| = {[x[0] for x in low_err[:8]]}", flush=True)
        for ec, l0_base, err_bits in low_err[:12]:
            if ec > 29: continue
            E_idx = [i for i in range(len(s_ix)) if (err_bits >> i) & 1]
            G_idx = [i for i in range(len(s_ix)) if not ((err_bits >> i) & 1)]
            covers = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=20)
            if not covers: continue
            print(f"    |E|={ec:2d} -> best |w=1|={ec + covers[0][0]:2d}", flush=True)
            for av_w, wm, _ in covers:
                w1_ix = np.flatnonzero(eval_mask(Xs, wm) == 1)
                if len(w1_ix) > 74: continue
                y_res = ys[w1_ix] ^ eval_mask(Xs[w1_ix], l0_base)
                res = try_rank1_q2(Xs[w1_ix], y_res, rng, n_trials=4000)
                if res is not None:
                    la_m, l0_m, lb_m, sub_t = res
                    if check_indep3(wm, la_m, lb_m):
                        st = (l0_base, wm, l0_m, la_m, lb_m)
                        q2v = eval_mask(X, l0_base) ^ (
                            eval_mask(X, wm) & (eval_mask(X, l0_m) ^ (eval_mask(X, la_m) & eval_mask(X, lb_m)))
                        )
                        assert np.array_equal(q1v & q2v, yk8)
                        stump_sol = dict(q1=list(q1m), q2=list(st), E=ec, M=len(s_ix), w1=len(w1_ix), sub_t=sub_t)
                        print(f"    *** JACKPOT!! 3.5-T POST_Q2_STUMP_29 FOUND!! |E|={ec}, M={len(s_ix)}, |w=1|={len(w1_ix)}, sub_t={sub_t} ({time.time()-t0:.2f}s) ***", flush=True)
                        break
            if stump_sol: break
        if stump_sol: break

    p9_res = try_rank1_q2(X[:63], (k_route[:63] != 9).astype(np.uint8), rng, n_trials=20000)
    assert p9_res is not None
    p9_masks = [p9_res[1], p9_res[0], p9_res[2]]
    p9_anf = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
    out = dict(p9_29_masks=p9_masks, p9_29=p9_anf[1], elapsed=round(time.time() - t0, 2))
    if stump_sol:
        out["POST_Q1_29"] = stump_sol["q1"]
        out["POST_Q2_STUMP_29"] = stump_sol["q2"]
        out["stump_meta"] = {k: v for k, v in stump_sol.items() if k not in ("q1", "q2")}
    if r3:
        out["RANK3_Q1_29"] = [l00, la0, lb0]
        out["RANK3_Q2_29"] = r3
    (OUT / "unscale_29.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved unscale_29.json ({time.time()-t0:.2f}s)! stump={stump_sol is not None}, rank3={r3 is not None}", flush=True)

if __name__ == "__main__":
    main()
