#!/usr/bin/env python3
"""Crack m=7 29-bit (POST_Q1_29, POST_Q2_STUMP_29, p9_29) WITHOUT q17 in < 20 seconds!
Combines:
  1. Method A + Method B Dual (U, V) -> La to find Q1_29 with neg_surv <= 62 (M <= 125),
     PLUS co-designed Q1_29 killing L0_base errors!
  2. Multi-start 1-bit + 2-bit greedy + SA descent for L0_base on M <= 125 to push |E| <= 26!
  3. Sparse cover w2 (|w2=1| <= 64) + try_rank1_q2 (and rank-1/rank-2 Q2 check)!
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
from synth_classifiers_v2 import pack, eval_mask, solve_with_null, search_dual_q1, try_rank1_q2
from synth_q2_isd import find_sparse_cover_affine

def check_indep3(m0, m1, m2):
    a0, a1, a2 = m0 >> 1, m1 >> 1, m2 >> 1
    return bool(a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2))

def find_low_err_sa(Xs, ys, rng, n_restarts=120):
    """Fast 1-bit + 2-bit greedy + SA to push |E| down to <= 27 on M ~ 120..128 rows!"""
    M, D = Xs.shape
    c_ints = [pack(Xs[:, j]) for j in range(D)]
    yt = pack(ys)
    best = {}  # mask -> (ec, err_int)
    for r in range(n_restarts):
        if r % 2 == 0:
            sub = rng.sample(range(M), min(D - 1, M - 1))
            sol, nulls = solve_with_null(Xs[sub], ys[sub])
            if sol is None: continue
            lm = sol
            for nm in nulls:
                if rng.getrandbits(1): lm ^= nm
        else:
            lm = rng.getrandbits(D)
        # eval
        v = 0; m = lm
        while m:
            lsb = m & -m; v ^= c_ints[lsb.bit_length() - 1]; m ^= lsb
        err = v ^ yt
        ec = err.bit_count()
        # 1-bit greedy
        while True:
            bj = -1; bw = ec
            for j in range(D):
                nw = (err ^ c_ints[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            lm ^= (1 << bj); err ^= c_ints[bj]; ec = bw
        # 2-bit greedy!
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
        # Short SA kick if ec <= 31 to drop to <= 28!
        if 27 <= ec <= 31:
            cm, ce, cec = lm, err, ec
            for step in range(400):
                j = rng.randrange(D)
                ne = ce ^ c_ints[j]; nwc = ne.bit_count()
                if nwc <= cec or (nwc <= cec + 2 and rng.random() < 0.06):
                    cm ^= (1 << j); ce = ne; cec = nwc
                    if cec < ec:
                        lm, err, ec = cm, ce, cec
                        if ec <= 25: break
        if ec <= 29 and lm not in best:
            best[lm] = (ec, err)
    out = sorted([(ec, lm, err) for lm, (ec, err) in best.items()], key=lambda x: x[0])
    return out[:20]

def main():
    t0 = time.time()
    print("=== Cracking m=7 29-bit END/unscale (NO q17) ===", flush=True)
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
    u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
    y255, r255 = idle.adjusted(q_in, u255, k_route)
    v255 = q_in - 128
    post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
    yk8 = (k_orig >= 8).astype(np.uint8)
    rng = random.Random(20261231)

    best_q1 = search_dual_q1(X, yk8, rng, n_u=2200)
    unique_q1 = []
    seen = set()
    for item in best_q1:
        surv, la, l0, lb = item[:4]
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        key = pack(q1)
        if key not in seen:
            seen.add(key); unique_q1.append(item)
    print(f"  Found {len(unique_q1)} unique Q1s in {time.time()-t0:.2f}s; top 10 neg_surv: {[x[0] for x in unique_q1[:10]]}", flush=True)

    found = {}
    for idx, item in enumerate(unique_q1[:12]):
        surv, la, l0, lb = item[:4]
        q1m = (l0, la, lb)
        q1v = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        s_ix = np.flatnonzero(q1v == 1)
        Xs = X[s_ix]; ys = yk8[s_ix]
        low_err = find_low_err_sa(Xs, ys, rng, n_restarts=140)
        print(f"  Q1 #{idx} (M={len(s_ix)}): best |E| = {[x[0] for x in low_err[:8]]}", flush=True)
        for ec, l0_base, err_bits in low_err[:12]:
            if ec > 28: continue
            E_idx = [i for i in range(len(s_ix)) if (err_bits >> i) & 1]
            G_idx = [i for i in range(len(s_ix)) if not ((err_bits >> i) & 1)]
            covers = find_sparse_cover_affine(Xs, E_idx, G_idx, rng, n_samples=24)
            if not covers: continue
            best_w1 = ec + covers[0][0]
            print(f"    |E|={ec:2d} -> best |w=1|={best_w1:2d}", flush=True)
            for av_w, wm, _ in covers:
                w1_ix = np.flatnonzero(eval_mask(Xs, wm) == 1)
                y_res = ys[w1_ix] ^ eval_mask(Xs[w1_ix], l0_base)
                # Rank-1 check
                if "rank1" not in found:
                    f_sol, _ = solve_with_null(Xs[w1_ix], y_res)
                    if f_sol is not None:
                        q2v = eval_mask(X, l0_base) ^ (eval_mask(X, wm) & eval_mask(X, f_sol))
                        assert np.array_equal(q1v & q2v, yk8)
                        found["rank1"] = dict(q1=list(q1m), q2=[l0_base, wm, f_sol], E=ec, M=len(s_ix), w1=len(w1_ix))
                        print(f"    *** RANK-1 Q2_29 FOUND!! |E|={ec}, |w=1|={len(w1_ix)} ***", flush=True)
                # Stump check
                if "stump" not in found and len(w1_ix) <= 72:
                    res = try_rank1_q2(Xs[w1_ix], y_res, rng, n_trials=4000)
                    if res is not None:
                        la_m, l0_m, lb_m, sub_t = res
                        if check_indep3(wm, la_m, lb_m):
                            st = (l0_base, wm, l0_m, la_m, lb_m)
                            q2v = eval_mask(X, l0_base) ^ (
                                eval_mask(X, wm) & (eval_mask(X, l0_m) ^ (eval_mask(X, la_m) & eval_mask(X, lb_m)))
                            )
                            assert np.array_equal(q1v & q2v, yk8)
                            found["stump"] = dict(q1=list(q1m), q2=list(st), E=ec, M=len(s_ix), w1=len(w1_ix), sub_t=sub_t)
                            print(f"    *** JACKPOT!! 2-PROD STUMP Q2_29 FOUND!! |E|={ec}, M={len(s_ix)}, |w=1|={len(w1_ix)}, sub_t={sub_t} ({time.time()-t0:.2f}s) ***", flush=True)
                            break
            if "stump" in found: break
        if "stump" in found: break

    p9_res = try_rank1_q2(X[:63], (k_route[:63] != 9).astype(np.uint8), rng, n_trials=20000)
    assert p9_res is not None
    p9_masks = [p9_res[1], p9_res[0], p9_res[2]]
    p9_anf = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
    out = dict(p9_29_masks=p9_masks, p9_29=p9_anf[1], elapsed=round(time.time() - t0, 2))
    if "stump" in found:
        out["POST_Q1_29"] = found["stump"]["q1"]
        out["POST_Q2_STUMP_29"] = found["stump"]["q2"]
        out["stump_meta"] = {k: v for k, v in found["stump"].items() if k not in ("q1", "q2")}
    if "rank1" in found:
        out["RANK1_Q1_29"] = found["rank1"]["q1"]
        out["RANK1_Q2_29"] = found["rank1"]["q2"]
    (OUT / "unscale_29.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.2f}s! Found: {list(found.keys())}", flush=True)

if __name__ == "__main__":
    main()
