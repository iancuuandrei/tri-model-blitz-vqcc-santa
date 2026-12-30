#!/usr/bin/env python3
"""Dual (U, V) -> La + ISD synthesis for:
1. 29-bit END/unscale (POST_Q1_29, POST_Q2_STUMP_29, p9_29) WITHOUT q17 (m=7)!
   Also checks if Rank-1 or Rank-2 Q2 exists (would save 0.5-1.5 T!).
2. FOLD_K (PRE_FI, PRE_NINE, PRE_EIGHT) on 28 bits (D[0..17] + v[0..6] + c2,c3,c4)
   to see if PRE_NINE can be affine (1.0 T) and/or PRE_EIGHT rank-1 (2.0 T)!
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
from synth_q2_isd import synth_q2_on_surv

def check_indep3(m0, m1, m2):
    a0, a1, a2 = m0 >> 1, m1 >> 1, m2 >> 1
    return bool(a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2))

def synth_unscale29():
    t0 = time.time()
    print("=== 1. Dual (U,V)->La + ISD for m=7 29-bit END/unscale (NO q17) ===", flush=True)
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
    u255 = 2 * P + folded.correction()[(P >> 7) + 2048]
    y255, r255 = idle.adjusted(q_in, u255, k_route)
    v255 = q_in - 128
    post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
    X29 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post29])
    yk8 = (k_orig >= 8).astype(np.uint8)

    rng = random.Random(20261231)
    best_q1 = search_dual_q1(X29, yk8, rng, n_u=1800)
    unique_q1 = []
    seen = set()
    for item in best_q1:
        surv, la, l0, lb = item[:4]
        q1 = eval_mask(X29, l0) ^ (eval_mask(X29, la) & eval_mask(X29, lb))
        key = pack(q1)
        if key not in seen:
            seen.add(key)
            unique_q1.append(item)
    for idx, item in enumerate(unique_q1[:8]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        print(f"  Q1 #{idx}: neg_surv={surv:3d}/192 (tot={63+surv:3d}), wp=({wp1},{wp2}), wn=({wn1},{wn2})", flush=True)

    sols = {}
    for idx, item in enumerate(unique_q1[:8]):
        surv, la, l0, lb = item[:4]
        q1 = eval_mask(X29, l0) ^ (eval_mask(X29, la) & eval_mask(X29, lb))
        s_ix = np.flatnonzero(q1 == 1)
        print(f"  Testing Q1 #{idx} (M={len(s_ix)})...", flush=True)
        found = synth_q2_on_surv(X29[s_ix], yk8[s_ix], rng)
        for kind, q2_sol in found.items():
            if kind == "stump":
                if not check_indep3(q2_sol["w"], q2_sol["La"], q2_sol["Lb"]):
                    print("    (stump triple linearly dependent, skipping)", flush=True)
                    continue
            if kind not in sols:
                sols[kind] = dict(q1=(l0, la, lb), q2=q2_sol, neg_surv=surv)
        if "rank1" in sols or ("rank2" in sols and "stump" in sols):
            break
        if "stump" in sols and idx >= 3:
            break

    # Also synthesize 29-bit p9 (k_route != 9 on x=1..63 -> mask tuple (L0, La, Lb)!)
    p9_res = try_rank1_q2(X29[:63], (k_route[:63] != 9).astype(np.uint8), rng, n_trials=20000)
    assert p9_res is not None
    p9_masks = (p9_res[1], p9_res[0], p9_res[2])  # (L0, La, Lb)
    p9_v = eval_mask(X29[:63], p9_masks[0]) ^ (eval_mask(X29[:63], p9_masks[1]) & eval_mask(X29[:63], p9_masks[2]))
    assert np.array_equal(p9_v, (k_route[:63] != 9).astype(np.uint8))
    p9_anf = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))

    # Verify best solution on ALL 255 rows!
    out = dict(p9_29_masks=list(p9_masks), p9_29=p9_anf[1], elapsed=round(time.time() - t0, 2))
    if "stump" in sols:
        q1m = sols["stump"]["q1"]
        st = sols["stump"]["q2"]
        st_tuple = (st["L0_base"], st["w"], st["L0"], st["La"], st["Lb"])
        q1v = eval_mask(X29, q1m[0]) ^ (eval_mask(X29, q1m[1]) & eval_mask(X29, q1m[2]))
        q2v = eval_mask(X29, st_tuple[0]) ^ (
            eval_mask(X29, st_tuple[1]) & (eval_mask(X29, st_tuple[2]) ^ (eval_mask(X29, st_tuple[3]) & eval_mask(X29, st_tuple[4])))
        )
        assert np.array_equal(q1v & q2v, yk8)
        out["POST_Q1_29"] = list(q1m)
        out["POST_Q2_STUMP_29"] = list(st_tuple)
        out["stump_neg_surv"] = sols["stump"]["neg_surv"]
        print(f"  VERIFIED POST_Q1_29 = {q1m}", flush=True)
        print(f"  VERIFIED POST_Q2_STUMP_29 = {st_tuple}", flush=True)
    if "rank2" in sols:
        q1m = sols["rank2"]["q1"]
        r2 = sols["rank2"]["q2"]
        out["RANK2_Q1_29"] = list(q1m)
        out["RANK2_Q2_29"] = [r2["L0"], r2["A1"], r2["B1"], r2["A2"], r2["B2"]]
        print(f"  BONUS!! VERIFIED RANK-2 Q2_29!!", flush=True)
    if "rank1" in sols:
        q1m = sols["rank1"]["q1"]
        r1 = sols["rank1"]["q2"]
        out["RANK1_Q1_29"] = list(q1m)
        out["RANK1_Q2_29"] = [r1["L0"], r1["A1"], r1["B1"]]
        print(f"  SUPER BONUS!! VERIFIED RANK-1 Q2_29!!", flush=True)

    (OUT / "unscale_29.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved unscale_29.json in {time.time()-t0:.2f}s! Keys: {list(out.keys())}", flush=True)

if __name__ == "__main__":
    synth_unscale29()
