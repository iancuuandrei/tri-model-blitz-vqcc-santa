# SPDX-License-Identifier: Apache-2.0
"""Synthesize exact compressed SCALE_rev masks (Q1, Q2, lo_pair) for j6_1 frontend (`p_j6_1.npy`).

Target: <= 9.50 T SCALE_rev (10.50 T SCALE total), matching o35_div2/div2_scale_opt.py
(and checking whether j6_1 admits an even cheaper rank-1 Q2 at 8.00 T or rank-2 Q2 at 9.00 T!).
"""
import os, sys, json, time, random
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
O35_DIV2 = HERE.parent / "o35_div2"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", O35_DIV2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from prefix import solve
from search_scale_v2 import pack, gf2_basis, eval_mask, best_affine_on_subset
from find_scale_killer import seeded_low_err_l0, try_synth_on_q1

def main():
    t0 = time.time()
    db = np.load(HERE / "p_j6_1.npy", mmap_mode="r")
    k255 = db["k"][:255].astype(np.int64)
    v255 = db["q"][:255].astype(np.int64) - 64
    P_enc = db["p"][:255].astype(np.int64)
    assert int(k255.min()) == 7 and int((k255 >= 8).sum()) == 63 and int((k255 == 9).sum()) == 12

    one = (1 << 255) - 1
    y9 = pack((k255 == 9).astype(int))
    y8 = pack((k255 == 8).astype(int))
    y7 = pack((k255 == 7).astype(int))
    y89 = y8 | y9
    y89_arr = (k255 >= 8).astype(np.uint8)

    cols_Pv = [((w >> b) & 1) for w, nb in [(P_enc, 20), (v255, 6)] for b in range(nb)]
    cc_one = [one] + [pack(c) for c in cols_Pv]
    X_full = np.column_stack([np.ones(255, dtype=np.uint8)] + [c.astype(np.uint8) for c in cols_Pv])
    py_rng = random.Random(202601)

    print("=== Step 1: Collecting best rank-1 Q1s for k>=8 on j6_1 P_enc+v (26b) ===", flush=True)
    q1_pool = []
    seen = set()
    for t in range(35000):
        am = py_rng.getrandbits(27)
        if t % 3 != 0:
            b0 = (am >> 1) & 1
            am = (am & ~4) | (b0 << 2)
        if (am >> 1) == 0:
            continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A
        S1 = y89 & A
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

    print("\n=== Step 2: Seeded L0 + STUMP/RANK1 synthesis for j6_1 k>=8 ===", flush=True)
    found = None
    for qi, (sc, L0_1, A_1, B_1, surv) in enumerate(q1_pool[:35]):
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
            print(f"  *** EXACT VERIFIED j6_1 h = [k>=8] ({res[0]}) ON ALL 255 POINTS!! ***", flush=True)
            break

    assert found is not None, "Failed to find Q1 & Q2_stump for j6_1!"

    print("\n=== Step 3: Exact 2-hyperplane lo_pair for j6_1 t = h & L1 & L2 ===", flush=True)
    _, nulls9 = gf2_basis([c & y9 for c in cc_one])
    nvals8 = [eval_mask(cc_one, nm) & y8 for nm in nulls9]
    d9 = len(nulls9)
    vals8 = [0] * (1 << d9)
    msks9 = [1] * (1 << d9)
    for i in range(d9):
        step = 1 << i
        nm = nulls9[i]
        nv = nvals8[i]
        for j in range(step):
            vals8[j | step] = vals8[j] ^ nv
            msks9[j | step] = msks9[j] ^ nm
    order = sorted(range(1, 1 << d9), key=lambda i: vals8[i].bit_count(), reverse=True)
    lo_pair = None
    for a in order[:500]:
        rem = y8 ^ vals8[a]
        for b in order:
            if (vals8[b] & rem) == rem:
                lo_pair = (msks9[a], msks9[b])
                break
        if lo_pair:
            break
    assert lo_pair is not None
    assert (eval_mask(cc_one, lo_pair[0]) & eval_mask(cc_one, lo_pair[1]) & y89) == y9
    print(f"  EXACT VERIFIED j6_1 lo_pair = {lo_pair}", flush=True)

    out = dict(
        mode="j6_1",
        kind=found[0],
        SCALE_Q1=list(found[1]),
        SCALE_Q2=list(found[2]) if isinstance(found[2], tuple) else found[2],
        SCALE_LO_PAIR=list(lo_pair),
        elapsed_s=round(time.time() - t0, 2),
    )
    out_path = HERE / "j61_front_scale_masks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path} in {out['elapsed_s']}s!", flush=True)

if __name__ == "__main__":
    main()
