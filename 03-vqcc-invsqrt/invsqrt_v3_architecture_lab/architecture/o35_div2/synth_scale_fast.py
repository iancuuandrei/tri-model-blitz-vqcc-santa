# SPDX-License-Identifier: Apache-2.0
"""Exact polynomial-time backwards-error synthesis of:
  - Q1(rank-1) & Q2(rank-1)  [8.0 T SCALE_rev = -8.0 T!]
  - Q1(rank-1) & Q2_STUMP    [9.5 T SCALE_rev = -6.5 T!]
on PURE P_enc + v (26 bits, ZERO extra D2_LOW wires, 6 free wires)!

Algorithm (derived from analyzing fusion36 POST_Q1 / POST_Q2_STUMP):
  1. Find rank-1 Q1 with minimal surviving zeros on Y0 (gives sub = Y1 | surv1, ~103-118 pts).
  2. Find affine L0 maximizing agreement with y on `sub` (via Walsh/coordinate descent + random subset solves)
     so error set E = {x in sub : L0(x) != y(x)} has |E| <= 26!
  3. Solve for affine w == 1 on ALL of E, hill-climbing nullspace of E to MINIMIZE |sub & w|!
     -> Now L0 == y on 100% of (sub & ~w) GUARANTEED!
  4. On (sub & w):
     (a) Check if y ^ L0 is affine -> Q2 = L0 ^ (w & B) is RANK-1 (8.0 T total SCALE_rev!!)!
     (b) Otherwise repeat steps 2-3 on (sub & w) to get (L1, La, Lb) -> Q2 = L0 ^ (w & (L1 ^ La*Lb)) is STUMP (9.5 T total SCALE_rev!!)!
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

def find_low_error_affines(cc_one, sub_mask, y_mask, rng, n_restarts=400, target_err=25):
    """Find affine forms L0 minimizing error count |{x in sub : L0(x) != y(x)}|!
    Method: pick random 24-point subset of sub, solve L0 == y on those 24 points,
    then 1-bit coordinate descent in GF(2)^{n+1} to minimize errors on all of sub!"""
    n = len(cc_one) - 1
    pts = [i for i in range(255) if (sub_mask >> i) & 1]
    cc_sub = [c & sub_mask for c in cc_one]
    yy = y_mask & sub_mask
    best = []
    seen = set()
    best_e = 999
    for r in range(n_restarts):
        # Start from either a random exact fit on 22 points or a random mask:
        if r % 2 == 0 and len(pts) > n:
            samp = rng.sample(pts, min(n - 2, len(pts)))
            sm = 0
            for idx in samp:
                sm |= 1 << idx
            m = solve([c & sm for c in cc_one], yy & sm)
            if m is None:
                m = rng.getrandbits(n + 1)
        else:
            m = rng.getrandbits(n + 1)
        err = eval_mask(cc_sub, m) ^ yy
        ec = err.bit_count()
        # Coordinate descent over single-bit flips + random pairs
        for _ in range(6):
            imp = False
            for bit in range(n + 1):
                ne = err ^ cc_sub[bit]
                nec = ne.bit_count()
                if nec < ec:
                    err = ne; ec = nec; m ^= (1 << bit); imp = True
            if not imp:
                break
        if ec < best_e:
            best_e = ec
        if ec <= target_err and err not in seen:
            seen.add(err)
            best.append((ec, m, err))
    best.sort(key=lambda x: x[0])
    return best_e, best

def find_min_support_w(cc_one, must1, avoid_mask, rng, tries=128):
    """Find affine w such that w == 1 on ALL must1, minimizing |(avoid_mask) & w|!
    Equivalently maximizing kills (w == 0) on avoid_mask!"""
    wm, killed = best_affine_on_subset(cc_one, must1, avoid_mask, rng, tries=tries)
    if killed == 0:
        return None
    w = eval_mask(cc_one, wm)
    assert (w & must1) == must1
    rem = avoid_mask & w
    return rem.bit_count(), wm, w

def synth_q2_on_sub(cc_one, sub_mask, y_mask, rng, max_l0_err=25, verbose=True):
    """Synthesize rank-1 Q2 OR 2.5-T stump Q2 on `sub_mask` matching `y_mask`!"""
    yy = y_mask & sub_mask
    # 0) Affine?
    s0 = solve([c & sub_mask for c in cc_one], yy)
    if s0 is not None:
        return ("affine_0T", s0)

    best_e, l0_cands = find_low_error_affines(cc_one, sub_mask, yy, rng, n_restarts=500, target_err=max_l0_err)
    if verbose:
        print(f"    sub={sub_mask.bit_count()} pts: best L0 err={best_e}, cands<={max_l0_err}: {len(l0_cands)}", flush=True)
    best_stump = None
    for idx, (ec, l0_m, err) in enumerate(l0_cands[:60]):
        if err == 0:
            return ("affine_0T", l0_m)
        ok_pts = sub_mask & ~err
        res_w = find_min_support_w(cc_one, err, ok_pts, rng, tries=128)
        if res_w is None:
            continue
        rem_ok, wm, w = res_w
        m1 = sub_mask & w  # size = ec + rem_ok!
        y1 = (yy ^ eval_mask(cc_one, l0_m)) & m1  # target on m1 (note y1 == err on m1!)
        assert y1 == err
        # Check if y1 is AFFINE on m1 -> RANK-1 Q2!!
        b1 = solve([c & m1 for c in cc_one], y1)
        if b1 is not None:
            # Verify!
            q2 = eval_mask(cc_one, l0_m) ^ (w & eval_mask(cc_one, b1))
            assert (q2 & sub_mask) == yy
            return ("rank1_1T!", (l0_m, wm, b1))
        # Otherwise try STUMP on m1: find L1 with low error on m1, then La == 1 on err2, then Lb!
        if m1.bit_count() <= 72:
            be2, l1_cands = find_low_error_affines(cc_one, m1, y1, rng, n_restarts=150, target_err=24)
            for ec2, l1_m, err2 in l1_cands[:25]:
                if err2 == 0:
                    return ("rank1_1T!", (l0_m, wm, l1_m))
                ok2 = m1 & ~err2
                res_a = find_min_support_w(cc_one, err2, ok2, rng, tries=64)
                if res_a is None:
                    continue
                rem_ok2, am, A = res_a
                m2 = m1 & A
                y2 = (y1 ^ eval_mask(cc_one, l1_m)) & m2
                assert y2 == err2
                lb_m = solve([c & m2 for c in cc_one], y2)
                if lb_m is not None:
                    # Verify full stump!
                    q2 = eval_mask(cc_one, l0_m) ^ (w & (eval_mask(cc_one, l1_m) ^ (A & eval_mask(cc_one, lb_m))))
                    assert (q2 & sub_mask) == yy
                    return ("stump_2.5T!", (l0_m, wm, l1_m, am, lb_m))
    return ("none", best_e)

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

    cols_Pv = [((w >> b) & 1) for w, nb in [(P_enc, 20), (v255, 6)] for b in range(nb)]
    cc_one = [one] + [pack(c) for c in cols_Pv]
    rng = random.Random(2026)

    # First find best rank-1 Q1s for k>=8 (63 vs 192) and k==8 (51 vs 192)!
    from search_scale_v4 import find_best_q1_smart

    for tname, yy, y0, fp01 in [
        ("k>=8 (63 vs 192)", y89, y7, True),
        ("k==8 (51 vs 192)", y8, y7, False),
    ]:
        print(f"\n================ {tname} on PURE P_enc + v (26b) ================", flush=True)
        best, q1_list = find_best_q1_smart(cc_one, yy, y0, trials=6000, seed=11, force_p01_equal=fp01)
        seen = set()
        tested = 0
        for sc, L0_1, A_1, B_1, surv in q1_list:
            if surv in seen:
                continue
            seen.add(surv)
            sub = yy | surv
            print(f"  Testing Q1 #{tested} (surv={sc}, sub={sub.bit_count()} pts):", flush=True)
            res = synth_q2_on_sub(cc_one, sub, yy, rng, max_l0_err=25)
            print(f"    RESULT: {res[0]}", flush=True)
            if res[0] in ("affine_0T", "rank1_1T!", "stump_2.5T!"):
                print(f"    *** FOUND {res[0]} on PURE P_enc+v (26b)!! ***", flush=True)
                print(f"    Q1 = {(L0_1, A_1, B_1)}", flush=True)
                print(f"    Q2 = {res[1]}", flush=True)
                # Double-check on ALL 255 points!
                q1_v = eval_mask(cc_one, L0_1) ^ (eval_mask(cc_one, A_1) & eval_mask(cc_one, B_1))
                if res[0] == "rank1_1T!":
                    l0, wm, bm = res[1]
                    q2_v = eval_mask(cc_one, l0) ^ (eval_mask(cc_one, wm) & eval_mask(cc_one, bm))
                elif res[0] == "stump_2.5T!":
                    l0, wm, l1, am, lb = res[1]
                    q2_v = eval_mask(cc_one, l0) ^ (eval_mask(cc_one, wm) & (eval_mask(cc_one, l1) ^ (eval_mask(cc_one, am) & eval_mask(cc_one, lb))))
                else:
                    q2_v = eval_mask(cc_one, res[1])
                assert (q1_v & q2_v & (yy | y0)) == yy, "EXACT VERIFICATION FAILED!"
                print(f"    EXACT VERIFICATION PASSED ON ALL {(yy|y0).bit_count()} POINTS!!", flush=True)
                if res[0] in ("affine_0T", "rank1_1T!"):
                    break
            tested += 1
            if tested >= 6:
                break

    print(f"\nElapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
