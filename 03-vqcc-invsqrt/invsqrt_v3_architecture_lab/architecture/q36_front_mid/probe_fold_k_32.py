# SPDX-License-Identifier: Apache-2.0
"""1. Audit the exact 2 CCX gates removed by skip/affine_erase in DIV1 and DIV2.
2. Search for <= 7.00 T or 8.00 T FOLD_K classifiers using D(18) + v(7) + c2..c8 (up to 32 features!).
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

import core, front, scale, affine_erase
from exception import adjust_pre_div2
from prefix import solve
from probe_skip import j1_carries, cols, pack
from search_scale_v2 import gf2_basis, eval_mask, best_affine_on_subset
from synth_scale_fast import find_min_support_w


def audit_affine_erase_2gates():
    print("=== 1. AUDIT EXACT 2 CCX GATES REMOVED BY affine_erase IN skip DIV1 & DIV2 ===")
    c = core.Tape(36)
    c.variant = 'root'
    c.fold_e_phase = c.bit()
    F, d, v = front.front_start(c)
    D = front.div1(c, d, v)
    F = scale.saturate(c, F, D, v)
    P = front.div2(c, D, v)
    # Build full forward+reverse of front only (just to test affine_erase on DIV1 and DIV2)
    undo = c.rev(c.ops)
    c.ops.extend(undo)
    lines = core.K.kmx_text(c, list(range(22))).splitlines()
    hits = affine_erase.find(lines)
    print(f"  affine_erase hits on front (NORM..DIV2): {len(hits)}")
    for idx, info in sorted(hits.items()):
        print(f"    line#{idx}: info={info}")
        lo = max(0, idx - 3); hi = min(len(lines), idx + 4)
        for j in range(lo, hi):
            mark = " <-- HIT" if j == idx else ""
            print(f"      [{j:5d}] {lines[j]}{mark}")


def search_fold_k(n_c=5):
    """Search FOLD_K classifiers with n_c carries (c2..c_{n_c+1}):
      Path A: Q1(rank-1) & Q2(rank-1) for g=[k>=8] + lo_pair(2 hyperplanes) for i=[k==8] -> 8.00 T!
      Path B: fi(rank-1) = [k!=9 on k>=8] + affine PRE_NINE (0 AND!) + stump/rank-1 PRE_EIGHT -> 7.00 or 8.00 T!
      Path C: pure 2-hyperplane or 3-hyperplane k==9 + rank-1/stump k==8!
    """
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v = q_in - 128
    base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    carries = j1_carries(D_in, v)
    feats = base + carries[:n_c]
    nf = len(feats)
    one = (1 << 255) - 1
    cc_one = [one] + [pack(f) for f in feats]
    y9 = pack((k_orig == 9).astype(np.uint8))
    y8 = pack((k_orig == 8).astype(np.uint8))
    y7 = pack((k_orig == 7).astype(np.uint8))
    y89 = y8 | y9

    rng = random.Random(2026 + n_c)
    print(f"\n=== 2. FOLD_K SEARCH (n_c={n_c}, {nf} features, 1+nf={nf+1} dims) ===")

    # --- Check Path B: fi = L0 ^ (A & B) with fi=1 on y8, fi=0 on y9! ---
    # For PRE_NINE to be AFFINE (saves -1.0 T -> 8.00 T immediately!), we need L9 == y9 on (y9 | (y7 & ~fi)),
    # AND for PRE_EIGHT to be RANK-1 (saves ANOTHER -1.0 T -> 7.00 T!), we need Q8 == y8 on (y8 | (y7 & fi))!
    # Wait: notice we can choose fi = A & B (1 on y8? No, rank-1 L0^(A&B)):
    # On S0 = (y8|y9)&~A, L0 must equal y8 on S0; on S1 = (y8|y9)&A, L0^B must equal y8 on S1!
    # Let's check how small |y7 & ~fi| AND |y7 & fi| can be, and test affine PRE_NINE + rank-1 PRE_EIGHT!
    best_p9_aff = 0
    best_r1_p8 = None
    for t in range(15000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        # Solve L0 == y8 on S0 (minimizing y7 & ~A & ~L0 or y7 & ~A & L0!)
        # Actually try solving L0 == y8 on S0 with random k7 targets = 1 (pushing k7 into fi=1 -> small ~fi!)
        # Wait: if we push k7 into ~fi, PRE_EIGHT gets fewer k7! If we push k7 into fi, PRE_NINE gets fewer k7!
        # Let's check BOTH directions!
        L0_m = solve([c & S0 for c in cc_one], y8 & S0)
        if L0_m is None: continue
        Bp_m = solve([c & S1 for c in cc_one], y8 & S1)
        if Bp_m is None: continue
        # Add random nullspace vectors of S0 and S1 to minimize ~fi or fi on y7?
        # Even simpler: check directly if solve on S0/S1 gave affine PRE_NINE or rank-1 PRE_EIGHT!
        fi = (eval_mask(cc_one, L0_m) & ~A) | (eval_mask(cc_one, Bp_m) & A)
        assert (fi & y89) == y8
        sub9 = y9 | (y7 & ~fi)
        sub8 = y8 | (y7 & fi)
        # Check affine PRE_NINE!
        if sub9.bit_count() <= nf + 15:
            l9 = solve([c & sub9 for c in cc_one], y9)
            if l9 is not None:
                best_p9_aff += 1
                if best_p9_aff <= 3:
                    print(f"  [HIT! AFFINE PRE_NINE (-1.0 T)!] |sub9|={sub9.bit_count()} |sub8|={sub8.bit_count()} fi=({L0_m},{am},{L0_m^Bp_m}) L9={l9}")
                # Check if PRE_EIGHT on sub8 is rank-1!
                if sub8.bit_count() <= 100:
                    # quick test
                    for _ in range(20):
                        w8 = rng.getrandbits(nf + 1)
                        W = eval_mask(cc_one, w8)
                        l0_8 = solve([c & (sub8 & ~W) for c in cc_one], y8 & ~W)
                        if l0_8 is None: continue
                        l1_8 = solve([c & (sub8 & W) for c in cc_one], y8 & W)
                        if l1_8 is not None:
                            print(f"  *** JACKPOT 7.00 T FOLD_K (AFFINE PRE_NINE + RANK-1 PRE_EIGHT)!! ***")
                            best_r1_p8 = (L0_m, am, L0_m ^ Bp_m, l9, l0_8, w8, l0_8 ^ l1_8)
                            break
                if best_r1_p8: break
    print(f"  Path B quick scan: affine_PRE_NINE hits={best_p9_aff}, 7.0T_jackpot={best_r1_p8 is not None}")

    # --- Check Path A: Q1(rank-1) & Q2(rank-1) for g=[k>=8] (with n_c carries) -> 8.00 T! ---
    # Use best_affine_on_subset to get super-small surv!
    q1_pool = []
    seen = set()
    for t in range(10000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        L0_m, k0 = best_affine_on_subset(cc_one, S0, y7 & ~A, rng, tries=6)
        Bp_m, k1 = best_affine_on_subset(cc_one, S1, y7 & A, rng, tries=6)
        if k0 == 0 and k1 == 0: continue
        surv = y7 & ~(k0 | k1)
        sc = surv.bit_count()
        if sc <= 45 and surv not in seen:
            seen.add(surv)
            q1_pool.append((sc, L0_m, am, L0_m ^ Bp_m, surv))
    q1_pool.sort(key=lambda z: z[0])
    print(f"  Path A Q1 pool (surv<=45): count={len(q1_pool)}, top10={[z[0] for z in q1_pool[:10]]}")
    # For top 20 Q1s, check if Q2 is PURE AFFINE (7.0 T!) or RANK-1 (8.0 T!)
    for qi, (sc, L0_1, A_1, B_1, surv) in enumerate(q1_pool[:20]):
        sub = y89 | surv
        if solve([c & sub for c in cc_one], y89) is not None:
            print(f"  *** JACKPOT 7.00 T FOLD_K (Path A AFFINE Q2) on Q1 #{qi} surv={sc}!! ***")
            break
        # Check rank-1 Q2 by splitting sub with random A2!
        # Wait: better, pick random L0_2 via solve on random subset of sub, check if err is affine-killable!
        pts = [i for i in range(255) if (sub >> i) & 1]
        hit_r1 = False
        for _ in range(500):
            samp = rng.sample(pts, min(nf - 1, len(pts)))
            sm = 0
            for idx in samp: sm |= 1 << idx
            l0 = solve([c & sm for c in cc_one], y89 & sm)
            if l0 is None: continue
            err = (eval_mask(cc_one, l0) ^ y89) & sub
            if err == 0:
                hit_r1 = True; break
            res_w = find_min_support_w(cc_one, err, sub & ~err, rng, tries=32)
            if res_w is None: continue
            _, wm, w = res_w
            b1 = solve([c & (sub & w) for c in cc_one], err)
            if b1 is not None:
                print(f"  [HIT! 8.00 T FOLD_K (Path A RANK-1 Q2)!] Q1 #{qi} surv={sc} (|sub|={sub.bit_count()})!")
                hit_r1 = True; break
        if hit_r1: break

    # Also test Path B WITH best_affine_on_subset minimizing |y7 & ~fi| AND |y7 & fi|!
    print(f"  Path B targeted (minimizing |y7 & fi| for rank-1 PRE_EIGHT + minimizing |y7 & ~fi| for affine PRE_NINE):")
    best_s8 = 999; best_s9 = 999
    for t in range(5000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        # We want fi == y8 on y89, and fi == 0 on y7 as much as possible (so sub8 = y8 | (y7&fi) is TINY!)
        # Note: best_affine_on_subset(cc_one, S_ones, S_kill) finds L == 1 on S_ones and L == 0 on as many S_kill as possible?
        # Let's check: here on S0, we want L0 == 1 on y8&~A, L0 == 0 on y9&~A AND L0 == 0 on y7&~A!
        # Wait: best_affine_on_subset solves L == 1 on first arg; so pass (y8&~A, (y9|y7)&~A) doesn't enforce L==0 on y9!
        # Instead just use gf2 nullspace on S0 = y89&~A!
        p0 = solve([c & S0 for c in cc_one], y8 & S0)
        p1 = solve([c & S1 for c in cc_one], y8 & S1)
        if p0 is None or p1 is None: continue
        _, n0 = gf2_basis([c & S0 for c in cc_one])
        _, n1 = gf2_basis([c & S1 for c in cc_one])
        # Greedy flip in nullspace to minimize |y7 & fi| (pushing k7 out of sub8) OR |y7 & ~fi| (pushing k7 out of sub9)
        v0 = eval_mask(cc_one, p0) & (y7 & ~A); m0 = p0
        for nv in n0:
            vv = eval_mask(cc_one, nv) & (y7 & ~A)
            if (v0 ^ vv).bit_count() < v0.bit_count():
                v0 ^= vv; m0 ^= nv
        v1 = eval_mask(cc_one, p1) & (y7 & A); m1 = p1
        for nv in n1:
            vv = eval_mask(cc_one, nv) & (y7 & A)
            if (v1 ^ vv).bit_count() < v1.bit_count():
                v1 ^= vv; m1 ^= nv
        s8_cnt = (v0 | v1).bit_count()
        if s8_cnt < best_s8:
            best_s8 = s8_cnt
            # Check if PRE_EIGHT on y8 | (v0|v1) is rank-1!
            sub8 = y8 | v0 | v1
            pts8 = [i for i in range(255) if (sub8 >> i) & 1]
            r1_ok = False
            for _ in range(300):
                samp = rng.sample(pts8, min(nf - 1, len(pts8)))
                sm = 0
                for idx in samp: sm |= 1 << idx
                l0 = solve([c & sm for c in cc_one], y8 & sm)
                if l0 is None: continue
                err = (eval_mask(cc_one, l0) ^ y8) & sub8
                if err == 0: r1_ok = True; break
                rw = find_min_support_w(cc_one, err, sub8 & ~err, rng, tries=32)
                if rw is None: continue
                if solve([c & (sub8 & rw[2]) for c in cc_one], err) is not None:
                    r1_ok = True; break
            print(f"    new min |y7&fi|={s8_cnt} (|sub8|={51+s8_cnt}), PRE_EIGHT_rank1={r1_ok}!")


if __name__ == "__main__":
    t0 = time.perf_counter()
    audit_affine_erase_2gates()
    search_fold_k(n_c=5)
    search_fold_k(n_c=7)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s")
