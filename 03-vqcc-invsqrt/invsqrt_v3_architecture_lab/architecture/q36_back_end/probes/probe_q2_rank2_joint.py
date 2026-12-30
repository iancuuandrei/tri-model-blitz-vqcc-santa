# SPDX-License-Identifier: Apache-2.0
"""Joint Rank-2 Q2 synthesizer for END.class (target: 9.50 T -> 9.00 T, -0.50 T, 0 CCZ!).
Strategy:
  1. Build 255-row POST table (30 bits + const = 31 cols) for baseline skip (and parameterized for any post!).
  2. Find MANY low-survivor Rank-1 Q1 masks (Method B / Stern-ISD: try to get total survivors <= 118-124!).
  3. On the survivors (S = {x : Q1(x) == 1}, |S| ~ 120-126, with ~63 k>=8 and ~57-63 k=7):
     Search for Rank-2 Q2 = L0 ^ (A1 & B1) ^ (A2 & B2) JOINTLY (all 93 DOF, NOT fixing L0 first!):
     HOW TO SOLVE RANK-2 EXACTLY OVER 31 COLS?
       Notice: Q2 == y on S  <=>  y ^ (A1 & B1) is RANK-1 (L0 ^ (A2 & B2)) on S!!
       AND a function g on S is RANK-1 (L0 ^ (A2 & B2))  <=>  there exists a mask A2 (1 bit per col)
       such that g is AFFINE on {x in S : A2(x) == 0}!!
       WAIT A SECOND!! Even stronger:
       If g is affine on {A2 == 0} (giving L0!) AND (g ^ L0) vanishes on {A2 == 0}, then on {A2 == 1},
       g ^ L0 must equal B2 (also affine on {A2 == 1})!
       Wait: for ANY pair of linear forms (A1, A2):
       On the 4 quadrants of (A1(x), A2(x)) in S:
         - (0, 0): y == L0           (affine!)
         - (1, 0): y == L0 ^ B1      (affine!)
         - (0, 1): y == L0 ^ B2      (affine!)
         - (1, 1): y == L0 ^ B1 ^ B2 (affine!)
       HOLD EVERYTHING!! THAT IS A PURE LINEAR SYSTEM IN (L0, B1, B2) (93 VARIABLES) FOR ANY FIXED (A1, A2)!!
       Wait: for ANY fixed (A1, A2) in F_2^31 x F_2^31:
         Matrix M(A1, A2) has |S| rows (~122 rows) and 93 columns:
           [X_S | diag(A1) X_S | diag(A2) X_S] @ [L0; B1; B2] == y_S (mod 2)!!
       COUNT THE NUMBERS:
         - 93 columns vs 122 rows -> only ~29 excess constraints (vs 62 excess for rank-1)!
         - Even better: if |S| = 122 and we pick A1 so {A1 == 0} has ~60 rows and {A1 == 1} has ~62 rows,
           we can do COORDINATE DESCENT / SIMULATED ANNEALING on (A1, A2) minimizing the GF(2) residual
           (dimension of inconsistency = rank([M|y]) - rank(M), or Hamming distance of best [L0,B1,B2])!!
         - Wait: EVEN BETTER!! In alternating minimization:
           1. Fix (A1, A2), solve min-Hamming (or exact GF(2)!) for (L0, B1, B2)!
           2. Fix (B1, B2), swap roles of (A1,A2) <-> (B1,B2)!! Because A1&B1 + A2&B2 is SYMMETRIC in (A, B)!!
              Solve [X_S | diag(B1) X_S | diag(B2) X_S] @ [L0; A1; A2] == y_S (mod 2)!!
           3. Or fix (A1, B1) and minimize Hamming / search A2 -> exact GF(2) solve!
           4. Wait: in fact, check the EXACT rank deficiency `def(A1, A2) = |S| - rank(M(A1, A2))`!
              If `|S| <= 122` and `rank(M) = 93`, probability of random (A1, A2) hitting exact consistency is `2^{-29}`
              UNLESS we use **targeted / ISD / bit-flip local search** on `(A1, A2)` minimizing the number of
              contradictions (number of violated rows in the RREF consistency check, OR number of Hamming errors
              of `y ^ L0 ^ A1*B1 ^ A2*B2`!)!!
              Wait: with bit-flip SA minimizing `min_{L0,B1,B2} Hamming(y, L0 ^ A1*B1 ^ A2*B2)` (or alternating
              exact-linear-Hamming / greedy-L0-B1-B2 + flipping 1 bit of A1/A2), let's see how fast error drops to ZERO!
"""
import os, sys, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from rare import cols
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import POST_Q1, _mask_eval

def get_post_table():
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = adjusted(q_in, u, k_route)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(len(x), dtype=np.uint8)] + [c.astype(np.uint8) for c in post])
    y_hi = (k_orig >= 8).astype(np.uint8)
    return X, y_hi, k_orig

def gf2_rref_inconsistency(M, y):
    """M is R x C uint8, y is R uint8.
    Returns (consistent: bool, sol: C uint8 or None, rank: int, n_inconsistent_rows: int).
    Note: packing ROWS as C-bit ints? No, packing COLUMNS as R-bit ints gives rank,
    packing ROWS as (C+1)-bit ints gives exact # of pivot-free rows that have RHS=1 after elimination?
    No, even cleaner: pack ROWS as (C+1)-bit Python ints (top bits = C cols, bit 0 = y)!
    Wait: put columns in bits 1..C, RHS in bit 0!
    Then a row with columns==0 and bit 0==1 is an inconsistent row (0 == 1)!
    Count how many independent null-combinations of rows give 0 == 1? Actually just 1 bit (consistent or not)
    when reduced — to get a SMOOTH objective (distance to feasibility), compute the rank of M on rows
    OR find the max subset of rows consistent (greedy), OR simpler:
    Use bitset columns on R rows -> get basis B of size r (r <= C) and residual z of y mod colspace(M)!
    Wait: the Hamming weight of z in a fixed row-echelon ordering is the # of rows that fail to be matched
    by the unique solution on the pivot rows!!
    """
    R, C = M.shape
    # Pack columns as R-bit Python ints (bit i = row i)
    cols_pk = [int.from_bytes(np.packbits(M[:, j], bitorder="little"), "little") for j in range(C)]
    y_pk = int.from_bytes(np.packbits(y, bitorder="little"), "little")
    # Build RREF on columns! Wait: to get exact residual weight on non-pivot rows, we want
    # pivot rows in the TOP positions (actually any basis of R rows!).
    # Track pivot_row -> (col_vec, col_mask)
    pivs = {}
    for j, w in enumerate(cols_pk):
        cm = 1 << j
        while w:
            p = (w & -w).bit_length() - 1  # LSB pivot row!
            if p not in pivs:
                pivs[p] = (w, cm)
                break
            bw, bcm = pivs[p]
            w ^= bw; cm ^= bcm
    # Reduce y_pk using pivs in ascending order of p!
    z = y_pk; sol_m = 0
    for p in sorted(pivs.keys()):
        if (z >> p) & 1:
            bw, bcm = pivs[p]
            z ^= bw; sol_m ^= bcm
    err = z.bit_count()
    return err, len(pivs), sol_m

def find_low_survivor_q1(X, y_hi, n_trials=4000, seed=7):
    """Find best Rank-1 Q1 = L0 ^ (A & B) with Q1==1 on all 63 y_hi==1 rows and minimal k=7 survivors!
    Method: pick A (31-bit mask) so on y_hi==1, A==0 has some subset S0 and A==1 has S1;
    actually even simpler: on y_hi==1, Q1 = 1  <=>  ~Q1 = 0  <=>  (~L0) ^ (A & B) == 0!
    Wait: ~Q1 = (1 ^ L0) ^ (A & B) vanishes on all 63 rows of y_hi==1.
    Just use the dual method: pick A1, B1 vanishing on y_hi==1? NO: L0 can be nonzero on y_hi==1!
    Better: pick A freely; let H0 = {y_hi==1, A==0}, H1 = {y_hi==1, A==1}.
    We need: L0 == 1 on H0, and L0 ^ B == 1 on H1!
    Since |H0| ~ 31 and |H1| ~ 32, BOTH are almost always solvable on 31 columns if |H0| <= 30 and |H1| <= 31?
    Wait: |H0| + |H1| = 63, so at least one has >= 32 rows -> needs rank <= 30 on that side (Wait: X has rank 31 on 255 rows,
    so any 31 rows are usually independent, meaning H0 <= 31 and H1 <= 31 -> IMPOSSIBLE if |H0|+|H1|=63 UNLESS
    the 63 rows have a linear dependency!! Wait: 63 rows of 31 cols -> any subset of size 31 has rank <= 31,
    and to force L0==1 on H0 (where const col 0 IS in X!), L0=1 ALWAYS solves L0==1 on ANY subset!
    AHA!! Because constant 1 IS column 0 of X, `L0 = 1` solves `L0 == 1` on H0, then `B = 0` solves `L0^B == 1` on H1!
    More generally: `1 ^ L0` must vanish on H0 (nullspace of X[H0]!), and `1 ^ L0 ^ B` must vanish on H1 (nullspace of X[H1]!)!
    SO: pick ANY nonzero vector u in Null(X[H0]) (exists iff |H0| <= 30, or rank(X[H0]) < 31!),
    and ANY nonzero vector v in Null(X[H1]) (exists iff |H1| <= 30? Wait: if |H0|=30 then |H1|=33, rank(X[H1])=31 so Null(X[H1])={0} -> v=0 -> B = u -> Q1 = 1 ^ u ^ (A & u) = 1 ^ ((1^A) & u)!
    WAIT A SECOND!! THAT'S LITERALLY `~Q1 = U & V` where `U = 1^A` vanishes on H1 and `V = u` vanishes on H0!!
    Every rank-1 Q1 that is 1 on all 63 k>=8 rows is EQUIVALENT to `~Q1 = U & V` where `(U==0 or V==0)` on ALL 63 k>=8 rows —
    wait, ONLY if `1 ^ L0` is in span(A, B)? No: `~Q1 = L0' ^ (A & B)` can vanish on 63 rows ONLY if `L0' = 0` on `{A=0}` and `L0' = B` on `{A=1}` -> i.e. `L0' in Null(H0)` and `L0'^B in Null(H1)`!
    If `|H0| <= 30`, `Null(H0)` is nontrivial (`u != 0`), and `|H1| >= 33` usually has `Null(H1) = {0}` -> so `L0' = u, B = u`, giving `~Q1 = (1^A) & u`!
    WAIT: What if `A` is chosen so `X[H0]` has rank <= 30 AND `X[H1]` has rank <= 30?
    Actually, `~Q1 = (1^A) & u` ALREADY HAS `u` vanishing on `H0`, `1^A` vanishing on `H1`, and `~Q1 = 1` whenever `A=0 AND u=1` on `k=7` -> that kills ~25% of k=7! Wait: WHY did `POST_Q1` kill 123/192 (64%!!) of k=7?!
    CHECK `POST_Q1` right now!!
    """
    X_hi = X[y_hi == 1]
    X_lo = X[y_hi == 0]
    L0, A, B = POST_Q1
    v_hi = _mask_eval(X_hi, L0) ^ (_mask_eval(X_hi, A) & _mask_eval(X_hi, B))
    v_lo = _mask_eval(X_lo, L0) ^ (_mask_eval(X_lo, A) & _mask_eval(X_lo, B))
    a_hi = _mask_eval(X_hi, A); b_hi = _mask_eval(X_hi, B); l_hi = _mask_eval(X_hi, L0)
    print(f"[POST_Q1 check] hi==1: {v_hi.sum()}/63, lo survivors: {v_lo.sum()}/192 (total={63+v_lo.sum()})")
    print(f"  on hi: |A=0|={(a_hi==0).sum()}, |A=1|={(a_hi==1).sum()}, |B=0|={(b_hi==0).sum()}, |B=1|={(b_hi==1).sum()}")
    print(f"  on hi: (A,B) counts: (0,0)={((a_hi==0)&(b_hi==0)).sum()}, (0,1)={((a_hi==0)&(b_hi==1)).sum()}, (1,0)={((a_hi==1)&(b_hi==0)).sum()}, (1,1)={((a_hi==1)&(b_hi==1)).sum()}")
    print(f"  on hi: (L0=0) counts: {((l_hi==0)).sum()} -> all have A=1&B=1? {np.all((a_hi==1)&(b_hi==1) | (l_hi==1))}")
    return v_lo

def main():
    t0 = time.time()
    X, y_hi, k_orig = get_post_table()
    find_low_survivor_q1(X, y_hi)

    # First test joint Rank-2 Q2 on BOTH POST_Q1 (132 surv) AND our 124-surv Q1 from probe_end_unscale_m7_out.json!
    import json
    cand_q1s = [("POST_Q1_132", POST_Q1)]
    p_json = Path(__file__).parent / "probe_end_unscale_m7_out.json"
    if p_json.exists():
        d = json.loads(p_json.read_text())
        if "best_q1" in d:
            cand_q1s.append((f"Q1_{d['best_q1']['total_surv']}", tuple(d["best_q1"]["masks"])))
        elif "q1_masks" in d:
            cand_q1s.append(("Q1_saved", tuple(d["q1_masks"])))
        else:
            print("Saved json keys:", list(d.keys()))

    # Also quickly find a <= 122 survivor Q1 using dual (U, V) -> La!
    # Remember: ~Q1 = L0' ^ (A & B) = 0 on hi <=> L0'=1 on hi where A=1&B=1, and L0'=0 elsewhere!
    # Wait: if L0' = 1 on S11 (subset of hi), L0' = 0 on hi\S11, then L0' IS JUST ANY AFFINE FORM,
    # AND A must be 1 on {hi : L0'==1}, AND B must be 1 on {hi : L0'==1}, AND A&B==0 on {hi : L0'==0}!
    # OH!! THAT'S HOW POST_Q1 KILLED 123/192!!
    # Pick ANY affine form U (with small weight on hi, e.g., weight <= 18 on hi -> U=1 on <=18 hi rows, U=0 on >=45 hi rows!).
    # Better: pick U, V with (U & V) == 0 on hi? No, if L0' = 1^L0 has weight w on hi (e.g. w=31),
    # pick ANY pair (A, B) with A=1, B=1 on {L0'=1} and A&B=0 on {L0'=0}:
    #   Let S1 = {hi : L0' == 1} (size ~25-30).
    #   Pick A in {affine forms equal to 1 on S1} (space of dim 31 - |S1|!).
    #   Let S0_rem = {hi : L0' == 0 AND A == 1} (size ~15-20!).
    #   Then B must equal 1 on S1 AND 0 on S0_rem -> needs |S1| + |S0_rem| <= 31!!
    #   Since |S1| + |S0_rem| = |{hi : A == 1}|, THAT JUST MEANS PICK ANY AFFINE FORM A WITH |{hi : A == 1}| <= 30!!
    #   WAIT A SECOND!! ON `{hi : A == 1}` (size <= 30), `B` AND `L0'` ARE COMPLETELY FREE TO TAKE ANY VALUES!
    #   Specifically: for ANY A with `|{hi : A == 1}| <= 30`, let `H1 = {hi : A == 1}` and `H0 = {hi : A == 0}`!
    #   Pick ANY `L0'` vanishing on `H0`? Wait: `|H0| = 63 - |H1| >= 33`, so `Null(H0) = {0}` usually, UNLESS `L0' = 0` on ALL `H0` -> `L0' = 0`?
    #   NO! `L0'` DOES NOT HAVE TO BE `0` ON `H0` — ONLY `L0' == 1` ON `H0` (`L0 = 1 ^ L0'` = 0 on H0, i.e. `L0 = 1` on `H0`!)!
    #   Let's check POST_Q1's actual L0, A, B on hi!
    X_hi = X[y_hi == 1]
    L0, A, B = POST_Q1
    print(f"  POST_Q1 on hi: L0.sum()={_mask_eval(X_hi, L0).sum()}, A.sum()={_mask_eval(X_hi, A).sum()}, B.sum()={_mask_eval(X_hi, B).sum()}")

    # Now run joint Rank-2 SA / coordinate-descent search on EACH candidate Q1!
    rng = np.random.default_rng(2026)
    for name, q1m in cand_q1s:
        L0, A, B = q1m
        q1v = _mask_eval(X, L0) ^ (_mask_eval(X, A) & _mask_eval(X, B))
        surv = np.flatnonzero(q1v == 1)
        XS = X[surv]
        yS = y_hi[surv]
        R, C = XS.shape
        print(f"\n=== Joint Rank-2 Q2 search on {name}: R={R} rows (k>=8:{yS.sum()}, k=7:{R-yS.sum()}), C={C} (93 DOF) ===", flush=True)

        # Build fast evaluator for fixed (A1_mask, A2_mask):
        # M = [XS | diag(a1) XS | diag(a2) XS] (R x 93)
        # Wait: even better, solve via bit-flip SA on (m1, m2) minimizing err = gf2_rref_inconsistency(M, yS)!
        # WAIT A SECOND! Look at gf2_rref_inconsistency:
        #   When rank(M) == 93 and R == 124, there are 31 non-pivot rows, so a RANDOM (m1, m2) has err ~ 15.5!
        #   AND flipping 1 bit of m1 or m2 changes M by 1 column-block, giving a super-fast O(R*93) check!
        #   WAIT: Even faster!! Precompute `XS_col_pk[j]` (R-bit int) for j=0..30, and `a1_pk = eval_pk(m1)`,
        #   so `M` columns are just `XS_col_pk + [a1_pk & c for c in XS_col_pk] + [a2_pk & c for c in XS_col_pk]`!
        #   AND remember: `err` depends on the row order (which 31 rows are non-pivot!), OR even cleaner:
        #   Compute `err` = min Hamming error? No, `err` in a fixed row order IS an exact upper bound on Hamming error,
        #   and `err == 0` <=> EXACT SOLUTION!!
        #   Let's check speed + convergence of 1-bit flip + alternating (A1,A2) <-> (B1,B2) SA!
        xcols = [int.from_bytes(np.packbits(XS[:, j], bitorder="little"), "little") for j in range(C)]
        y_pk = int.from_bytes(np.packbits(yS, bitorder="little"), "little")

        # Precompute fixed RREF of XS (first 31 cols) so we ONLY reduce the remaining 62 cols!
        base_pivs = {}
        for j, w in enumerate(xcols):
            cm = 1 << j
            while w:
                p = (w & -w).bit_length() - 1
                if p not in base_pivs:
                    base_pivs[p] = (w, cm)
                    break
                bw, bcm = base_pivs[p]
                w ^= bw; cm ^= bcm
        # Reduce y_pk against base_pivs once!
        def eval_ab(a1_pk, a2_pk):
            pivs = dict(base_pivs)
            for blk, apk in ((1, a1_pk), (2, a2_pk)):
                base_j = blk * C
                for j in range(C):
                    w = xcols[j] & apk
                    cm = 1 << (base_j + j)
                    while w:
                        p = (w & -w).bit_length() - 1
                        if p not in pivs:
                            pivs[p] = (w, cm)
                            break
                        bw, bcm = pivs[p]
                        w ^= bw; cm ^= bcm
            z = y_pk; sol_m = 0
            for p in sorted(pivs.keys()):
                if (z >> p) & 1:
                    bw, bcm = pivs[p]
                    z ^= bw; sol_m ^= bcm
            return z.bit_count(), len(pivs), sol_m

        def mask_to_pk(m):
            v = 0
            for j in range(C):
                if (m >> j) & 1: v ^= xcols[j]
            return v

        best_err = 999; best_pair = None
        # Test 20 restarts of steepest-descent + SA (with alternating (A1,A2) <-> (B1,B2)!)
        for restart in range(25):
            m1 = int(rng.integers(1, 1 << C))
            m2 = int(rng.integers(1, 1 << C))
            a1 = mask_to_pk(m1); a2 = mask_to_pk(m2)
            cur_err, cur_rk, cur_sol = eval_ab(a1, a2)
            for step in range(400):
                if cur_err == 0:
                    print(f"  *** EXACT RANK-2 Q2 FOUND on {name} (restart={restart}, step={step})!! ***", flush=True)
                    L0_m = cur_sol & ((1 << C) - 1)
                    B1_m = (cur_sol >> C) & ((1 << C) - 1)
                    B2_m = (cur_sol >> (2 * C)) & ((1 << C) - 1)
                    print(f"      L0={L0_m}, A1={m1}, B1={B1_m}, A2={m2}, B2={B2_m}", flush=True)
                    # Verify!
                    pred = (_mask_eval(XS, L0_m)
                            ^ (_mask_eval(XS, m1) & _mask_eval(XS, B1_m))
                            ^ (_mask_eval(XS, m2) & _mask_eval(XS, B2_m)))
                    assert np.array_equal(pred, yS), "Verify failed!"
                    print("      VERIFIED 100% EXACT ON ALL SURVIVORS!!", flush=True)
                    return
                # Try 12 random 1-bit flips of m1 or m2 (or swap to dual B1, B2 every 15 steps!)
                if step > 0 and step % 20 == 0:
                    b1_m = (cur_sol >> C) & ((1 << C) - 1)
                    b2_m = (cur_sol >> (2 * C)) & ((1 << C) - 1)
                    if b1_m and b2_m:
                        nb1 = mask_to_pk(b1_m); nb2 = mask_to_pk(b2_m)
                        ne, nr, ns = eval_ab(nb1, nb2)
                        if ne <= cur_err:
                            m1, m2, a1, a2, cur_err, cur_rk, cur_sol = b1_m, b2_m, nb1, nb2, ne, nr, ns
                            continue
                cand_best = (999, None)
                for _ in range(10):
                    which = int(rng.integers(0, 2))
                    bit = int(rng.integers(0, C))
                    if which == 0:
                        nm1 = m1 ^ (1 << bit); na1 = a1 ^ xcols[bit]
                        ne, nr, ns = eval_ab(na1, a2)
                        if ne < cand_best[0]:
                            cand_best = (ne, (nm1, m2, na1, a2, ne, nr, ns))
                    else:
                        nm2 = m2 ^ (1 << bit); na2 = a2 ^ xcols[bit]
                        ne, nr, ns = eval_ab(a1, na2)
                        if ne < cand_best[0]:
                            cand_best = (ne, (m1, nm2, a1, na2, ne, nr, ns))
                ne = cand_best[0]
                if ne <= cur_err or (ne == cur_err + 1 and rng.random() < 0.15):
                    m1, m2, a1, a2, cur_err, cur_rk, cur_sol = cand_best[1]
                    if cur_err < best_err:
                        best_err = cur_err; best_pair = (m1, m2, cur_rk)
        print(f"  [{name}] Best err={best_err} (rank={best_pair[2] if best_pair else 0}) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
