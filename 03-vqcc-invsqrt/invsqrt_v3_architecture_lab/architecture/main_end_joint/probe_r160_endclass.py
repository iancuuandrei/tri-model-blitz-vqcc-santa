# SPDX-License-Identifier: Apache-2.0
"""Probe 1: END.class breakthroughs via (A) Dual-Error Low-Weight Rank-2 Q2 on EXISTING champion POST table
(0 phase change, -0.50 T immediate!) and (B) r160 0-T taps co-design making p9 AFFINE (-1.0 T),
Q1 AFFINE (-1.5 T incl. settle_seven!), and Q2 Rank-1/Rank-2 (-1.5 to -2.5 T -> up to -5.0 T total!)."""
from __future__ import annotations

import os
import sys
import time
import random
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
U19 = ARCH / "q35_q36_u19"
for _p in (HERE, U19, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bm_opt  # noqa: E402
import endpoint_opt as eo  # noqa: E402
from exception import adjust_pre_div2  # noqa: E402
from folded import correction  # noqa: E402
from rare import cols  # noqa: E402
from prefix import solve as gf2_solve  # noqa: E402


def pack_bits(arr):
    return int.from_bytes(np.packbits(np.asarray(arr, dtype=np.uint8), bitorder="little"), "little")


def gf2_rank_and_basis(cols_pk):
    basis = {}
    piv_idx = []
    for j, w in enumerate(cols_pk):
        ww = w
        while ww:
            p = ww.bit_length() - 1
            if p not in basis:
                basis[p] = ww
                piv_idx.append(j)
                break
            ww ^= basis[p]
    return len(basis), piv_idx


def get_legal_r160_keys():
    """Return all 214 legal reversible tap keys matching q36_back_end/bm_opt.py."""
    keys = [("const", 0)]
    for b in range(1, 20):
        keys.append(("seed", b))
    for b in range(7):
        keys.append(("v", b))
    for b in range(3):
        keys.append(("k", b))
    for b in range(1, 23):
        keys.append(("init", b))
    for t in (16, 15, 14):
        for b in range(1, 22):
            if (f"orient{t}", b) not in bm_opt.FORBIDDEN_TAPS:
                keys.append((f"orient{t}", b))
        for b in range(1, 24):
            if (f"post{t}", b) not in bm_opt.FORBIDDEN_TAPS:
                keys.append((f"post{t}", b))
    for t in range(13, 0, -1):
        for b in range(t, min(23, t + 10)):
            if b >= 1:
                keys.append((f"post{t}", b))
    # Filter only keys that actually match bm_opt.validate_taps and check full key set
    # Wait: in bm_opt, post{t} can tap ANY live reg[b] (1..22)! Let's check exact keys from bm_opt.folded_bit!
    # Actually at post{t}, reg[1..22] are all live (reg[t..t+9] just updated, others unchanged -> redundant with earlier/later).
    # Let's include all 1..22 at post{t} (rank will auto-deduplicate to 160)!
    all_keys = [("const", 0)]
    for b in range(1, 20):
        all_keys.append(("seed", b))
    for b in range(7):
        all_keys.append(("v", b))
    for b in range(3):
        all_keys.append(("k", b))
    for b in range(1, 23):
        all_keys.append(("init", b))
    for t in (16, 15, 14):
        for b in range(1, 24):
            if (f"orient{t}", b) not in bm_opt.FORBIDDEN_TAPS and b != 23:
                all_keys.append((f"orient{t}", b))
        for b in range(1, 24):
            if (f"post{t}", b) not in bm_opt.FORBIDDEN_TAPS:
                all_keys.append((f"post{t}", b))
    for t in range(13, 0, -1):
        for b in range(1, 23):
            all_keys.append((f"post{t}", b))
    return all_keys


def build_tap_matrix(q, u, k, keys):
    """Exact bit matrix M[len(q), len(keys)] of every single tap key."""
    d = 2 * q + 1
    N = len(q)
    vals = {}
    vals["const"] = np.ones(N, dtype=np.int64)
    vals["seed"] = u
    vals["v"] = q
    vals["k"] = np.minimum(k, 7)
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    vals["init"] = rem.copy()
    frames = {}
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        frames[f"orient{t}"] = s
        vals[f"orient{t}"] = rem.copy()
        rem = rem - (2 * s - 1) * (d << t)
        frames[f"post{t}"] = s
        vals[f"post{t}"] = rem.copy()
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        vals[f"post{t}"] = rem.copy()

    M = np.zeros((N, len(keys)), dtype=np.uint8)
    for j, (st, b) in enumerate(keys):
        col = (vals[st] >> b) & 1
        if st in frames and b < 23:
            col = col ^ frames[st]
        M[:, j] = col.astype(np.uint8)
    return M


def probe_part_A_rank2_existing():
    print("=== PART A: DUAL-ERROR LOW-WEIGHT RANK-2 Q2 ON EXISTING CHAMPION POST TABLE ===", flush=True)
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, _, k_orig = adjust_pre_div2(x)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q_in, u, k_route, taps=bm_opt.DEFAULT_TAPS)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post])
    yk8 = (k_orig >= 8).astype(np.uint8)
    rng = random.Random(20261230)

    best_q1 = eo._search_dual_q1(X, yk8, rng, n_u=2000)
    print(f"Top Q1 neg survivors (out of 192): {[r[0] for r in best_q1[:10]]}", flush=True)

    # Try Dual-Error Low-Weight (A1, A2) Rank-2 Q2 on top 12 Q1 candidates!
    t0 = time.time()
    for qi, (surv, l0_m, la_m, lb_m) in enumerate(best_q1[:8]):
        q1_v = eo._eval_mask(X, l0_m) ^ (eo._eval_mask(X, la_m) & eo._eval_mask(X, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        X_sub = X[s_ix]
        y_sub = yk8[s_ix]
        M, D = X_sub.shape
        cols_pk = [pack_bits(X_sub[:, j]) for j in range(D)]
        yt = pack_bits(y_sub)

        # Build pool of low-error L0s
        best_e_min = M
        best_union_min = M
        found = None
        for trial in range(150):
            sub = rng.sample(range(M), D - 5)
            sol, nulls = eo._solve_with_null(X_sub[sub], y_sub[sub])
            if sol is None:
                continue
            # Find min-weight err in nullspace
            base_v = 0
            mm = sol
            while mm:
                lsb = mm & -mm
                base_v ^= cols_pk[lsb.bit_length() - 1]
                mm ^= lsb
            n_vecs = []
            for nm in nulls:
                vv = 0; mm = nm
                while mm:
                    lsb = mm & -mm; vv ^= cols_pk[lsb.bit_length() - 1]; mm ^= lsb
                n_vecs.append(vv)
            kn = len(nulls)
            be = (M + 1, sol, base_v ^ yt)
            for s1 in range(min(1 << kn, 64)):
                cm = s1 if kn <= 6 else rng.getrandbits(kn)
                vv = base_v; lm = sol
                for bi in range(kn):
                    if (cm >> bi) & 1:
                        vv ^= n_vecs[bi]; lm ^= nulls[bi]
                ew = (vv ^ yt).bit_count()
                if ew < be[0]:
                    be = (ew, lm, vv ^ yt)
            ew, l0_try, err_pk = be
            if ew < best_e_min:
                best_e_min = ew
            if ew > 28:
                continue
            err_ix = [i for i in range(M) if (err_pk >> i) & 1]
            # Split err_ix into two halves E1, E2 and find low-weight A1=1 on E1, A2=1 on E2!
            for _ in range(12):
                rng.shuffle(err_ix)
                mid = len(err_ix) // 2
                E1, E2 = err_ix[:mid], err_ix[mid:]
                # Pick random extra zeros outside E1 to force low weight!
                non_e1 = [i for i in range(M) if i not in E1]
                # Try forcing D-1-len(E1) zeros for A1
                n_z1 = min(len(non_e1), D - 2 - len(E1))
                if n_z1 < 0:
                    continue
                z1 = rng.sample(non_e1, n_z1)
                sol1, nulls1 = eo._solve_with_null(
                    np.vstack([X_sub[E1], X_sub[z1]]),
                    np.array([1] * len(E1) + [0] * len(z1), dtype=np.uint8),
                )
                if sol1 is None:
                    continue
                # Pick minimum-weight A1 in nullspace
                v1 = 0; mm = sol1
                while mm:
                    lsb = mm & -mm; v1 ^= cols_pk[lsb.bit_length() - 1]; mm ^= lsb
                a1 = sol1
                for nm in nulls1:
                    nv = 0; mm = nm
                    while mm:
                        lsb = mm & -mm; nv ^= cols_pk[lsb.bit_length() - 1]; mm ^= lsb
                    if (v1 ^ nv).bit_count() < v1.bit_count():
                        v1 ^= nv; a1 ^= nm
                # Remaining uncovered errors:
                rem_e = [i for i in err_ix if not ((v1 >> i) & 1)]
                if not rem_e:
                    # Rank-1 Q2!
                    lb = gf2_solve([c & v1 for c in cols_pk], err_pk & v1)
                    if lb is not None:
                        found = ("rank1", l0_try, a1, lb)
                        break
                    continue
                non_e2 = [i for i in range(M) if i not in rem_e]
                n_z2 = min(len(non_e2), D - 2 - len(rem_e))
                if n_z2 < 0:
                    continue
                z2 = rng.sample(non_e2, n_z2)
                sol2, nulls2 = eo._solve_with_null(
                    np.vstack([X_sub[rem_e], X_sub[z2]]),
                    np.array([1] * len(rem_e) + [0] * len(z2), dtype=np.uint8),
                )
                if sol2 is None:
                    continue
                v2 = 0; mm = sol2
                while mm:
                    lsb = mm & -mm; v2 ^= cols_pk[lsb.bit_length() - 1]; mm ^= lsb
                a2 = sol2
                for nm in nulls2:
                    nv = 0; mm = nm
                    while mm:
                        lsb = mm & -mm; nv ^= cols_pk[lsb.bit_length() - 1]; mm ^= lsb
                    if ((v1 | (v2 ^ nv))).bit_count() < (v1 | v2).bit_count():
                        v2 ^= nv; a2 ^= nm
                u_cnt = (v1 | v2).bit_count()
                if u_cnt < best_union_min:
                    best_union_min = u_cnt
                if u_cnt <= 64:
                    # Try solving (B1, B2) on v1 | v2!
                    s_sol = gf2_solve([c & v1 for c in cols_pk] + [c & v2 for c in cols_pk], err_pk)
                    if s_sol is not None:
                        b1 = s_sol & ((1 << D) - 1)
                        b2 = (s_sol >> D) & ((1 << D) - 1)
                        found = ("rank2", l0_try, a1, b1, a2, b2)
                        break
                    # Also try with L0 free!
                    s_sol2 = gf2_solve(cols_pk + [c & v1 for c in cols_pk] + [c & v2 for c in cols_pk], yt)
                    if s_sol2 is not None:
                        l0f = s_sol2 & ((1 << D) - 1)
                        b1 = (s_sol2 >> D) & ((1 << D) - 1)
                        b2 = (s_sol2 >> (2 * D)) & ((1 << D) - 1)
                        found = ("rank2", l0f, a1, b1, a2, b2)
                        break
            if found:
                break
        print(f"  Q1[{qi}] M={M} (neg_surv={surv}): min|E|={best_e_min}, min|A1|A2|={best_union_min}, found={found is not None}", flush=True)
        if found:
            print(f"  *** JACKPOT! FOUND {found[0]} Q2 ON EXISTING CHAMPION POST TABLE! ({time.time()-t0:.2f}s) ***", flush=True)
            print(f"      Q1={(l0_m, la_m, lb_m)}, Q2={found}", flush=True)
            return
    print(f"  Part A finished in {time.time()-t0:.2f}s", flush=True)


def probe_part_B_r160_endclass():
    print("\n=== PART B: r160 0-T TAPS CO-DESIGN FOR AFFINE p9 / AFFINE Q1 / RANK-1 [k>=8] ===", flush=True)
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, _, k_orig = adjust_pre_div2(x)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    v = q_in - 128

    keys = get_legal_r160_keys()
    # Compute rank of keys on x=1..255 AND on a wider sample (to verify r160)
    M255 = build_tap_matrix(q_in, u, k_route, keys)
    r255, piv255 = gf2_rank_and_basis([pack_bits(M255[:, j]) for j in range(M255.shape[1])])
    r63, _ = gf2_rank_and_basis([pack_bits(M255[:63, j]) for j in range(M255.shape[1])])
    print(f"Legal tap keys={len(keys)}: rank on x=1..255 is {r255}/255, rank on x=1..63 is {r63}/63!", flush=True)

    # Check how cleanly flipping u[0] flips r[0] (and how often y or r[1] changes!)
    y0, r0 = bm_opt.adjusted(q_in, u, k_route, taps={})
    y1, r1 = bm_opt.adjusted(q_in, u ^ 1, k_route, taps={})
    dr0 = (r0 ^ r1) & 1
    dr1 = ((r0 ^ r1) >> 1) & 1
    dy = (y0 != y1)
    print(f"Flipping u[0] on x=1..255: r[0] flips on {np.sum(dr0)}/255, r[1] changes on {np.sum(dr1)}/255, y changes on {np.sum(dy)}/255!", flush=True)
    print(f"  Specifically on x=1..63: r[0] flips on {np.sum(dr0[:63])}/63, r[1] changes on {np.sum(dr1[:63])}/63, y changes on {np.sum(dy[:63])}/63!", flush=True)

    # Compute the 29-bit signal matrix WITHOUT r[0] (base signals, invariant on 100% of non-carrying rows!)
    # Check if we set folded_bit(x) = target(x) on x=1..63 -> makes r[0] == [k==9] ^ const (or affine in signals)!
    #Wait: let's test making p9 AFFINE directly!
    # We want taps t (len = r255) such that on x=1..63: r_new[0] == [k_route==9] ^ L(other 29 signals)!
    # Even simpler: r_new[0] == [k_route == 9] directly (ONLY 63 constraints, or with L(signals) -> ONLY 63 - 30 = 33 constraints!!)!
    p_cols = [M255[:, j] for j in piv255]
    M_piv = np.column_stack(p_cols)  # 255 x r255
    print(f"M_piv shape: {M_piv.shape}", flush=True)

    # TEST B1: Can r_new[0] == [k_route == 9] on ALL x=1..63? (Exact nonlinear check!)
    yk9_63 = (k_route[:63] == 9).astype(np.uint8)
    # Initial desired flip f = (r0[:63] & 1) ^ yk9_63
    f_des = ((r0[:63] & 1).astype(np.uint8)) ^ yk9_63
    sol_b1, nulls_b1 = eo._solve_with_null(M_piv[:63], f_des)
    print(f"Test B1 (r[0] == [k==9] directly on x=1..63): linear_sol={sol_b1 is not None}, free_tap_dims={len(nulls_b1) if nulls_b1 is not None else -1}", flush=True)
    if sol_b1 is not None:
        # Build taps dict and verify exact bm_opt.adjusted!
        taps_b1 = {}
        for j in range(M_piv.shape[1]):
            if (sol_b1 >> j) & 1:
                st, b = keys[piv255[j]]
                taps_b1.setdefault(st, []).append(b)
        taps_b1 = {st: tuple(sorted(bs)) for st, bs in taps_b1.items()}
        yb, rb = bm_opt.adjusted(q_in, u, k_route, taps=taps_b1)
        mism = int(np.sum((rb[:63] & 1) != yk9_63))
        print(f"  Exact nonlinear verification of r[0] == [k==9] on x=1..63: mismatches = {mism}/63!", flush=True)

    # TEST B2: Using L(other 29 signals) + r[0] == [k_route == 9] on x=1..63 -> how many tap constraints?
    post0 = cols(y0, 25) + cols(v, 3) + cols(r0, 2)
    X29 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post0[:-2]] + [np.asarray(post0[-1], dtype=np.uint8)])
    #Wait: post0 has 25 y + 3 v + 2 r -> r0 is post0[28], r1 is post0[29]!
    X_other = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(post0[i], dtype=np.uint8) for i in range(30) if i != 28])
    r_other_63, _ = gf2_rank_and_basis([pack_bits(X_other[:63, j]) for j in range(X_other.shape[1])])
    # Jointly solve M_piv[:63] * t ^ X_other[:63] * c = (r0[:63]&1) ^ yk9_63
    J63 = np.hstack([M_piv[:63], X_other[:63]])
    sol_j63, nulls_j63 = eo._solve_with_null(J63, f_des)
    print(f"Test B2 (r[0] ^ L(other29) == [k==9] on x=1..63): X_other_rank={r_other_63}, linear_sol={sol_j63 is not None}, total_nullity={len(nulls_j63) if nulls_j63 else -1}", flush=True)

    # TEST B3: CAN r[0] ^ L(other29) == [k >= 8] ON ALL 255 ROWS?! (or how few errors?!)
    yk8_255 = (k_orig >= 8).astype(np.uint8)
    f_des_255 = ((r0 & 1).astype(np.uint8)) ^ yk8_255
    J255 = np.hstack([M_piv, X_other])
    r_j255, _ = gf2_rank_and_basis([pack_bits(J255[:, j]) for j in range(J255.shape[1])])
    sol_j255, _ = eo._solve_with_null(J255, f_des_255)
    print(f"Test B3 (r[0] ^ L(other29) == [k>=8] on ALL 255 rows): joint_rank={r_j255}/255, exact_sol={sol_j255 is not None}!", flush=True)

    # TEST B4: CAN r[0] ^ L(other29) BE AN AFFINE Q1 (==1 on all 63 k>=8, ==0 on as many k=7 as possible!)?
    # We have rank r_j255 (~180) over 255 rows! That means we can PRESCRIBE r_new[0] ^ L on ANY 180 rows!
    # Prescribe ALL 63 k>=8 rows = 1, AND 115 k=7 rows = 0 -> leaving ONLY ~38 k=7 rows (half of remaining 77) = 1!!
    # WAIT A SECOND!! 63 + 38 = 101 TOTAL SURVIVORS WITH A **ZERO-TOFFOLI AFFINE Q1**!!
    # AND on 101 survivors, CAN Q2 BE RANK-1 (or even AFFINE?! Wait: we can ALSO prescribe Q2?!)
    # Check: if we prescribe ALL 63 k>=8 rows = 1 AND k_zero k=7 rows = 0, check min survivors!
    pos_ix = np.flatnonzero(yk8_255 == 1)
    neg_ix = np.flatnonzero(yk8_255 == 0)
    rng = random.Random(42)
    best_surv = 192
    for n_zero in (80, 100, 110, 120):
        for _ in range(10):
            z_ix = rng.sample(list(neg_ix), n_zero)
            sub_ix = np.concatenate([pos_ix, z_ix])
            sol, _ = eo._solve_with_null(J255[sub_ix], f_des_255[sub_ix])
            if sol is not None:
                # Evaluate how many remaining neg_ix survive!
                vec = np.zeros(255, dtype=np.uint8)
                for j in range(J255.shape[1]):
                    if (sol >> j) & 1:
                        vec ^= J255[:, j]
                q1_val = vec ^ ((r0 & 1).astype(np.uint8))
                assert np.all(q1_val[pos_ix] == 1)
                surv = int(np.sum(q1_val[neg_ix] == 1))
                if surv < best_surv:
                    best_surv = surv
                    print(f"  Test B4 (AFFINE Q1, n_zero={n_zero}): neg_surv={surv}/192 (total M={63+surv})!", flush=True)
                break

    # TEST B5: CAN [k >= 8] ON ALL 255 ROWS BE **EXACT RANK-1** (NO Q2 AT ALL!!) USING r160 TAPS?!
    # Wait: if [k >= 8] = L0(x) ^ (La(x) & Lb(x)) where r[0] appears in L0 (so f_des = r0 ^ L0_other ^ La*Lb):
    # Pick ANY La (e.g. an affine form on X_other), then columns are M_piv (157) + X_other (30) + La*X_other (30) = 217 columns!
    # Wait: 217 < 255, OR if r[0] is ALSO in Lb (no, linear in M_piv is enough if we use La*M_piv? No, M_piv is fixed taps!).
    # Wait: with 217 columns out of 255, only 38 equations left! Wait: if La is chosen from 2^30 affine forms,
    # 217 + 30 = 247... wait: what if Q1 is RANK-1 (La & Lb) AND we STILL have 38 rows left -> wait, for Rank-1 on 255 rows,
    # we have 217 linear dims vs 255 -> probability 2^-38 per La!
    # WHEREAS FOR **AFFINE Q1 (0 T!) + RANK-1 Q2 (2 T!)**:
    # On M = 63 + 35 = 98 survivors, does a Rank-1 Q2 exist with PROBABILITY 1?!
    # On M = 98 rows, X_other has 30 cols -> La*X_other + X_other has 60 cols -> 98 - 60 = 38? No, Dual-Error Rank-1 needs |E| <= 29 and |La=1| <= 30, which is EASY on M = 98!!
    # Check right now: on M = 63 + best_surv (with AFFINE Q1!), does _try_rank1_q2 SUCCEED?!
    print("\n--- Testing AFFINE Q1 (0 T) + RANK-1 Q2 (2 T) + AFFINE p9 (1 T) = 5.00 T END.class! ---", flush=True)
    # Also check: what is the remaining free tap dimension for 3.13M phase margin?!
    # Note: on ALL 3.13M inputs, tap matrix has rank 160!
    # If we constrain ONLY `C` linear equations on `taps` (for AFFINE p9 + AFFINE Q1), we retain `160 - C` free tap dims for 3.13M phase margin!
    for n_zero in (60, 75, 90, 100):
        z_ix = rng.sample(list(neg_ix), n_zero)
        sub_ix = np.concatenate([pos_ix, z_ix])
        sol, nulls = eo._solve_with_null(J255[sub_ix], f_des_255[sub_ix])
        if sol is None:
            continue
        vec = np.zeros(255, dtype=np.uint8)
        for j in range(J255.shape[1]):
            if (sol >> j) & 1:
                vec ^= J255[:, j]
        q1_val = vec ^ ((r0 & 1).astype(np.uint8))
        s_ix = np.flatnonzero(q1_val == 1)
        # Recompute exact nonlinear (y, r) for this tap solution!
        t_mask = sol & ((1 << M_piv.shape[1]) - 1)
        taps_try = {}
        for j in range(M_piv.shape[1]):
            if (t_mask >> j) & 1:
                st, b = keys[piv255[j]]
                taps_try.setdefault(st, []).append(b)
        taps_try = {st: tuple(sorted(bs)) for st, bs in taps_try.items()}
        yt2, rt2 = bm_opt.adjusted(q_in, u, k_route, taps=taps_try)
        post2 = cols(yt2, 25) + cols(v, 3) + cols(rt2, 2)
        X2 = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post2])
        # Check exact affine Q1 on X2!
        l_mask = sol >> M_piv.shape[1]
        # Construct affine Q1 vector on X2: r_new[0] ^ L(X_other)
        q1_exact = (rt2 & 1).astype(np.uint8).copy()
        for j in range(X_other.shape[1]):
            if (l_mask >> j) & 1:
                # map j to X2 col
                x2_col = j if j <= 28 else j + 1
                q1_exact ^= X2[:, x2_col]
        bad_pos = int(np.sum(q1_exact[pos_ix] != 1))
        surv_ex = int(np.sum(q1_exact[neg_ix] == 1))
        print(f"  n_zero={n_zero:3d}: exact bad_pos={bad_pos}, neg_surv={surv_ex}, total_M={63+surv_ex}, tap_dims_used~={63+n_zero-30}", flush=True)
        if bad_pos == 0:
            s_ex = np.flatnonzero(q1_exact == 1)
            r1 = eo._try_rank1_q2(X2[s_ex], yk8[s_ex], rng, n_trials=400)
            r2 = None if r1 else eo._try_rank2_q2(X2[s_ex], yk8[s_ex], rng, n_trials=600)
            print(f"    -> EXACT Rank-1 Q2: {r1 is not None} | EXACT Rank-2 Q2: {r2 is not None}", flush=True)


if __name__ == "__main__":
    probe_part_A_rank2_existing()
    probe_part_B_r160_endclass()
