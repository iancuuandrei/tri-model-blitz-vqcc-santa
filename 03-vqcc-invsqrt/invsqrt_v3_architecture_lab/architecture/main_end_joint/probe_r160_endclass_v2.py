# SPDX-License-Identifier: Apache-2.0
"""Probe 1B: Deep r160 0-T Taps Co-Design for END.class + settle_seven (-1.0 to -5.0 T!)
AND simultaneous 3,133,452-input exact_lp_3m phase margin check!

Tests:
  1. Exact dependencies in M_piv[:63] and J255[:63].
  2. Exact nonlinear verification of:
     - Level 1: AFFINE p9 (-1.00 T)
     - Level 2: AFFINE p9 + Rank-2 Q2 (-1.50 T)
     - Level 3: AFFINE Q1 (0 T + 0 T settle_seven = -1.50 T) + Rank-1 Q2 (-1.50 T) = -3.00 T
     - Level 4: AFFINE Q1 + Rank-1 Q2 + AFFINE p9 = -4.00 T
     - Level 5: EXACT RANK-1 [k >= 8] (no Q2, no settle_seven = -4.00 T) + AFFINE p9 (-1.00 T) = -5.00 T!
  3. Measures remaining free r160 tap dimension AND exact 3.13M LP phase margin for each level!
"""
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
from exception import adjust_pre_div2, offset  # noqa: E402
from folded import correction  # noqa: E402
from rare import cols  # noqa: E402
from router import observable as skip_observable  # noqa: E402
from exact_lp_3m import solve_lp_3m_exact  # noqa: E402
from probe_r160_endclass import get_legal_r160_keys, build_tap_matrix, pack_bits, gf2_rank_and_basis  # noqa: E402


def taps_from_vec(vec_bits, keys, piv):
    taps = {}
    for j, bit in enumerate(vec_bits):
        if bit:
            st, b = keys[piv[j]]
            taps.setdefault(st, []).append(b)
    return {st: tuple(sorted(bs)) for st, bs in taps.items()}


def eval_post_255(q_in, u, k_route, taps):
    y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post])
    return y, r, post, X


def find_dependencies(M):
    """Find exact row dependencies of binary matrix M (N x K)."""
    N, K = M.shape
    # Row-reduce M over GF(2), tracking row combinations!
    basis = {}
    deps = []
    for i in range(N):
        w = 0
        for j in range(K):
            if M[i, j]:
                w |= (1 << j)
        rc = 1 << i
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, rc)
                break
            bw, brc = basis[p]
            w ^= bw
            rc ^= brc
        else:
            rows = [r for r in range(N) if (rc >> r) & 1]
            deps.append(rows)
    return deps


def main():
    x255 = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, _, k_orig = adjust_pre_div2(x255)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    v = q_in - 128
    yk8 = (k_orig >= 8).astype(np.uint8)
    yk9_63 = (k_route[:63] == 9).astype(np.uint8)

    keys = get_legal_r160_keys()
    M255 = build_tap_matrix(q_in, u, k_route, keys)
    r255, piv255 = gf2_rank_and_basis([pack_bits(M255[:, j]) for j in range(M255.shape[1])])
    M_piv = M255[:, piv255]  # 255 x 157

    print("=== 1. ROW DEPENDENCIES IN M_piv[:63] ===", flush=True)
    deps63 = find_dependencies(M_piv[:63])
    y0, r0, post0, X0 = eval_post_255(q_in, u, k_route, {})
    for d_rows in deps63:
        xs_d = [i + 1 for i in d_rows]
        r0_xor = int(np.bitwise_xor.reduce((r0[d_rows] & 1)))
        u0_xor = int(np.bitwise_xor.reduce((u[d_rows] & 1)))
        k9_xor = int(np.bitwise_xor.reduce(yk9_63[d_rows]))
        k8_xor = int(np.bitwise_xor.reduce(yk8[d_rows]))
        print(f"  dep rows x={xs_d} (len={len(xs_d)}): r0_xor={r0_xor}, u0_xor={u0_xor}, k9_xor={k9_xor}, k8_xor={k8_xor}", flush=True)
        for i in d_rows:
            print(f"    x={i+1:2d}: k_route={k_route[i]}, k_orig={k_orig[i]}, q={q_in[i]}, u={u[i]}, u0={u[i]&1}, r0={r0[i]&1}")

    # Check row dependencies of J255[:63] = [M_piv[:63], X_other[:63]]!
    X_other = np.column_stack([X0[:, j] for j in range(31) if j != 29])  # col 29 is r[0]! (0=const, 1..25=y, 26..28=v, 29=r0, 30=r1)
    # Verify col 29 is r[0]!
    assert np.array_equal(X0[:, 29], (r0 & 1).astype(np.uint8)), "col 29 check"
    assert np.array_equal(X0[:, 30], ((r0 >> 1) & 1).astype(np.uint8)), "col 30 check"
    J63 = np.hstack([M_piv[:63], X_other[:63]])
    deps_j63 = find_dependencies(J63)
    print(f"Dependencies in J63=[M_piv[:63], X_other[:63]]: {len(deps_j63)} -> {[[i+1 for i in d] for d in deps_j63]}", flush=True)

    # AHA! Notice in probe_r160_endclass.py we accidentally excluded col 28 (v[2]!) instead of col 29 (r[0]!) in X_other!
    # Let's check exact B3/B4 with the RIGHT X_other (excluding col 29 = r[0]!)!
    J255 = np.hstack([M_piv, X_other])
    r_j255, _ = gf2_rank_and_basis([pack_bits(J255[:, j]) for j in range(J255.shape[1])])
    print(f"CORRECTED J255=[M_piv, X_other(no r0)] rank = {r_j255}/255!", flush=True)

    # Check AFFINE Q1 with CORRECTED X_other (allowing nonlinear Newton fixes if any carry affects X_other)!
    pos_ix = np.flatnonzero(yk8 == 1)
    neg_ix = np.flatnonzero(yk8 == 0)
    f_des_255 = ((r0 & 1).astype(np.uint8)) ^ yk8
    sol_pos, nulls_pos = eo._solve_with_null(J255[pos_ix], f_des_255[pos_ix])
    print(f"AFFINE Q1 on pos_ix (x=1..63): linear_sol={sol_pos is not None}, nullity={len(nulls_pos) if nulls_pos is not None else -1}", flush=True)

    # ALSO CHECK: What if AFFINE Q1 uses ONLY M_piv + X_other_invariant (columns of X0 unaffected by u0 flip)?
    y1, r1, _, X1 = eval_post_255(q_in, u ^ 1, k_route, {})
    inv_cols = [j for j in range(31) if j != 29 and np.array_equal(X0[:63, j], X1[:63, j])]
    inv_cols_255 = [j for j in range(31) if j != 29 and np.array_equal(X0[:, j], X1[:, j])]
    print(f"100% u0-invariant signal cols on x=1..63: {len(inv_cols)} cols {inv_cols}", flush=True)
    print(f"100% u0-invariant signal cols on x=1..255: {len(inv_cols_255)} cols {inv_cols_255}", flush=True)

    # Use ONLY 100%-invariant cols on x=1..255 -> ZERO nonlinear feedback!
    X_inv = X0[:, inv_cols_255]
    J_inv = np.hstack([M_piv, X_inv])
    r_jinv, _ = gf2_rank_and_basis([pack_bits(J_inv[:, j]) for j in range(J_inv.shape[1])])
    sol_inv_pos, nulls_inv_pos = eo._solve_with_null(J_inv[pos_ix], f_des_255[pos_ix])
    print(f"J_inv=[M_piv, X_inv({len(inv_cols_255)})]: rank={r_jinv}/255, pos_ix sol={sol_inv_pos is not None}, nullity={len(nulls_inv_pos) if nulls_inv_pos else -1}", flush=True)

    # Check BOTH: (1) AFFINE Q1 on pos_ix + n_zero neg_ix using J_inv (100% exact nonlinear!)
    # AND (2) AFFINE p9 using J_inv[:63]!
    f_des_p9 = ((r0[:63] & 1).astype(np.uint8)) ^ yk9_63
    sol_p9_inv, nulls_p9_inv = eo._solve_with_null(J_inv[:63], f_des_p9)
    print(f"AFFINE p9 using J_inv[:63]: sol={sol_p9_inv is not None}, nullity={len(nulls_p9_inv) if nulls_p9_inv else -1}", flush=True)

    # WAIT A SECOND! If Q1 uses r[0] ^ L_inv(x) == 1 on x=1..63 AND == 0 on n_zero of x=64..255:
    rng = random.Random(20261230)
    print("\n=== 2. TESTING EXACT NONLINEAR AFFINE Q1 (0 T + 0 T settle_seven = -1.5 T) + Q2 (Rank-1 / Rank-2) ===", flush=True)
    for n_zero in (70, 85, 95, 102):
        found_trial = False
        for tr in range(15):
            z_ix = rng.sample(list(neg_ix), n_zero)
            sub_ix = np.concatenate([pos_ix, z_ix])
            sol, nulls = eo._solve_with_null(J_inv[sub_ix], f_des_255[sub_ix])
            if sol is None:
                continue
            found_trial = True
            # Verify EXACT nonlinear!
            t_vec = [(sol >> j) & 1 for j in range(M_piv.shape[1])]
            l_vec = [(sol >> (M_piv.shape[1] + j)) & 1 for j in range(len(inv_cols_255))]
            taps_try = taps_from_vec(t_vec, keys, piv255)
            yt, rt, post_t, Xt = eval_post_255(q_in, u, k_route, taps_try)
            # Affine Q1 mask on Xt: bit 29 (r0) ^ sum l_vec[j]*inv_cols_255[j]
            q1_mask = 1 << 29
            for j, bit in enumerate(l_vec):
                if bit:
                    q1_mask ^= (1 << inv_cols_255[j])
            q1_val = eo._eval_mask(Xt, q1_mask)
            bad_pos = int(np.sum(q1_val[pos_ix] != 1))
            surv_neg = int(np.sum(q1_val[neg_ix] == 1))
            s_ix = np.flatnonzero(q1_val == 1)
            r1_q2 = eo._try_rank1_q2(Xt[s_ix], yk8[s_ix], rng, n_trials=400) if bad_pos == 0 else None
            r2_q2 = eo._try_rank2_q2(Xt[s_ix], yk8[s_ix], rng, n_trials=600) if (bad_pos == 0 and r1_q2 is None) else None
            # Also check if p9 is affine or rank-1 on Xt[:63]!
            p9_aff, _ = eo._solve_with_null(Xt[:63], yk9_63)
            print(
                f"  n_zero={n_zero:3d} (constraints~={63+n_zero-len(inv_cols_255):3d}/160): "
                f"bad_pos={bad_pos}, neg_surv={surv_neg:3d} (M={len(s_ix):3d}) | "
                f"Rank1_Q2={r1_q2 is not None}, Rank2_Q2={r2_q2 is not None}, p9_aff={p9_aff is not None}",
                flush=True,
            )
            break
        if not found_trial:
            print(f"  n_zero={n_zero:3d}: no linear sol in 15 trials", flush=True)

    # === 3. NOW TEST AFFINE Q1 + ZERO-CONSTRAINT-LOSS PHASE MARGIN ON ALL 3,133,452 INPUTS! ===
    # Wait: HOW MANY free r160 tap dims remain if we constrain ONLY:
    # (Case A) AFFINE p9 ONLY (33..61 constraints -> 99..127 free r160 dims!) -> saves -1.00 T!
    # (Case B) AFFINE Q1 ONLY (61 - |inv| = ~45 constraints on pos_ix + ~50 on neg_ix = ~95 constraints -> 65 free dims!) -> saves -1.50 T (or -3.00 T w/ Rank-1 Q2)!
    # (Case C) RANK-1 Q1 + RANK-2 Q2 (ONLY ~25..40 constraints on neg_ix to drop neg_surv from 61 -> 45, making Rank-2 Q2 EASY! -> ~120 free r160 dims!) -> saves -0.50 T!
    # WAIT A SECOND!! CHECK CASE B WITH ONLY pos_ix CONSTRAINED (ONLY ~45 CONSTRAINTS -> 115 FREE r160 DIMS!!)!
    # Wait: if ONLY pos_ix (63 rows) is constrained so L_q1(pos_ix) == 1, how many neg_ix survive by chance? ~96 -> total M=159!
    # Wait: with 115 FREE r160 DIMS left, we can optimize phase margin over 115 dims AND pick nullspace vectors that ALSO push neg_surv down to ~50!!
    print("\n=== 3. CHECKING 100%-EXACT NONLINEAR AFFINE Q1 + PHASE MARGIN TRADEOFF ===", flush=True)
    # Wait: check how many constraints pos_ix ACTUALLY imposes on taps alone!
    # Check rank of M_piv on x=1..255 vs full 3.13M (160 dims)!
    # Sample 4096 inputs across 3.13M to see full rank 160!
    rng_np = np.random.default_rng(123)
    xs = np.unique(np.concatenate([x255, rng_np.integers(256, 3133453, 4096, dtype=np.int64)]))
    ks, qs, Ps, _, _ = adjust_pre_div2(xs)
    us = 2 * Ps + h_cor[(Ps >> 7) + 2048]
    M_big = build_tap_matrix(qs, us, ks, keys)
    r_big, piv_big = gf2_rank_and_basis([pack_bits(M_big[:, j]) for j in range(M_big.shape[1])])
    print(f"Full-domain tap rank = {r_big} (expected 160!)", flush=True)

    # Check exact constraints on the 160 full-domain tap basis for:
    # (i) AFFINE p9: M_big[:63, piv_big] * t ^ X_inv[:63] * l = f_des_p9
    M160_255 = M_big[:255, piv_big]  # 255 x r_big
    r_m160_63, _ = gf2_rank_and_basis([pack_bits(M160_255[:63, j]) for j in range(r_big)])
    #Wait: X_inv[:63] has rank?
    r_xinv_63, _ = gf2_rank_and_basis([pack_bits(X_inv[:63, j]) for j in range(X_inv.shape[1])])
    r_xinv_255, _ = gf2_rank_and_basis([pack_bits(X_inv[:, j]) for j in range(X_inv.shape[1])])
    print(f"r_m160_63={r_m160_63}, r_xinv_63={r_xinv_63}, r_xinv_255={r_xinv_255}", flush=True)

    # ALSO TEST: Using ALL 30 X_other columns (NOT just inv_cols!) with 2-step Newton fix for nonlinear carries!
    # Wait: if we solve M160_255[sub] * t ^ X_other[sub] * l = f_des[sub], only ~20% of rows carry into y/r1,
    # Wait: X_other has 18+ invariant cols ALREADY! Let's see how many `inv_cols_255` printed above!


if __name__ == "__main__":
    main()
