# SPDX-License-Identifier: Apache-2.0
"""Fast exact GF(2) matroid projection: H1_relax/step0 (19.748 / 19.744) B4,B5,B7,B8 ->
  - 4x L=14, m=20 + 3x L12 (3,572 CCX -> 254.53M, -0.92M vs #148!)
  - 4x L=13, m=20 + 3x L12 (3,528 CCX -> 252.86M, -2.59M vs #148!)
Uses strictly nonnegative stiffness cost (h * ds^2) and exact bank-0 + all-bank ANF cancellation."""
from __future__ import annotations

import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

from core_neon3 import (
    AIM,
    HERE,
    N,
    SRC143,
    SRC144,
    STEP,
    CompactRaw,
    _gf2_null,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    derive_and_verify_spec,
    load_table,
    matched,
    pack5,
    parity_u2,
    physical7,
    planted_shift,
    signed6,
    solve_trellis,
    store_npz,
    unpack,
    unpack5,
    y_of,
)
from rescue_solver import compute_two_body_state

sys.path.insert(0, str(SRC143))
from v10_mega_compile_v143 import compute_walk_score, inspect_batch_structure


def build_ker_P_pool(P_u2: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return (RREF_20x30_u1, pivs, sparse_pool_u4) for ker(P) where P_u2 is (5, 6) uint16."""
    H = np.zeros((k, 30), dtype=np.uint8)
    for lane in range(5):
        for bit in range(6):
            val = int(P_u2[lane, bit])
            for r in range(k):
                H[r, lane * 6 + bit] = (val >> r) & 1
    B = _gf2_null(H)
    m = len(B)
    R = B.copy()
    pivs = []
    for col in range(30):
        idx_k = len(pivs)
        cands = np.flatnonzero(R[idx_k:, col])
        if not len(cands):
            continue
        i = idx_k + int(cands[0])
        R[[i, idx_k]] = R[[idx_k, i]]
        hits = R[:, col].astype(bool)
        hits[idx_k] = False
        R[hits] ^= R[idx_k]
        pivs.append(col)
    pivs = np.array(pivs, dtype=np.int32)
    assert len(pivs) == m

    # Build pool of ALL low-weight (<= 4) codewords in ker(P), strongly preferring low-order bits (0,1,2)!
    pool = set(int(v) for v in (R.astype(np.uint32) @ (np.uint32(1) << np.arange(30, dtype=np.uint32))))
    col_syn = np.array([int(P_u2[j // 6, j % 6]) for j in range(30)], dtype=np.uint16)
    pair_map: dict[int, list[int]] = {}
    for i in range(30):
        for j in range(i + 1, 30):
            s = int(col_syn[i] ^ col_syn[j])
            msk = (1 << i) | (1 << j)
            if s == 0:
                pool.add(msk)
            pair_map.setdefault(s, []).append(msk)
    for c in range(30):
        s = int(col_syn[c])
        for msk in pair_map.get(s, ()):
            if not (msk & (1 << c)):
                pool.add(msk | (1 << c))
    for s, ms in pair_map.items():
        if len(ms) >= 2:
            # Prefer pairs with smallest bit positions (LSB flips = tiny angle change!)
            ms_sorted = sorted(ms, key=lambda x: sum((1 << (b % 6)) for b in range(30) if (x >> b) & 1))[:20]
            for a_i in range(len(ms_sorted)):
                for b_i in range(a_i + 1, len(ms_sorted)):
                    if not (ms_sorted[a_i] & ms_sorted[b_i]):
                        pool.add(ms_sorted[a_i] | ms_sorted[b_i])
    pool_arr = np.array(sorted(pool), dtype=np.uint32)
    assert not np.any(parity_u2(unpack5(pool_arr), P_u2))
    return R, pivs, pool_arr


def gf2_min_stiff_absorb(
    err_u4: int,
    rows_idx: list[int],
    x_bank: np.ndarray,
    h_bank: np.ndarray,
    R: np.ndarray,
    pivs: np.ndarray,
    pool_u4: np.ndarray,
    pool_d5: np.ndarray,
    pool_c: np.ndarray,
    rref_u4: np.ndarray,
    rref_d5: np.ndarray,
) -> dict[int, int]:
    """Minimum nonnegative stiffness (h * ds^2) matroid basis decomposition of err_u4 across rows_idx!"""
    if err_u4 == 0:
        return {}
    m = len(R)
    err_c = int((((err_u4 >> pivs) & 1).astype(np.uint32) @ (np.uint32(1) << np.arange(m, dtype=np.uint32))))

    cands_cost = []
    cands_meta = []
    for l_i in rows_idx:
        x0 = x_bank[l_i]
        b0 = signed6(x0)
        ds = signed6(x0[None, :] ^ pool_d5) - b0[None, :]
        # STRICTLY NONNEGATIVE quadratic stiffness cost!
        cost_l = (h_bank[l_i][None, :] * (ds * ds)).sum(axis=1)
        top_k = min(len(pool_u4), 50)
        idx_t = np.argpartition(cost_l, top_k - 1)[:top_k]
        for idx_p in idx_t:
            cands_cost.append(float(cost_l[idx_p]))
            cands_meta.append((l_i, int(pool_u4[idx_p]), int(pool_c[idx_p])))

    err_d5 = unpack5(np.array([err_u4], dtype=np.uint32))[0]
    for l_i in rows_idx:
        b0 = signed6(x_bank[l_i])
        ds = signed6(x_bank[l_i] ^ err_d5) - b0
        cands_cost.append(float((h_bank[l_i] * (ds * ds)).sum()))
        cands_meta.append((l_i, int(err_u4), err_c))

    for bi in range(m):
        best_c = 1e30
        best_l = rows_idx[0]
        for l_i in rows_idx:
            b0 = signed6(x_bank[l_i])
            ds = signed6(x_bank[l_i] ^ rref_d5[bi]) - b0
            cc = float((h_bank[l_i] * (ds * ds)).sum())
            if cc < best_c:
                best_c = cc
                best_l = l_i
        cands_cost.append(best_c)
        cands_meta.append((best_l, int(rref_u4[bi]), 1 << bi))

    order = np.argsort(cands_cost)
    basis_vec = [0] * m
    basis_comb = [None] * m
    chosen_list = []

    for idx in order:
        l_i, u4_v, c_v = cands_meta[idx]
        v = c_v
        comb = set()
        for bit in range(m - 1, -1, -1):
            if (v >> bit) & 1:
                if basis_vec[bit] == 0:
                    basis_vec[bit] = v
                    my_id = len(chosen_list)
                    chosen_list.append((l_i, u4_v))
                    comb.add(my_id)
                    basis_comb[bit] = comb
                    break
                else:
                    v ^= basis_vec[bit]
                    comb ^= basis_comb[bit]
        if all(b != 0 for b in basis_vec):
            break

    v = err_c
    used = set()
    for bit in range(m - 1, -1, -1):
        if (v >> bit) & 1:
            v ^= basis_vec[bit]
            used ^= basis_comb[bit]
    assert v == 0

    out_moves: dict[int, int] = {}
    for cid in used:
        l_i, u4_v = chosen_list[cid]
        out_moves[l_i] = out_moves.get(l_i, 0) ^ u4_v
    chk = 0
    for u4_v in out_moves.values():
        chk ^= u4_v
    assert chk == err_u4
    return out_moves


def project_h1_soft_L(
    q_in: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, raw: CompactRaw, spec: list[dict], target_L: int, batches: list[int]
):
    """Project regular m=20 batches to EXACT L=14 (zero {15}) or L=13 (zero {14,15})!"""
    q = q_in.copy()
    off = planted_shift(len(q))
    st = compute_two_body_state(raw, q, w, o, edges, alpha=0.04, use_tilt=True)
    h_full = np.ones_like(q, dtype=np.float64) * 1e-6
    h_full[N:] = np.maximum(st["h"], 1e-10)
    rows1 = decode(q[:N], edges)
    H1 = raw.base - unpack(o.ravel() @ st["y"])
    err1, _, _, vals1, _ = matched(H1, rows1)
    _, amp1 = chart_gradient(q[:N], edges, vals1[:, None] * (rows1 @ err1))
    h_full[:N] = np.maximum(0.5 * (amp1 * vals1[:, None]) ** 2, 1e-10)
    del st
    gc.collect()

    b_to_P = {}
    for ch in spec:
        if isinstance(ch["mode"], int):
            P = np.array(ch["P"], dtype=np.uint16)
            for bk in range(ch["start"] + 1, ch["stop"]):
                b_to_P[bk] = (ch, P)

    n_banks = len(q) // 16
    groups_16 = [list(range(16))] if target_L == 14 else [list(range(0, 16, 2)), list(range(1, 16, 2))]

    for bk in batches:
        ch, P_u2 = b_to_P[bk]
        k_bits = 30 - ch["mode"]
        R, pivs, pool_u4 = build_ker_P_pool(P_u2, k=k_bits)
        m = len(R)
        pool_d5 = unpack5(pool_u4)
        pool_c = ((((pool_u4[:, None] >> pivs[None, :]) & 1).astype(np.uint32)) @ (np.uint32(1) << np.arange(m, dtype=np.uint32))).astype(np.uint32)
        rref_u4 = (R.astype(np.uint32) @ (np.uint32(1) << np.arange(30, dtype=np.uint32))).astype(np.uint32)
        rref_d5 = unpack5(rref_u4)

        prev_s = slice(5 * (bk - 1), 5 * bk)
        cur_s = slice(5 * bk, 5 * (bk + 1))
        down_batches = list(range(bk, ch["stop"]))

        # Step 1: Make parity(XOR_{l in grp} delta[l], P) == 0 on ALL banks by shifting ONE softest low-index l* in each group!
        delta0 = pack5(q[:, prev_s] ^ q[:, cur_s])
        for grp in groups_16:
            p_syn = 0
            for l_i in grp:
                p_syn ^= int(parity_u2(unpack5(delta0[l_i : l_i + 1]), P_u2)[0])
            if p_syn != 0:
                # Pick softest low index l_star in grp across all banks!
                l_star = min(grp, key=lambda l_i: float(h_full[l_i::16, cur_s].sum()))
                # For every row a with a % 16 == l_star, shift W_cur (and down_batches) to absorb syndrome p_syn at min h*ds^2!
                rows_l = np.arange(l_star, len(q), 16)
                x_l = q[rows_l, cur_s] ^ off[rows_l, cur_s]
                h_l = sum(h_full[rows_l, 5 * db : 5 * (db + 1)] for db in down_batches)
                cur_syn = parity_u2(x_l, P_u2)
                goals = (cur_syn ^ np.uint16(p_syn)).astype(np.uint16)
                new_x, _ = solve_trellis(x_l, np.zeros_like(h_l), h_l, P_u2, k_bits, goals=goals, radius=63, floor=-1.0)
                dx = x_l ^ new_x
                for db in down_batches:
                    ds = slice(5 * db, 5 * (db + 1))
                    xo = q[rows_l, ds] ^ off[rows_l, ds]
                    q[rows_l, ds] = physical7(xo ^ dx, q[rows_l, ds])

        # Step 2: Now parity(XOR_{l in grp} delta[16*h + l], P) == 0 for EVERY bank h=0..n_banks-1!
        # Absorb err_h = XOR_{l in grp} delta[16*h + l] == 0 on ALL banks h=0..n_banks-1 (including bank 0!)
        delta = pack5(q[:, prev_s] ^ q[:, cur_s])
        for hb in range(n_banks):
            r0 = 16 * hb
            sl = slice(r0, r0 + 16)
            x_bk = (q[sl, cur_s] ^ off[sl, cur_s]).copy()
            h_bk = sum(h_full[sl, 5 * db : 5 * (db + 1)] for db in down_batches)
            for grp in groups_16:
                err = 0
                for l_i in grp:
                    err ^= int(delta[r0 + l_i])
                if err == 0:
                    continue
                moves = gf2_min_stiff_absorb(err, grp, x_bk, h_bk, R, pivs, pool_u4, pool_d5, pool_c, rref_u4, rref_d5)
                for l_i, u4_v in moves.items():
                    d5 = unpack5(np.array([u4_v], dtype=np.uint32))[0]
                    row_a = r0 + l_i
                    for db in down_batches:
                        ds = slice(5 * db, 5 * (db + 1))
                        xo = q[row_a, ds] ^ off[row_a, ds]
                        q[row_a, ds] = physical7(xo ^ d5, q[row_a, ds])
                    delta[row_a] ^= np.uint32(u4_v)
                    x_bk[l_i] ^= d5
    return q


def main():
    raw = CompactRaw()
    p_h1 = SRC144 / "extensions/11_127_35_H1_relax/step0.npz"
    sp_h1 = json.loads((SRC144 / "work/11_127_35/H1/selected_partition.json").read_text())
    q0, w0, o0, e = load_table(p_h1)
    derive_and_verify_spec(q0, sp_h1)
    m0 = raw.exact_metrics(q0, w0, o0, e)
    print(f"H1_relax/step0: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f}")

    for tag, target_L, batches, exp_ccx in [
        ("H1_2xL14_B5_B8", 14, [5, 8], 3584.0),
        ("H1_4xL14_m20",   14, [4, 5, 7, 8], 3572.0),
        ("H1_2xL13_B5_B8", 13, [5, 8], 3562.0),
        ("H1_4xL13_m20",   13, [4, 5, 7, 8], 3528.0),
    ]:
        t0 = time.monotonic()
        q1 = project_h1_soft_L(q0, w0, o0, e, raw, sp_h1, target_L=target_L, batches=batches)
        m1 = raw.exact_metrics(q1, w0, o0, e)
        ml_list = []
        for k in range(15):
            prev = np.zeros((len(q1), 5), dtype=np.uint8) if k == 0 else q1[:, 5 * (k - 1) : 5 * k]
            nxt = q1[:, 5 * k : 5 * (k + 1)]
            st_k = inspect_batch_structure(prev, nxt)
            ml_list.append((k, st_k["m"], st_k["L"]))
        print(f"\n=== {tag} (est {exp_ccx:.0f} CCX) ===")
        print(f"  Batch (m,L): {ml_list}")
        print(f"  RAW PROJ ({time.monotonic()-t0:.1f}s): e1={m1['error_1']*1000:.4f} e2={m1['error_2']*1000:.4f} lam={m1['lambda_eff']:.5f} PASS={m1['passes']}")
        w1, o1, _ = continuation_opt(raw, q1, w0, o0, e, alpha=20.0, eta=2e-8, cut=0.01993, maxiter=320, e2_cut=0.01993, w2_extra=18.0)
        m2 = raw.exact_metrics(q1, w1, o1, e)
        print(f"  AFTER CONT ({time.monotonic()-t0:.1f}s): e1={m2['error_1']*1000:.4f} e2={m2['error_2']*1000:.4f} lam={m2['lambda_eff']:.5f} PASS={m2['passes']}")
        if m2["passes"]:
            w2, o2, m3 = copy_scale_opt(raw, q1, w1, o1, e, goal=3.914904)
            sc = compute_walk_score((11, 127, 35), exp_ccx, m3["lambda_eff"])
            out_d = HERE / f"runs/{tag}"
            out_d.mkdir(parents=True, exist_ok=True)
            store_npz(raw, q1, w2, o2, e, out_d / "best.npz")
            print(
                f"  *** PASSED & SCALED!! e1={m3['error_1']*1000:.4f} e2={m3['error_2']*1000:.4f} "
                f"lam={m3['lambda_eff']:.5f} Egap={m3['E_gap']:.6f} -> PROJ SCORE = {sc['walk_score']:,.2f} (vs #148 255,449,772) ***"
            )
        print(f"  rss={check_rss(tag):.1f}MB", flush=True)


if __name__ == "__main__":
    main()
