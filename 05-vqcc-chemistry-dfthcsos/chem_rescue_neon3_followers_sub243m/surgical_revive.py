# SPDX-License-Identifier: Apache-2.0
"""Neon Rescue #3 Surgical Multi-Follower Reviver (supports intact + L15_m16 / L14_m16 / L13_m16 / m18->m20!).

Uses exact bank_solver82_v2.dll `prices82` for L15_m16 (row-independent GP16), L14_m16 (zero ANF {13}),
and L13_m16 (zero ANF {11,13}) alongside all 5 zero-CCX superpowers from rescue_solver.py:
  - Exact 76x76 nonlinear free-leader + coupled invariant-Delta sweeps (prefix-bisected)
  - Exact L12 / L13 / L14 / L15_m16 bank & row refresh + bank syndrome switching
  - Exact regular-chain trellis moves (m18/m20/m22) + bank syndrome retag
  - Vectorized exact 64-bin one-body polish (all free cols + 2-angle pairs + invariant-Delta + L12/13/14/15)
  - Feasibility-first (W, o) continuation + Phase B Lambda Compression (eta ramp + Copies copy-scale)

100% Clean-Room Apache-2.0, CPU-only, single-threaded BLAS/OpenMP, <= 450 MB peak RSS.
"""
from __future__ import annotations

import copy
import ctypes as ct
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

from core_neon3 import (
    AIM,
    GP16,
    HERE,
    N,
    SRC144,
    STEP,
    CompactRaw,
    _dlls,
    _GP_LOOKUP,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    decode_fast,
    derive_and_verify_spec,
    gp_syndrome,
    load_table,
    matched,
    pack,
    pack5,
    parity_u2,
    physical7,
    planted_shift,
    proj,
    project_regular,
    pure_check,
    savejson,
    signed6,
    solve_trellis,
    splitmass,
    store_npz,
    unpack,
    unpack5,
    y_of,
)
from rescue_solver import (
    _apply_prefix_with_guard,
    _row_jacobians,
    accept_joint_blocks_order,
    accept_joint_rows_order,
    compute_two_body_state,
    get_free_cols,
    ptr,
    select_score,
    step_regular_trellis,
    super_free_and_invariant_sweep,
    super_omega_refresh,
    super_regular_bank_retag,
)


# ---------------------------------------------------------------------------
# Generalized partition verifier supporting omega (L12), L13_m16, L14_m16, L15_m16, local, and int m
# ---------------------------------------------------------------------------
CHK14_ROWS = [0, 1, 4, 5, 8, 9, 12, 13]
FREE14_ROWS = [2, 3, 6, 7, 10, 11, 14, 15]
Q1_ROWS = [0, 1, 8, 9]
Q2_ROWS = [2, 3, 10, 11]
Q3_ROWS = [4, 5, 12, 13]
FREE13_ROWS = [6, 7, 14, 15]


def verify_general_partition(q: np.ndarray, spec: list[dict]) -> None:
    pure_check(q)
    n = len(q)
    a = np.arange(n)
    n_full = (n // 16) * 16
    for ch in spec:
        lo, hi, m = ch["start"], ch["stop"], ch["mode"]
        z = q[:, 5 * lo : 5 * hi].reshape(n, hi - lo, 5)
        if m in ("omega", "L13_m16", "L14_m16", "L15_m16", "L15_m17"):
            d4 = pack5(z[:, 0] ^ z[:, 1])
            syn = gp_syndrome(unpack5(d4))
            if m == "L15_m17":
                syn = syn & 0x1FFF
            for st in range(0, n, 16):
                sb = syn[st : st + 16]
                assert np.all(sb == sb[0]), f"{m} GP16 syndrome break in bank {st // 16} chain {lo}..{hi}"
            b = d4[:n_full].reshape(-1, 16)
            if m == "omega":
                for q4 in (Q1_ROWS, Q2_ROWS, Q3_ROWS):
                    chk = b[:, q4[0]] ^ b[:, q4[1]] ^ b[:, q4[2]] ^ b[:, q4[3]]
                    assert not np.any(chk), f"L12 4-row check failed on {lo}..{hi}"
            elif m == "L13_m16":
                p1 = b[:, 0] ^ b[:, 1] ^ b[:, 8] ^ b[:, 9]
                p2 = b[:, 2] ^ b[:, 3] ^ b[:, 10] ^ b[:, 11]
                p3 = b[:, 4] ^ b[:, 5] ^ b[:, 12] ^ b[:, 13]
                assert np.array_equal(p1, p2) and np.array_equal(p1, p3), f"L13 ANF {{11,13}} check failed on {lo}..{hi}"
            elif m == "L14_m16":
                p1 = b[:, 0] ^ b[:, 1] ^ b[:, 8] ^ b[:, 9]
                p3 = b[:, 4] ^ b[:, 5] ^ b[:, 12] ^ b[:, 13]
                assert np.array_equal(p1, p3), f"L14 ANF {{13}} check failed on {lo}..{hi}"
        elif m == "local":
            assert np.all(((z[:, 0] ^ z[:, 1]) >> 6) == (((z[:, 0] ^ z[:, 1]) >> 5) & 1))
        else:
            P = np.array(ch["P"], dtype=np.uint16)
            T = np.array(ch["tags"], dtype=np.uint16)
            assert not np.any(T ^ T[a % 16] ^ T[(a // 16) * 16] ^ T[0])
            for j in range(1, hi - lo):
                pt = parity_u2(z[:, j - 1] ^ z[:, j], P)
                if j == 1:
                    kj = ch.get("first_k", 30 - m)
                elif j == hi - lo - 1 and hi - lo >= 3:
                    kj = ch.get("last_k", 30 - m)
                else:
                    kj = 30 - m
                mask = (1 << kj) - 1
                want = (T[:, 0] if hi - lo == 2 else (T[:, j] ^ T[:, j - 1])) & mask
                assert np.array_equal(pt & mask, want), f"Regular parity mismatch on {lo}..{hi} j={j}"


# Patch rescue_solver.verify_partition to use verify_general_partition!
import rescue_solver as _rs
_rs.verify_partition = verify_general_partition


def _cost_u4(f_bank: np.ndarray, l_idx: int, d_u4: int) -> float:
    return float(
        f_bank[l_idx, 0, d_u4 & 63]
        + f_bank[l_idx, 1, (d_u4 >> 6) & 63]
        + f_bank[l_idx, 2, (d_u4 >> 12) & 63]
        + f_bank[l_idx, 3, (d_u4 >> 18) & 63]
        + f_bank[l_idx, 4, (d_u4 >> 24) & 63]
    )


def _solve_l14_bank(f_bank: np.ndarray, words_s: np.ndarray) -> np.ndarray:
    """Given unconstrained optimal codewords words_s (16,) in coset s_h, enforce a[13]==0 (XOR(CHK14)==0)."""
    out = words_s.copy()
    err = 0
    for l_i in CHK14_ROWS:
        err ^= int(out[l_i])
    if err != 0:
        best_l = -1
        best_inc = 1e30
        for l_i in CHK14_ROWS:
            cur = int(out[l_i])
            inc = _cost_u4(f_bank, l_i, cur ^ err) - _cost_u4(f_bank, l_i, cur)
            if inc < best_inc:
                best_inc = inc
                best_l = l_i
        out[best_l] = np.uint32(int(out[best_l]) ^ err)
    return out


def _solve_l13_bank(f_bank: np.ndarray, words_s: np.ndarray, old_bank: np.ndarray) -> np.ndarray:
    """Enforce a[11]==0 and a[13]==0: XOR(Q1)==XOR(Q2)==XOR(Q3)==p for optimal p in GP16."""
    p1 = int(words_s[0] ^ words_s[1] ^ words_s[8] ^ words_s[9])
    p2 = int(words_s[2] ^ words_s[3] ^ words_s[10] ^ words_s[11])
    p3 = int(words_s[4] ^ words_s[5] ^ words_s[12] ^ words_s[13])
    p_old = int(old_bank[0] ^ old_bank[1] ^ old_bank[8] ^ old_bank[9])
    cand_p = list(dict.fromkeys([p1, p2, p3, 0, p_old]))
    best_out = None
    best_tot = 1e30
    for p in cand_p:
        out = words_s.copy()
        tot_inc = 0.0
        for q4, pq in ((Q1_ROWS, p1), (Q2_ROWS, p2), (Q3_ROWS, p3)):
            err = pq ^ p
            if err == 0:
                continue
            bl = -1
            bi = 1e30
            for l_i in q4:
                cur = int(out[l_i])
                inc = _cost_u4(f_bank, l_i, cur ^ err) - _cost_u4(f_bank, l_i, cur)
                if inc < bi:
                    bi = inc
                    bl = l_i
            out[bl] = np.uint32(int(out[bl]) ^ err)
            tot_inc += bi
        if tot_inc < best_tot:
            best_tot = tot_inc
            best_out = out
    return best_out


def super_soft_gp16_refresh(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.005,
    switch_bank_syndrome: bool = False,
    use_tilt: bool = True,
    max_accept: int = 100,
):
    """Exact GP16 trellis optimizer for L15_m16 (row-independent!), L14_m16 ({13} zero), and L13_m16 ({11,13} zero)!"""
    soft_chains = [ch for ch in spec if ch["mode"] in ("L15_m16", "L15_m17", "L14_m16", "L13_m16")]
    if not soft_chains:
        return 0
    _, _, cond98, _, bs82, _, _ = _dlls()
    lookup_gp14 = np.ascontiguousarray(_GP_LOOKUP, dtype=np.uint16)
    lookup_gp13 = np.ascontiguousarray(_GP_LOOKUP & 0x1FFF, dtype=np.uint16)

    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    g, h = st["g"], st["h"]
    grad_one = (st["z_vec"], st["rows"], st["e1_mat"], st["U1"], st["perm1"], alpha) if alpha > 0.0 else None

    n2 = len(u2)
    tail_rem = (n2 + N) % 16
    opts = q[N:].copy()
    has_row_coupled = any(ch["mode"] in ("L14_m16", "L13_m16") for ch in soft_chains) or switch_bank_syndrome

    for ch in soft_chains:
        mode = ch["mode"]
        k_gp = 13 if mode == "L15_m17" else 14
        n_syn = 1 << k_gp
        lookup_gp = lookup_gp13 if mode == "L15_m17" else lookup_gp14
        s = slice(5 * ch["start"], 5 * ch["stop"])
        qs = np.ascontiguousarray(q[N:, s], dtype=np.uint8)
        gs = np.ascontiguousarray(g[:, s], dtype=np.float64)
        hs = np.ascontiguousarray(h[:, s] * margin, dtype=np.float64)
        f = np.empty((n2, 5, 64), dtype=np.float32)
        root = np.empty(f.shape, dtype=np.uint8)
        cond98(n2, ptr(qs), ptr(gs), ptr(hs), ptr(f), ptr(root))
        old_d = pack5(qs[:, :5] ^ qs[:, 5:])
        old_syn = gp_syndrome(unpack5(old_d)) & (n_syn - 1)
        out_d = old_d.copy()

        # Process bank 4's two-body tail (rows 76..79 -> local rows 0..3 of q[N:], l=12..15)
        if mode in ("L15_m16", "L15_m17"):
            # All 4 rows 76..79 are 100% independent at bank 4's fixed syndrome!
            f4 = np.ascontiguousarray(f[:4], dtype=np.float64)
            m4 = np.empty((4, n_syn), dtype=np.float64)
            w4 = np.empty((4, n_syn), dtype=np.uint32)
            assert bs82.prices82(4, k_gp, ptr(lookup_gp), ptr(f4), ptr(m4), ptr(w4)) == 0
            s4 = int(old_syn[0])
            out_d[:4] = w4[:, s4]
        elif mode == "L14_m16":
            # Rows l=14,15 (indices 2,3 of q[N:]) are in FREE14_ROWS -> independent!
            f2 = np.ascontiguousarray(f[2:4], dtype=np.float64)
            m2 = np.empty((2, 16384), dtype=np.float64)
            w2 = np.empty((2, 16384), dtype=np.uint32)
            assert bs82.prices82(2, 14, ptr(lookup_gp), ptr(f2), ptr(m2), ptr(w2)) == 0
            s4 = int(old_syn[0])
            out_d[2:4] = w2[:, s4]
        elif mode == "L13_m16":
            # Rows l=14,15 (indices 2,3 of q[N:]) are in FREE13_ROWS -> independent!
            f2 = np.ascontiguousarray(f[2:4], dtype=np.float64)
            m2 = np.empty((2, 16384), dtype=np.float64)
            w2 = np.empty((2, 16384), dtype=np.uint32)
            assert bs82.prices82(2, 14, ptr(lookup_gp), ptr(f2), ptr(m2), ptr(w2)) == 0
            s4 = int(old_syn[0])
            out_d[2:4] = w2[:, s4]

        # Full two-body banks (start at index 4, step 16, up to n2 - tail_rem)
        mat16 = np.empty((16, n_syn), dtype=np.float64)
        w16 = np.empty((16, n_syn), dtype=np.uint32)
        for i in range(4, n2 - tail_rem, 16):
            f16 = np.ascontiguousarray(f[i : i + 16], dtype=np.float64)
            assert bs82.prices82(16, k_gp, ptr(lookup_gp), ptr(f16), ptr(mat16), ptr(w16)) == 0
            s_cur = int(old_syn[i])
            if switch_bank_syndrome:
                s_use = int(mat16.sum(0).argmin())
            else:
                s_use = s_cur
            if mode in ("L15_m16", "L15_m17"):
                out_d[i : i + 16] = w16[:, s_use]
            elif mode == "L14_m16":
                out_d[i : i + 16] = _solve_l14_bank(f[i : i + 16], w16[:, s_use])
            else:  # L13_m16
                out_d[i : i + 16] = _solve_l13_bank(f[i : i + 16], w16[:, s_use], old_d[i : i + 16])

        # Tail singleton (e.g. row 1472 -> l=0 of bank 92, 100% unconstrained!)
        if tail_rem == 1:
            row_t = n2 - 1
            best_d5 = f[row_t].argmin(axis=1).astype(np.uint8)
            out_d[row_t] = pack5(best_d5[None])[0]

        d5 = unpack5(out_d)
        rb = root[np.arange(n2)[:, None], np.arange(5), d5]
        opts[:, s] = physical7(np.column_stack((rb, rb ^ d5)), qs)

    loc = np.flatnonzero(np.any(opts != q[N:], axis=1))
    if not len(loc):
        return 0

    e2_old = float(np.linalg.norm(res))
    e1_old = float(np.linalg.norm(st["e1_mat"]))
    rows_old = st["rows"]

    if not has_row_coupled:
        # Pure row-independent L15_m16 at fixed bank syndromes!
        # Rank by proxy gain and pick top 240 rows for exact D x D greedy!
        if len(loc) > 260:
            # Score quickly by angle-cost proxy
            diff_m = np.abs(signed6(opts[loc]) - signed6(q[N:][loc])).sum(axis=1)
            # Even better: sort by gradient alignment
            d_s = signed6(opts[loc] ^ planted_shift(len(q))[N:][loc]) - signed6(q[N:][loc] ^ planted_shift(len(q))[N:][loc])
            prx = -(d_s * (g[loc] + h[loc] * d_s)).sum(axis=1)
            loc = loc[np.argsort(-prx)[:260]]
        order_taken, _ = accept_joint_rows_order(
            q[N:], loc, opts[loc], u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
            max_accept=max_accept,
        )
        del st, res, u2, y, grad_one
        gc.collect()
        n_acc, _ = _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, opts[loc], order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)
        return n_acc

    # Block-level acceptance (bank-level if switching syndromes, else fine sub-bank blocks for L14/L13!)
    if switch_bank_syndrome:
        block = (loc + N) // 16
        max_b = 18
    else:
        # Fine sub-bank blocks: for L14, CHK14 is 1 block and each of 8 FREE14 rows is its own block!
        if all(ch["mode"] == "L14_m16" for ch in soft_chains):
            grp = np.array([0, 0, 1, 2, 0, 0, 3, 4, 0, 0, 5, 6, 0, 0, 7, 8])
            block = ((loc + N) // 16) * 9 + grp[(loc + N) % 16]
        else:
            # L13: Q1+Q2+Q3 coupled as block 0, {6,7,14,15} independent!
            grp = np.array([0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 3, 4])
            block = ((loc + N) // 16) * 5 + grp[(loc + N) % 16]
        max_b = 45

    taken_blocks, loc_s, perm_s, _ = accept_joint_blocks_order(
        q[N:], opts, w, edges, loc, block, u2, y, res, grad_one, max_blocks=max_b
    )
    del st, res, u2, y, grad_one
    gc.collect()
    if taken_blocks:
        e1_cap = max(e1_old + 0.00025, 0.02015) if alpha > 0.0 else 1.0
        k = len(taken_blocks)
        n_tot_b = int(perm_s.max()) + 1
        while k >= 1:
            mask_b = np.zeros(n_tot_b, dtype=bool)
            mask_b[taken_blocks[:k]] = True
            change = loc_s[mask_b[perm_s]]
            qc = q.copy()
            qc[N + change] = opts[change]
            verify_general_partition(qc, spec)
            y_new = y_of(decode(qc[N:], edges), w)
            res_new = raw.target_residual(y_new, use_tilt=use_tilt)
            e2_new = float(np.linalg.norm(res_new))
            del res_new
            e1_new = float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_new), rows_old)[0]))
            if e1_new <= e1_cap and e2_new * e2_new + alpha * e1_new * e1_new < e2_old * e2_old + alpha * e1_old * e1_old - 1e-14:
                q[N:] = qc[N:]
                return int(len(change))
            k //= 2
    return 0


def super_one_body_general(raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, spec: list[dict], rounds: int = 6):
    """Run vectorized super_one_body_sweep PLUS one-body L15/L14/L13 refresh on banks 0..3!"""
    e1 = _rs.super_one_body_sweep(raw, q, w, o, edges, spec, rounds=rounds)
    soft_chains = [ch for ch in spec if ch["mode"] in ("L15_m16", "L15_m17", "L14_m16", "L13_m16")]
    if not soft_chains:
        return e1
    _, _, cond98, _, bs82, _, _ = _dlls()
    lookup_gp14 = np.ascontiguousarray(_GP_LOOKUP, dtype=np.uint16)
    lookup_gp13 = np.ascontiguousarray(_GP_LOOKUP & 0x1FFF, dtype=np.uint16)
    y = y_of(decode(q[N:], edges), w)
    H = raw.base - unpack(o.ravel() @ y)
    ev, V = np.linalg.eigh(H)
    q1 = q[:N].copy()
    rows = decode(q1, edges)

    def _eval(rmat):
        ia, ja = linear_sum_assignment(-np.abs(rmat @ V))
        vl = np.empty_like(ev)
        vl[ia] = ev[ja]
        er = (rmat.T * vl) @ rmat - H
        return er, vl, float(np.vdot(er, er))

    err, vals, cost = _eval(rows)
    g1, amp1 = chart_gradient(q1, edges, vals[:, None] * (rows @ err))
    g1 /= STEP
    h1 = 0.5 * (amp1 * vals[:, None]) ** 2

    for ch in soft_chains:
        mode = ch["mode"]
        k_gp = 13 if mode == "L15_m17" else 14
        n_syn = 1 << k_gp
        lookup_gp = lookup_gp13 if mode == "L15_m17" else lookup_gp14
        mat16 = np.empty((16, n_syn), dtype=np.float64)
        w16 = np.empty((16, n_syn), dtype=np.uint32)
        s = slice(5 * ch["start"], 5 * ch["stop"])
        qs = np.ascontiguousarray(q1[:64, s], dtype=np.uint8)
        gs = np.ascontiguousarray(g1[:64, s], dtype=np.float64)
        hs = np.ascontiguousarray(h1[:64, s] * 1.005, dtype=np.float64)
        f = np.empty((64, 5, 64), dtype=np.float32)
        rt = np.empty(f.shape, dtype=np.uint8)
        cond98(64, ptr(qs), ptr(gs), ptr(hs), ptr(f), ptr(rt))
        old_d = pack5(qs[:, :5] ^ qs[:, 5:])
        old_syn = gp_syndrome(unpack5(old_d)) & (n_syn - 1)
        for hb in range(4):
            sl = slice(16 * hb, 16 * hb + 16)
            f16 = np.ascontiguousarray(f[sl], dtype=np.float64)
            assert bs82.prices82(16, k_gp, ptr(lookup_gp), ptr(f16), ptr(mat16), ptr(w16)) == 0
            s_cur = int(old_syn[16 * hb])
            if mode in ("L15_m16", "L15_m17"):
                d_new = w16[:, s_cur]
                grps = [[l_i] for l_i in range(16)]
            elif mode == "L14_m16":
                d_new = _solve_l14_bank(f[sl], w16[:, s_cur])
                grps = [CHK14_ROWS] + [[l_i] for l_i in FREE14_ROWS]
            else:
                d_new = _solve_l13_bank(f[sl], w16[:, s_cur], old_d[sl])
                grps = [Q1_ROWS + Q2_ROWS + Q3_ROWS] + [[l_i] for l_i in FREE13_ROWS]
            d5 = unpack5(d_new)
            rb = rt[16 * hb + np.arange(16)[:, None], np.arange(5), d5]
            yp = physical7(np.column_stack((rb, rb ^ d5)), qs[sl])
            for g_r in grps:
                r_idx = [16 * hb + l_i for l_i in g_r]
                if np.array_equal(yp[g_r], q1[r_idx, s]):
                    continue
                tq = q1.copy()
                tq[r_idx, s] = yp[g_r]
                rt_try = rows.copy()
                rt_try[r_idx] = decode_fast(tq[r_idx], edges)
                er_t, vl_t, c_t = _eval(rt_try)
                if c_t < cost - 1e-13:
                    q1 = tq
                    rows, err, vals, cost = rt_try, er_t, vl_t, c_t
        # Also row-independent bank 4 one-body rows (l=0..11 in rows 64..75) for L15_m16/L15_m17!
        if mode in ("L15_m16", "L15_m17"):
            qs4 = np.ascontiguousarray(q1[64:N, s], dtype=np.uint8)
            gs4 = np.ascontiguousarray(g1[64:N, s], dtype=np.float64)
            hs4 = np.ascontiguousarray(h1[64:N, s] * 1.005, dtype=np.float64)
            f12 = np.empty((12, 5, 64), dtype=np.float32)
            rt12 = np.empty(f12.shape, dtype=np.uint8)
            cond98(12, ptr(qs4), ptr(gs4), ptr(hs4), ptr(f12), ptr(rt12))
            s4 = int(gp_syndrome(unpack5(pack5(qs4[0:1, :5] ^ qs4[0:1, 5:])))[0]) & (n_syn - 1)
            m12 = np.empty((12, n_syn), dtype=np.float64)
            w12 = np.empty((12, n_syn), dtype=np.uint32)
            f12_64 = np.ascontiguousarray(f12, dtype=np.float64)
            assert bs82.prices82(12, k_gp, ptr(lookup_gp), ptr(f12_64), ptr(m12), ptr(w12)) == 0
            d5 = unpack5(w12[:, s4])
            rb = rt12[np.arange(12)[:, None], np.arange(5), d5]
            yp = physical7(np.column_stack((rb, rb ^ d5)), qs4)
            for l_i in range(12):
                ri = 64 + l_i
                if np.array_equal(yp[l_i], q1[ri, s]):
                    continue
                tq = q1.copy()
                tq[ri, s] = yp[l_i]
                rt_try = rows.copy()
                rt_try[ri] = decode_fast(tq[ri : ri + 1], edges)[0]
                er_t, vl_t, c_t = _eval(rt_try)
                if c_t < cost - 1e-13:
                    q1 = tq
                    rows, err, vals, cost = rt_try, er_t, vl_t, c_t
    q[:N] = q1
    verify_general_partition(q, spec)
    return math.sqrt(cost) * 1000.0


def apply_relaxations(q: np.ndarray, spec: list[dict], relax_str: str) -> list[dict]:
    """Apply surgical constraint relaxations specified as comma-separated 'batch:mode', e.g. '8:L15_m16' or '4:m20'."""
    spec = copy.deepcopy(spec)
    # Only call derive_and_verify_spec when spec uses only standard modes (omega/local/int)
    if all(ch["mode"] in ("omega", "local") or isinstance(ch["mode"], int) for ch in spec):
        derive_and_verify_spec(q, spec)
    else:
        verify_general_partition(q, spec)
    if not relax_str or relax_str.lower() == "none":
        verify_general_partition(q, spec)
        return spec
    for item in relax_str.split(","):
        b_s, new_mode = item.strip().split(":")
        b_idx = int(b_s)
        found = False
        for ch in spec:
            if ch["start"] < b_idx < ch["stop"]:
                found = True
                if new_mode in ("L15_m16", "L15_m17", "L14_m16", "L13_m16"):
                    assert ch["mode"] in ("omega", "L15_m16") and ch["stop"] == ch["start"] + 2 and b_idx == ch["start"] + 1
                    ch["mode"] = new_mode
                elif new_mode.startswith("m"):
                    new_m = int(new_mode[1:])
                    assert isinstance(ch["mode"], int)
                    if b_idx == ch["start"] + 1 and ch["stop"] - ch["start"] >= 3:
                        # Relax ONLY first link via first_k = 30 - new_m!
                        ch["first_k"] = 30 - new_m
                        P = np.array(ch["P"], dtype=np.uint16)
                        lo, hi = ch["start"], ch["stop"]
                        ref_t = parity_u2(q[:, 5 * lo : 5 * lo + 5], P)
                        tags = np.array([parity_u2(q[:, 5 * k : 5 * k + 5], P) ^ ref_t for k in range(lo, hi)]).T
                        tags = tags ^ tags[:, 1:2]
                        tags[:, 0] &= (1 << ch["first_k"]) - 1
                        if "last_k" in ch:
                            tags[:, -1] &= (1 << ch["last_k"]) - 1
                        ch["tags"] = tags.astype(np.uint16).tolist()
                    elif b_idx == ch["stop"] - 1 and ch["stop"] - ch["start"] >= 3:
                        # Relax ONLY last link via last_k = 30 - new_m!
                        ch["last_k"] = 30 - new_m
                        P = np.array(ch["P"], dtype=np.uint16)
                        lo, hi = ch["start"], ch["stop"]
                        ref_t = parity_u2(q[:, 5 * lo : 5 * lo + 5], P)
                        tags = np.array([parity_u2(q[:, 5 * k : 5 * k + 5], P) ^ ref_t for k in range(lo, hi)]).T
                        tags = tags ^ tags[:, 1:2]
                        if "first_k" in ch:
                            tags[:, 0] &= (1 << ch["first_k"]) - 1
                        tags[:, -1] &= (1 << ch["last_k"]) - 1
                        ch["tags"] = tags.astype(np.uint16).tolist()
                        # If both ends are relaxed below mode, downgrade entire chain for 4x faster trellis!
                        if ch.get("first_k", 30 - ch["mode"]) == ch["last_k"] < 30 - ch["mode"]:
                            k_new = ch["last_k"]
                            mask = (1 << k_new) - 1
                            ch["mode"] = 30 - k_new
                            ch["P"] = (np.array(ch["P"], dtype=np.uint16) & mask).tolist()
                            ch["tags"] = (np.array(ch["tags"], dtype=np.uint16) & mask).tolist()
                            ch.pop("first_k", None)
                            ch.pop("last_k", None)
                    else:
                        # Relax entire chain to new_m (truncate parity bits of P & tags to 30 - new_m!)
                        k_new = 30 - new_m
                        mask = (1 << k_new) - 1
                        ch["mode"] = new_m
                        ch["P"] = (np.array(ch["P"], dtype=np.uint16) & mask).tolist()
                        ch["tags"] = (np.array(ch["tags"], dtype=np.uint16) & mask).tolist()
                        if "first_k" in ch:
                            ch["first_k"] = min(ch["first_k"], k_new)
                        if "last_k" in ch:
                            ch["last_k"] = min(ch["last_k"], k_new)
                elif new_mode == "free":
                    # Drop this 2-node omega chain completely (makes both batches free)
                    assert ch["stop"] == ch["start"] + 2
                    spec.remove(ch)
                    break
                else:
                    raise ValueError(f"Unknown relax mode: {new_mode}")
        assert found, f"Batch {b_idx} not found in any chain!"
    verify_general_partition(q, spec)
    return spec


def run_surgical(
    label: str,
    start_npz: Path,
    cfg_path: Path,
    out_dir: Path,
    raw: CompactRaw,
    relax_str: str = "none",
    cycles: int = 12,
    budget_s: float = 360.0,
    part_path: Path | None = None,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    if part_path is not None:
        base_spec = json.loads(part_path.read_text(encoding="utf-8"))["chains"]
    else:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        sp_path = cfg_path.parent / "selected_partition.json"
        base_spec = json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else cfg["chains"]

    q, w, o, edges = load_table(start_npz)
    spec = apply_relaxations(q, base_spec, relax_str)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"\n[SURGICAL {label}] relax={relax_str} START ({start_npz.parent.name}/{start_npz.name}) | "
        f"e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f} "
        f"Egap={m0['E_gap']:.6f} rss={check_rss(label+'_s0'):.1f}MB",
        flush=True,
    )

    best_q, best_w, best_o, best_spec, best_m = q.copy(), w.copy(), o.copy(), copy.deepcopy(spec), dict(m0)
    history = [dict(stage="start", elapsed=0.0, **m0)]
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))

    def _record(tag: str, qq, ww, oo, sp):
        nonlocal best_q, best_w, best_o, best_spec, best_m
        mm = raw.exact_metrics(qq, ww, oo, edges)
        history.append(dict(stage=tag, elapsed=round(time.monotonic() - t0, 1), **mm))
        if select_score(mm) < select_score(best_m):
            best_q, best_w, best_o, best_spec, best_m = qq.copy(), ww.copy(), oo.copy(), copy.deepcopy(sp), dict(mm)
            store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
            savejson(out_dir / "best_partition.json", dict(chains=best_spec))
        print(
            f"  [{label} {tag:13s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
            f"e2={mm['error_2']*1000:.4f} lam={mm['lambda_eff']:.5f} Egap={mm['E_gap']:.6f} "
            f"PASS={mm['passes']} | best=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},{best_m['lambda_eff']:.4f}) "
            f"rss={check_rss(tag):.1f}MB",
            flush=True,
        )
        return mm

    def _cur_e1():
        y_t = y_of(decode(q[N:], edges), w)
        return float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_t), decode(q[:N], edges))[0])) * 1000.0

    def _pick_alpha(e1_val: float, cyc: int) -> float:
        # Empirically proven sweet spot from c1/c3/c5 (-0.018..-0.021 mHa/cycle, zero e1 spikes!)
        if e1_val > 21.0:
            a = 0.075
        elif e1_val > 20.05:
            a = 0.042
        elif e1_val > 19.96:
            a = 0.022
        elif e1_val > 19.85:
            a = 0.018
        elif e1_val > 19.60:
            a = 0.012
        else:
            a = 0.006
        return a

    super_one_body_general(raw, q, w, o, edges, spec, rounds=7)
    m_cur = _record("one0", q, w, o, spec)

    for cyc in range(cycles):
        if time.monotonic() - t0 > budget_s:
            break
        if best_m["passes"] and best_m["error_1"] < 0.01988 and best_m["error_2"] < 0.01988:
            break

        # 1) Soft GP16 (L15_m16 / L14_m16 / L13_m16) exact trellis refresh + bank syndrome switch!
        a0 = _pick_alpha(_cur_e1(), cyc)
        ns1 = super_soft_gp16_refresh(raw, q, w, o, edges, spec, alpha=a0, switch_bank_syndrome=False, use_tilt=True, max_accept=140)
        ns2 = super_soft_gp16_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), switch_bank_syndrome=True, use_tilt=True)

        # 2) Superpowers 1+2: Free leaders + coupled invariant-Delta
        na1, _ = super_free_and_invariant_sweep(
            raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), max_rows=480, cd_rounds=3, use_tilt=True, max_accept=160
        )
        # 3) Remaining L12 (omega) bank refresh
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), n_coset_options=1, use_tilt=True, max_blocks=55)
        no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), n_coset_options=6, max_coset_banks=24, use_tilt=True, max_blocks=14)
        # 4) Regular m20/m18/m22 trellis + occasional bank syndrome retag (re-polish one-body first if e1 > 19.94!)
        if _cur_e1() > 19.94:
            super_one_body_general(raw, q, w, o, edges, spec, rounds=2)
        nr1 = step_regular_trellis(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), limit=420, use_tilt=True, max_accept=160)
        nr2 = 0
        if cyc % 4 == 0:
            nr2 = super_regular_bank_retag(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), max_banks=20, use_tilt=True)
        # 5) Second soft GP16 + one-body sweep
        ns3 = super_soft_gp16_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1(), cyc), switch_bank_syndrome=False, use_tilt=True, max_accept=140)
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(f"    moves(c{cyc}): soft={ns1}+{ns2}+{ns3} sup={na1} om={no1}+{no2} reg={nr1}+retag{nr2}", flush=True)
        if m_d["passes"] and m_d["error_1"] < 0.01990 and m_d["error_2"] < 0.01990:
            break

        # 6) Feasibility-first (W, o) continuation!
        eta_c = [2e-9, 5e-10, 1e-8, 5e-10, 5e-9][cyc % 5]
        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=22.0 if m_d["error_1"] > 0.01995 else 14.0,
            eta=eta_c, cut=0.01992, maxiter=320, e2_cut=0.01990, w2_extra=24.0,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=5)
        m_cur = _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()

        if select_score(m_cur)[1] > select_score(best_m)[1] + 0.30 and not best_m["passes"]:
            q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
            m_cur = dict(best_m)

    # Phase B: Lambda compression once PASSED!
    if best_m["passes"]:
        print(f"  [{label}] === PASSED!! Phase B: Deep Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.0e-7, 3.0e-7, 1.0e-6, 2.5e-6, 5.0e-6)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=28.0, eta=eta_b, cut=0.01997, maxiter=320,
                e2_cut=0.01997, w2_extra=32.0, lam_weight_select=0.012,
            )
            q_t = q.copy()
            super_one_body_general(raw, q_t, w_t, o_t, edges, spec, rounds=4)
            m_t = _record(f"lam_c{b_i}", q_t, w_t, o_t, spec)
            if m_t["passes"]:
                q, w, o = q_t, w_t, o_t
                w_sc, o_sc, m_sc = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
                _record(f"lam_sc{b_i}", q, w_sc, o_sc, spec)
                if m_sc["passes"] and m_sc["lambda_eff"] < m_t["lambda_eff"]:
                    w, o = w_sc, o_sc
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        w_sc, o_sc, _ = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
        _record("copies_scale", q, w_sc, o_sc, spec)

    verify_general_partition(best_q, best_spec)
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))
    summary = dict(
        label=label,
        relax=relax_str,
        source=str(start_npz),
        before=m0,
        after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(check_rss(label + "_done"), 2),
        history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[SURGICAL {label}] DONE in {summary['elapsed_s']}s | "
        f"BEFORE=({m0['error_1']*1000:.4f},{m0['error_2']*1000:.4f},lam={m0['lambda_eff']:.4f}) -> "
        f"AFTER=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},lam={best_m['lambda_eff']:.4f},Egap={best_m['E_gap']:.6f}) "
        f"PASS={best_m['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relax", default="none")
    ap.add_argument("--part", default="")
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--budget", type=float, default=360.0)
    args = ap.parse_args()

    raw = CompactRaw()
    run_surgical(
        args.label,
        Path(args.npz),
        Path(args.cfg),
        Path(args.out),
        raw,
        relax_str=args.relax,
        cycles=args.cycles,
        budget_s=args.budget,
        part_path=Path(args.part) if args.part else None,
    )
