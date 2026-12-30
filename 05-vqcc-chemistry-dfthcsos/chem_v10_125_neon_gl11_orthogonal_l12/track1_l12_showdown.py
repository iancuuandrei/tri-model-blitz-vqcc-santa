# SPDX-License-Identifier: Apache-2.0
"""Track 1 (#125): GL(11, 2) Per-Batch & Orthogonal-Axis L12 / M16 Chemistry Showdown.

Compares head-to-head against #114 on 15/95/29_margin (A=1,501) and 24/63/24 control (A=1,588):
  - baseline_114   : M_k = I (shared q0..q3)
  - block_tri      : h'=h, l'=B_k*l ^ C_k*h ^ c_k (exact bank-preserving per-batch shear)
  - shared_cross   : Single global 1-body-shielded cross-bank M_cross (H_eff=96 on 1501, 104 on 1588)
  - ortho_2axis    : Alternating 2-axis orthogonal M_even (q0..q3) vs M_odd (q4..q7)
  - ortho_2cross   : Alternating 2-axis orthogonal BOTH cross-bank (shield_q4567 vs q1,q3,q5,q7)
  - perbatch_gl11  : Curvature-optimized distinct M_k in GL(8,2)xI3 (H_eff<=96) / GL(7,2)xI4 (H_eff<=104)

Strictly CPU-only, single-threaded BLAS/OMP, hard RSS <= 255 MB, exact FP64 M.npy verification.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from guard125 import WORK_DIR, peak_rss_bytes, safe_dump_json
from gl11_ops import (
    analyze_map,
    gf2_inv,
    make_cross_bank_1b_shielded,
    make_perm_mat,
    sample_block_triangular,
    sample_subspace_gl,
    synthesize_affine_ops,
)
from chem125 import (
    N,
    STEP_RAD,
    audit_gl11_l12,
    build_Y,
    cov_psd_sweeps,
    curvature,
    decode_words,
    err_e2_mha,
    eval_table,
    load_shape,
    signed6,
    tangent_words,
    verify_raw_fcidump_words,
)

# Load compiled clean-room C kernel
LIB = ct.CDLL(str(WORK_DIR / "ortho_l12.dll"))
_I = ct.c_int
_VP = ct.c_void_p
_D = ct.c_double

LIB.screen_batch_quads.argtypes = [_I, _I, _VP, _VP, _VP, _VP]
LIB.screen_batch_quads.restype = _D

LIB.project_single_batch.argtypes = [_I, _I, _VP, _VP, _VP, _VP, _I, _VP]
LIB.project_single_batch.restype = _D

LIB.project_shared_M.argtypes = [_I, _I, _VP, _I, _I, _I, _VP, _VP, _VP]
LIB.project_shared_M.restype = None

LIB.delta_quad_sweep.argtypes = [_I, _I, _VP, _VP, _VP, _VP, _VP, _VP, _I, _I, _VP]
LIB.delta_quad_sweep.restype = _D

LIB.swap_rows_shared.argtypes = [_I, _I, _I, _I, _I, _VP, _VP, _VP, _VP, _VP]
LIB.swap_rows_shared.restype = None

LIB.swap_rows_multi.argtypes = [_I, _I, _I, _I, _VP, _VP, _VP, _VP, _VP, _VP, _VP]
LIB.swap_rows_multi.restype = None


def _ptr(arr: np.ndarray | None) -> int:
    if arr is None:
        return 0
    assert arr.flags.c_contiguous, f"Array not C-contiguous: shape={arr.shape}, dtype={arr.dtype}"
    return arr.ctypes.data


def make_shield_q3456() -> tuple[np.ndarray, int]:
    """Cross-bank rotation inside q0..q6 (fixes q7..q10 -> H_eff=104 on A=1588, H_eff=96 on 1501).
    l'_0 = q_3, l'_1 = q_5^1, l'_2 = q_6^1, l'_3 = q_4; h' = (q_0, q_1, q_2, q_7, q_8, q_9, q_10).
    """
    perm = [3, 5, 6, 4, 0, 1, 2, 7, 8, 9, 10]
    return make_perm_mat(perm), 6


def make_ortho_q1357() -> tuple[np.ndarray, int]:
    """Second cross-bank axis orthogonal to q0..q3 AND crossing q4..q7 (fixes q8..q10 -> H_eff<=96 on 1501).
    l'_0 = q_1, l'_1 = q_5^1, l'_2 = q_7^1, l'_3 = q_3; h' = (q_0, q_2, q_4, q_6, q_8, q_9, q_10).
    Notice: q5=0,q7=0 covers a in [0..31], paired with q5=1 or q7=1 (>= 32 / >= 128).
    """
    perm = [1, 5, 7, 3, 0, 2, 4, 6, 8, 9, 10]
    return make_perm_mat(perm), 6


def make_ortho_q0256() -> tuple[np.ndarray, int]:
    """Second cross-bank axis inside q0..q6 for A=1588 (fixes q7..q10 -> H_eff=104).
    l'_0 = q_0, l'_1 = q_4^1, l'_2 = q_6^1, l'_3 = q_2; h' = (q_1, q_3, q_5, q_7, q_8, q_9, q_10).
    """
    perm = [0, 4, 6, 2, 1, 3, 5, 7, 8, 9, 10]
    return make_perm_mat(perm), 6


def pack_banks_for_c(batch_maps: dict[int, tuple[np.ndarray, int]], A: int):
    """Build C-contiguous bank_rows_flat, n_banks_arr, bank_offsets, and per-batch metadata."""
    n_banks_arr = np.zeros(15, dtype=np.int32)
    bank_offsets = np.zeros(15, dtype=np.int32)
    chunks = []
    infos = {}
    off = 0
    for k in range(15):
        if k in batch_maps:
            M_k, c_k = batch_maps[k]
            info = analyze_map(M_k, c_k, A, low_bits=4, n_onebody=N)
            infos[k] = info
            bm = np.ascontiguousarray(info["bank_map"], dtype=np.int32)
            nb = bm.shape[0]
            n_banks_arr[k] = nb
            bank_offsets[k] = off
            chunks.append(bm.reshape(-1))
            off += nb
    flat = np.ascontiguousarray(np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.int32), dtype=np.int32)
    return n_banks_arr, bank_offsets, flat, infos


def select_batch_maps(
    regime: str,
    shape_tag: str,
    A: int,
    locked_batches: list[int],
    q0: np.ndarray,
    h_curv: np.ndarray,
    seed: int = 125,
) -> dict[int, tuple[np.ndarray, int]]:
    """Construct M_k, c_k for each locked batch k under the chosen regime."""
    rng = np.random.default_rng(seed)
    I11 = np.eye(11, dtype=np.uint8)
    maps: dict[int, tuple[np.ndarray, int]] = {}

    if regime == "baseline_114":
        for k in locked_batches:
            maps[k] = (I11.copy(), 0)
        return maps

    if regime == "shared_cross":
        mc = make_cross_bank_1b_shielded(A) if A <= 1536 else make_shield_q3456()
        for k in locked_batches:
            maps[k] = (mc[0].copy(), mc[1])
        return maps

    if regime == "ortho_2axis":
        # Literally prompt's flagship: even batches l=(q0..q3), odd batches l=(q4..q7) [or q3..q6 for 1588]
        m_odd = make_cross_bank_1b_shielded(A) if A <= 1536 else make_shield_q3456()
        for k in locked_batches:
            maps[k] = (I11.copy(), 0) if (k % 2 == 0) else (m_odd[0].copy(), m_odd[1])
        return maps

    if regime == "ortho_2cross":
        # Two mutually orthogonal CROSS-BANK axes (BOTH protecting 1-body rows, H_eff<=96 / <=104!)
        if A <= 1536:
            m_ev = make_cross_bank_1b_shielded(A)
            m_od = make_ortho_q1357()
        else:
            m_ev = make_shield_q3456()
            m_od = make_ortho_q0256()
        for k in locked_batches:
            maps[k] = (m_ev[0].copy(), m_ev[1]) if (k % 2 == 0) else (m_od[0].copy(), m_od[1])
        return maps

    if regime in ("block_tri", "perbatch_gl11"):
        # Screen candidate maps per batch k using fast C screening score!
        n_cands = 250 if regime == "block_tri" else 320
        active_bits = list(range(8)) if A <= 1536 else list(range(7))
        # Pre-generate candidate pool (structured + random) so we avoid duplicate low subspaces on consecutive batches
        prev_quad_sig = None
        for k in locked_batches:
            q_k = np.ascontiguousarray(q0[:, 5 * k : 5 * (k + 1)], dtype=np.uint8)
            q_p = np.ascontiguousarray(q0[:, 5 * (k - 1) : 5 * k], dtype=np.uint8) if k > 0 else None
            # Heavily weight 1-body rows in map selection for perbatch_gl11 so 1-body stays protected
            h_k = np.ascontiguousarray(h_curv[:, 5 * k : 5 * (k + 1)], dtype=np.float64).copy()
            if regime == "perbatch_gl11":
                h_k[:N] *= 25.0

            cands = []
            if regime == "block_tri":
                cands.append((I11.copy(), 0))
                for _ in range(n_cands):
                    cands.append(sample_block_triangular(rng, allow_B=True, allow_C=True, low_bits=4))
            else:
                # Seed with our hand-crafted shielded cross-bank axes plus random GL(8,2) / GL(7,2)
                if A <= 1536:
                    cands.append(make_cross_bank_1b_shielded(A))
                    cands.append(make_ortho_q1357())
                else:
                    cands.append(make_shield_q3456())
                    cands.append(make_ortho_q0256())
                for _ in range(n_cands):
                    cands.append(sample_subspace_gl(active_bits, rng, random_c_low=True))

            best_score = None
            best_mc = None
            best_sig = None
            for M_c, c_c in cands:
                info = analyze_map(M_c, c_c, A, low_bits=4, n_onebody=N)
                if regime == "perbatch_gl11":
                    # Enforce hard H_eff cap (<=96 on 1501, <=104 on 1588) and reject all-1b quads!
                    h_lim = 96 if A <= 1536 else 104
                    if info["H_eff"] > h_lim:
                        continue
                    if info["onebody_quad_hist"][4] > 0 or (A <= 1536 and info["onebody_quad_hist"][3] > 0):
                        continue
                # Ensure distinct quad partition from batch k-1 to test genuine orthogonal-axis decorrelation
                q_arr = np.ascontiguousarray(info["quads"], dtype=np.int32)
                sig = tuple(sorted(tuple(sorted(row)) for row in q_arr[:8].tolist()))
                if regime == "perbatch_gl11" and prev_quad_sig is not None and sig == prev_quad_sig:
                    continue
                sc = LIB.screen_batch_quads(
                    A, len(q_arr), _ptr(q_arr), _ptr(q_k), _ptr(q_p), _ptr(h_k)
                )
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_mc = (M_c, c_c)
                    best_sig = sig
            assert best_mc is not None
            maps[k] = best_mc
            prev_quad_sig = best_sig
        return maps

    raise ValueError(f"Unknown regime: {regime}")


def smooth_delta_relax(
    q: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    h_curv: np.ndarray,
    locked_batches: list[int],
    infos: dict[int, dict],
    steps: int = 4,
    use_physical_grad: bool = True,
) -> np.ndarray:
    """Joint smooth Delta-parity relaxation across ALL locked batches simultaneously.

    For each locked batch k and each legal quad Q in Q_k:
      Delta_k = W_k ^ W_{k-1}  (or W_0 for k==0)
      Smooth parity = prod_{a in Q} s(W_k[a]) * prod_{a in Q} s(W_{k-1}[a])
    Backpropagates exact smooth parity gradient into BOTH W_k and W_{k-1}, combined
    with exact FP64 M.npy molecular gradient!
    """
    a0 = signed6(q)
    x = a0.copy()
    k_start = locked_batches[0]
    head = 5 * max(0, k_start - 1) if k_start > 0 else 0
    rng = np.random.default_rng(125 + len(locked_batches))
    x[:, head:] += rng.uniform(-0.18, 0.18, x[:, head:].shape)
    x = np.clip(x, -32.0, 31.0)

    # Pre-extract quad index arrays for each locked batch
    batch_quads = {k: infos[k]["quads"] for k in locked_batches}

    for it in range(steps):
        ht = h_curv * 0.5
        gt = ht * (x - a0)
        if use_physical_grad:
            _, g_phys, h_phys = tangent_words(x[N:], edges, w)
            gt[N:] = g_phys
            ht[N:] = h_phys

        # Compute smooth bit signs for all columns >= head once per step
        lo = np.floor(x).astype(np.int64)
        v = x - lo
        v_poly = v * v * (3.0 - 2.0 * v)
        dv_poly = 6.0 * v * (1.0 - v)

        # Accumulate smooth Delta-parity gradients across all locked batches
        for bit in range(6):
            z = 1.0 - 2.0 * ((lo >> bit) & 1)
            dif = (1.0 - 2.0 * (((lo + 1) >> bit) & 1)) - z
            s = z + dif * v_poly  # (A, 75)
            ds_dx = dif * dv_poly  # (A, 75)

            for k in locked_batches:
                q_idx = batch_quads[k]  # (nq, 4)
                if len(q_idx) == 0:
                    continue
                c_k = slice(5 * k, 5 * (k + 1))
                sk = s[q_idx, c_k]  # (nq, 4, 5)
                pk = np.prod(sk, axis=1)  # (nq, 5)
                if k == 0:
                    # Target: pk == +1 => loss = sum(1 - pk), d/d(sk_l) = -prod_{j!=l} sk_j
                    # Weight by min curvature across quad
                    mu = 0.25 * np.min(ht[q_idx, c_k], axis=1, keepdims=True)  # (nq, 1, 5)
                    for l in range(4):
                        other = sk[:, (l + 1) % 4] * sk[:, (l + 2) % 4] * sk[:, (l + 3) % 4]
                        g_add = -mu[:, 0] * other * ds_dx[q_idx[:, l], c_k]
                        np.add.at(gt[:, c_k], q_idx[:, l], g_add)
                        np.add.at(ht[:, c_k], q_idx[:, l], mu[:, 0] * 16.0)
                else:
                    c_p = slice(5 * (k - 1), 5 * k)
                    sp = s[q_idx, c_p]  # (nq, 4, 5)
                    pp = np.prod(sp, axis=1)  # (nq, 5)
                    # loss = sum(1 - pk * pp)
                    mu_k = 0.25 * np.min(ht[q_idx, c_k], axis=1, keepdims=True)
                    mu_p = 0.25 * np.min(ht[q_idx, c_p], axis=1, keepdims=True)
                    mu = np.minimum(mu_k, mu_p)
                    for l in range(4):
                        ok = sk[:, (l + 1) % 4] * sk[:, (l + 2) % 4] * sk[:, (l + 3) % 4]
                        op = sp[:, (l + 1) % 4] * sp[:, (l + 2) % 4] * sp[:, (l + 3) % 4]
                        gk_add = -mu[:, 0] * pp * ok * ds_dx[q_idx[:, l], c_k]
                        gp_add = -mu[:, 0] * pk * op * ds_dx[q_idx[:, l], c_p]
                        np.add.at(gt[:, c_k], q_idx[:, l], gk_add)
                        np.add.at(ht[:, c_k], q_idx[:, l], mu[:, 0] * 16.0)
                        np.add.at(gt[:, c_p], q_idx[:, l], gp_add)
                        np.add.at(ht[:, c_p], q_idx[:, l], mu[:, 0] * 16.0)

        step = np.clip(-0.30 * np.clip(gt / np.maximum(ht, 1e-18), -1.2, 1.2), -0.49, 0.49)
        x = np.clip(a0 + np.clip((x - a0) + step, -0.49, 0.49), -32.0, 31.0)
    return x


def run_case(
    shape_tag: str,
    regime: str,
    k_locks: int,
    m16: int = 0,
    freeze_1b: bool = False,
    n_lift_rounds: int = 5,
    log_path: Path | None = None,
) -> dict:
    """Run one complete (shape, regime, k_locks, m16) experiment and return exact FP64 metrics."""
    t0 = time.perf_counter()
    q0, edges, w0, o0 = load_shape(shape_tag)
    R, B, C = w0.shape
    A = len(q0)
    locked_batches = list(range(15 - k_locks, 15))
    k_start = locked_batches[0]
    head = 5 * max(0, 14 - k_locks)  # first node touched by locked transitions (W_{k_start-1}..W_14)

    # Initial curvature
    h_curv = curvature(q0, edges, w0, o0, w_1b_mult=(2.0 if freeze_1b else 0.07))

    # Build M_k maps for all locked batches
    batch_maps = select_batch_maps(regime, shape_tag, A, locked_batches, q0, h_curv)

    # Check if all locked batches share the exact same (M, c)
    m0_ref, c0_ref = batch_maps[locked_batches[0]]
    is_shared = all(
        np.array_equal(batch_maps[k][0], m0_ref) and batch_maps[k][1] == c0_ref
        for k in locked_batches
    )

    q = q0.copy()
    w = w0.copy()
    order = np.arange(A, dtype=np.int32)

    # Sector-local row shuffle (0.000 mHa chemistry isomorphism) for BOTH shared-M AND multi-M regimes!
    if is_shared:
        info0 = analyze_map(m0_ref, c0_ref, A, low_bits=4, n_onebody=N)
        q_arr = np.ascontiguousarray(info0["quads"], dtype=np.int32)
        row_quad = np.full(A, -1, dtype=np.int32)
        for qi, row4 in enumerate(q_arr):
            row_quad[row4] = qi
        # Place highest-curvature rows in free slots first, then run 17,000 sector-local swaps
        for a_s, c_s in [(0, N)] + [(s, s + B) for s in range(N, A, B)]:
            labels = row_quad[a_s:c_s]
            z_idx = np.arange(a_s, c_s)
            ids = z_idx[np.argsort(-np.sum(np.sqrt(h_curv[a_s:c_s, head:]), axis=1))]
            free_z = z_idx[labels < 0]
            order[free_z] = ids[: len(free_z)]
            rest_z = z_idx[labels >= 0]
            rk = np.argsort(np.argsort(labels[labels >= 0], kind="stable"), kind="stable")
            order[rest_z[np.argsort(rk % 4)]] = ids[len(free_z) :]
        q = np.ascontiguousarray(q[order], dtype=np.uint8)
        h_curv = np.ascontiguousarray(h_curv[order], dtype=np.float64)
        LIB.swap_rows_shared(
            A, B, head, 17000, len(q_arr), _ptr(q_arr), _ptr(row_quad), _ptr(order), _ptr(q), _ptr(h_curv)
        )
        assert np.array_equal(q, q0[order])
        w = w.reshape(-1, C)[order[N:] - N].reshape(R, B, C).copy()
    else:
        # Multi-batch sector-local shuffle (17,000 swaps optimizing total Delta_k mismatch across all locked k!)
        n_q_arr = np.zeros(15, dtype=np.int32)
        q_offs = np.zeros(15, dtype=np.int32)
        q_chunks = []
        row_q_all = np.full((15, A), -1, dtype=np.int32)
        off_q = 0
        for k in locked_batches:
            info_k = analyze_map(*batch_maps[k], A, low_bits=4, n_onebody=N)
            qa = np.ascontiguousarray(info_k["quads"], dtype=np.int32)
            n_q_arr[k] = len(qa)
            q_offs[k] = off_q
            q_chunks.append(qa.reshape(-1))
            for qi, row4 in enumerate(qa):
                row_q_all[k, row4] = qi
            off_q += len(qa)
        q_flat = np.ascontiguousarray(np.concatenate(q_chunks), dtype=np.int32)
        row_q_all = np.ascontiguousarray(row_q_all, dtype=np.int32)
        # First greedily place highest-curvature rows into slots that are FREE across the most locked batches!
        free_score = np.sum(row_q_all[locked_batches] < 0, axis=0)
        for a_s, c_s in [(0, N)] + [(s, s + B) for s in range(N, A, B)]:
            z_idx = np.arange(a_s, c_s)
            ids = z_idx[np.argsort(-np.sum(np.sqrt(h_curv[a_s:c_s, head:]), axis=1))]
            slots = z_idx[np.argsort(-free_score[a_s:c_s], kind="stable")]
            order[slots] = ids
        q = np.ascontiguousarray(q[order], dtype=np.uint8)
        h_curv = np.ascontiguousarray(h_curv[order], dtype=np.float64)
        LIB.swap_rows_multi(
            A, B, k_start, 17000, _ptr(n_q_arr), _ptr(q_offs), _ptr(q_flat),
            _ptr(row_q_all), _ptr(order), _ptr(q), _ptr(h_curv)
        )
        assert np.array_equal(q, q0[order])
        w = w.reshape(-1, C)[order[N:] - N].reshape(R, B, C).copy()

    n_banks_arr, bank_offsets, bank_rows_flat, infos = pack_banks_for_c(batch_maps, A)

    # Phase 1: Joint smooth Delta-parity + physical M.npy gradient relaxation
    x_tgt = smooth_delta_relax(
        q, edges, w, h_curv, locked_batches, infos,
        steps=(3 if k_locks >= 12 else 2),
        use_physical_grad=True,
    )

    # Phase 2: Exact discrete projection onto L12(M_k) [and M16 if requested]
    h_proj = h_curv.copy()
    if freeze_1b:
        h_proj[:N] = 1e6 * np.maximum(h_proj[:N], 1e-6)
        x_tgt[:N] = signed6(q[:N])

    p = q.copy()
    if is_shared:
        bm0 = np.ascontiguousarray(infos[locked_batches[0]]["bank_map"], dtype=np.int32)
        LIB.project_shared_M(
            A, bm0.shape[0], _ptr(bm0), head, int(k_locks == 15), int(m16),
            _ptr(np.ascontiguousarray(x_tgt)), _ptr(np.ascontiguousarray(h_proj)), _ptr(p)
        )
    else:
        # Sequential forward projection using exact single-batch DP, followed immediately
        # by zero-cascade bidirectional Delta-space quad sweeps to remove any cascade error!
        for k in locked_batches:
            bm_k = np.ascontiguousarray(infos[k]["bank_map"], dtype=np.int32)
            qp = np.ascontiguousarray(p[:, 5 * (k - 1) : 5 * k], dtype=np.uint8) if k > 0 else None
            tk = np.ascontiguousarray(x_tgt[:, 5 * k : 5 * (k + 1)], dtype=np.float64)
            hk = np.ascontiguousarray(h_proj[:, 5 * k : 5 * (k + 1)], dtype=np.float64)
            out_k = np.ascontiguousarray(p[:, 5 * k : 5 * (k + 1)], dtype=np.uint8)
            LIB.project_single_batch(
                A, bm_k.shape[0], _ptr(bm_k), _ptr(qp), _ptr(tk), _ptr(hk), int(m16), _ptr(out_k)
            )
            p[:, 5 * k : 5 * (k + 1)] = out_k

        # Zero-cascade bidirectional Delta sweeps against initial target x_tgt!
        frz = np.zeros(A, dtype=np.uint8)
        if freeze_1b:
            frz[:N] = 1
        p = np.ascontiguousarray(p, dtype=np.uint8)
        t_c = np.ascontiguousarray(x_tgt, dtype=np.float64)
        h_c = np.ascontiguousarray(h_proj, dtype=np.float64)
        for sw in range(3):
            LIB.delta_quad_sweep(
                A, k_start, _ptr(n_banks_arr), _ptr(bank_offsets), _ptr(bank_rows_flat),
                _ptr(t_c), _ptr(h_c), _ptr(frz if freeze_1b else None), int(m16), sw % 2, _ptr(p)
            )

    # Audit exact feasibility immediately after projection!
    aud0 = audit_gl11_l12(p, locked_batches, batch_maps, m16_check=bool(m16))
    u_init = decode_words(p[N:], edges).reshape(R, B, N)
    w = cov_psd_sweeps(u_init, w, sweeps=8)
    e2_proj = err_e2_mha(build_Y(u_init, w))

    # Phase 3: Exact-manifold discrete lifting rounds with full physical M.npy gradients,
    # zero-cascade Delta-quad DP sweeps (and shared-M joint DP when is_shared), exact acceptance!
    cur = p.copy()
    best_val, g_cur, h_cur = tangent_words(cur[N:], edges, w)
    curve = [round(2000.0 * math.sqrt(best_val), 4)]
    scale = 0.83
    frz = np.zeros(A, dtype=np.uint8)
    if freeze_1b or (regime == "baseline_114"):
        frz[: (80 if regime == "baseline_114" else N)] = 1

    for rnd in range(n_lift_rounds):
        old_s = signed6(cur)
        a_tgt = np.clip(old_s[N:] - scale * np.clip(g_cur / h_cur, -4.0, 4.0), -32.0, 31.0)
        t_full = old_s.copy()
        t_full[N:] = a_tgt
        h_full = np.full_like(old_s, 1e-3)
        h_full[N:] = h_cur
        if freeze_1b:
            h_full[:N] = 1e6

        prop = cur.copy()
        # Unlocked prefix (< head): greedy best single-column move per row (exact #114 lift)
        prefix_cols = 5 * max(0, k_start - 1) if k_start > 0 else 0
        if prefix_cols > 0:
            dq = np.rint(a_tgt[:, :prefix_cols]) - old_s[N:, :prefix_cols]
            gain = -(g_cur[:, :prefix_cols] * dq + 0.5 * h_cur[:, :prefix_cols] * (dq ** 2))
            bcol = np.argmax(gain, axis=1)
            r_idx = np.arange(A - N)
            pos = gain[r_idx, bcol] > 0.0
            prop[N + r_idx[pos], bcol[pos]] = (np.rint(a_tgt[r_idx[pos], bcol[pos]]).astype(np.int64) % 128).astype(np.uint8)

        # Locked suffix: try shared-M joint projection (if is_shared) OR zero-cascade Delta sweep!
        cand_list = []
        t_c = np.ascontiguousarray(t_full, dtype=np.float64)
        h_c = np.ascontiguousarray(h_full, dtype=np.float64)
        if not is_shared:
            # Zero-cascade bidirectional Delta-quad sweep
            p_delta = np.ascontiguousarray(prop.copy(), dtype=np.uint8)
            LIB.delta_quad_sweep(
                A, k_start, _ptr(n_banks_arr), _ptr(bank_offsets), _ptr(bank_rows_flat),
                _ptr(t_c), _ptr(h_c), _ptr(frz), int(m16), 0, _ptr(p_delta)
            )
            LIB.delta_quad_sweep(
                A, k_start, _ptr(n_banks_arr), _ptr(bank_offsets), _ptr(bank_rows_flat),
                _ptr(t_c), _ptr(h_c), _ptr(frz), int(m16), 1, _ptr(p_delta)
            )
            cand_list.append(p_delta)

        # Candidate 2 (if shared-M): exact #114 unit-level acceptance on project_shared_M
        if is_shared:
            bm0 = np.ascontiguousarray(infos[locked_batches[0]]["bank_map"], dtype=np.int32)
            p_sh = np.ascontiguousarray(cur.copy(), dtype=np.uint8)
            LIB.project_shared_M(
                A, bm0.shape[0], _ptr(bm0), head, int(k_locks == 15), int(m16),
                _ptr(t_c), _ptr(h_c), _ptr(p_sh)
            )
            if regime == "baseline_114":
                p_sh[:80] = cur[:80]
            elif freeze_1b:
                # For shared_cross with freeze_1b, keep only rows < N frozen? Wait: changing 2b rows
                # in a quad with a 1b row requires keeping 1b fixed -> already handled by h_full[:N]=1e6!
                pass
            # Merge best quads/banks where p_sh beats prop on quadratic model
            ch = (signed6(p_sh) - old_s)[N:]
            gain2 = -np.sum(g_cur * ch + 0.5 * h_cur * (ch ** 2), axis=1)
            # Group by bank (if m16) or quad (if not m16)
            unit = np.arange(A, dtype=np.int64)
            if m16:
                for hb in range(bm0.shape[0]):
                    valid = bm0[hb][bm0[hb] >= 0]
                    if len(valid):
                        unit[valid] = valid[0]
            else:
                for q4 in infos[locked_batches[0]]["quads"]:
                    unit[q4] = q4[0]
            # Only apply on units that do NOT touch frozen rows when baseline_114
            u2 = unit[N:]
            # Remap u2 to contiguous 0..nu-1
            _, u_inv = np.unique(u2, return_inverse=True)
            g_unit = np.bincount(u_inv, weights=gain2)[u_inv]
            # For shared_cross with freeze_1b, check if p_sh changed any 1b row
            p_merge = prop.copy()
            if not (freeze_1b and np.any(p_sh[:N] != cur[:N])):
                # Also ensure unit does not cross <N boundary unless both agree
                u_all = unit
                ok_row = g_unit > 0.0
                if np.any(ok_row):
                    # Apply full unit (including any <N member only if not frozen)
                    chosen_units = set(u_all[N:][ok_row].tolist())
                    mask_u = np.isin(u_all, list(chosen_units))
                    if not (freeze_1b and np.any(mask_u[:N])):
                        p_merge[mask_u] = p_sh[mask_u]
                        cand_list.append(p_merge)

        # Evaluate exact FP64 molecular objective on candidates; accept strict improvement!
        accepted = False
        best_cand = None
        best_cand_val = best_val
        for cand in cand_list:
            # Verify feasibility BEFORE accepting!
            val_c = err_e2_mha(build_Y(decode_words(cand[N:], edges).reshape(R, B, N), w))
            val_obj = (val_c / 2000.0) ** 2
            if val_obj < best_cand_val:
                best_cand_val = val_obj
                best_cand = cand
        if best_cand is not None:
            audit_gl11_l12(best_cand, locked_batches, batch_maps, m16_check=bool(m16))
            cur = best_cand
            accepted = True
            if n_lift_rounds > 4 and rnd == 2:
                w = cov_psd_sweeps(decode_words(cur[N:], edges).reshape(R, B, N), w, sweeps=4)
            best_val, g_cur, h_cur = tangent_words(cur[N:], edges, w)
        else:
            scale *= 0.45
        curve.append(round(2000.0 * math.sqrt(best_val), 4))

    # Final exact W refit (sweeps=6, matching #114), offset fit, audit, and metrics!
    u_fin = decode_words(cur[N:], edges).reshape(R, B, N)
    w = cov_psd_sweeps(u_fin, w, sweeps=6)
    aud_fin = audit_gl11_l12(cur, locked_batches, batch_maps, m16_check=bool(m16))
    met, o_fin = eval_table(cur, edges, w)

    # Check if e2 < 22 mHa -> run official RAW FCIDUMP replay!
    raw_fcidump = None
    if met["e2_mha"] < 22.0 and met["e1_mha"] < 25.0:
        raw_fcidump = verify_raw_fcidump_words(cur, edges, w, o_fin)

    h_eff_list = [aud_fin["h_effs"][k] for k in locked_batches]
    ranks_list = [aud_fin["ranks"][k] for k in locked_batches]
    rec = dict(
        shape=shape_tag,
        A=A,
        regime=regime,
        k_locks=k_locks,
        m16=bool(m16),
        freeze_1b=bool(freeze_1b),
        H_eff_min=min(h_eff_list),
        H_eff_max=max(h_eff_list),
        max_mixed_rank=max(ranks_list),
        e2_after_proj_mha=round(e2_proj, 6),
        e1_mha=round(met["e1_mha"], 6),
        e2_mha=round(met["e2_mha"], 6),
        lambda_eff=round(met["lambda_eff"], 6) if met["lambda_eff"] is not None else None,
        curve=curve,
        raw_fcidump=raw_fcidump,
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
        cx_x_gates=[len(synthesize_affine_ops(*batch_maps[k])) for k in locked_batches],
    )
    print(json.dumps(rec), flush=True)
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")

    # Save best state if promising (e2 < 30 mHa or k=15) for potential compiler/verification follow-up
    if met["e2_mha"] < 30.0 or k_locks in (4, 8, 15):
        tag = f"state_{shape_tag}_{regime}_k{k_locks}_m{16 if m16 else 30}{'_f1b' if freeze_1b else ''}.npz"
        save_dict = dict(
            angle_words=cur,
            tree_edges=edges,
            W=w,
            H2_I=o_fin + w.sum(axis=1),
            order=order,
            locked_batches=np.array(locked_batches, dtype=np.int32),
            M_mats=np.stack([batch_maps[k][0] for k in locked_batches], axis=0),
            c_vecs=np.array([batch_maps[k][1] for k in locked_batches], dtype=np.int32),
        )
        np.savez(WORK_DIR / "states" / tag, **save_dict)
    gc.collect()
    return rec


def main():
    (WORK_DIR / "states").mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full_15", "full_24", "m16"], default="pilot")
    args = ap.parse_args()

    if args.mode == "pilot":
        log_p = WORK_DIR / "track1_pilot.jsonl"
        if log_p.exists():
            log_p.unlink()
        for k in (4, 8, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("block_tri", False),
                ("shared_cross", True),
                ("ortho_2axis", False),
                ("ortho_2cross", True),
                ("perbatch_gl11", True),
            ]:
                run_case("15_95_29", reg, k, m16=0, freeze_1b=f1b, n_lift_rounds=5, log_path=log_p)

    elif args.mode == "full_15":
        log_p = WORK_DIR / "track1_15_95_29.jsonl"
        for k in (2, 4, 8, 12, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("block_tri", False),
                ("shared_cross", False),
                ("shared_cross", True),
                ("ortho_2axis", False),
                ("ortho_2cross", True),
                ("perbatch_gl11", True),
            ]:
                run_case("15_95_29", reg, k, m16=0, freeze_1b=f1b, n_lift_rounds=6, log_path=log_p)

    elif args.mode == "full_24":
        log_p = WORK_DIR / "track1_24_63_24.jsonl"
        for k in (2, 4, 8, 12, 15):
            for reg, f1b in [
                ("baseline_114", False),
                ("block_tri", False),
                ("shared_cross", True),
                ("ortho_2axis", False),
                ("ortho_2cross", True),
                ("perbatch_gl11", True),
            ]:
                run_case("24_63_24_7b", reg, k, m16=0, freeze_1b=f1b, n_lift_rounds=6, log_path=log_p)

    elif args.mode == "m16":
        log_p = WORK_DIR / "track1_m16.jsonl"
        for shape in ("15_95_29", "24_63_24_7b"):
            for k in (2, 8, 15):
                for reg, f1b in [
                    ("baseline_114", False),
                    ("shared_cross", True),
                    ("ortho_2cross", True),
                ]:
                    run_case(shape, reg, k, m16=1, freeze_1b=f1b, n_lift_rounds=5, log_path=log_p)


if __name__ == "__main__":
    main()
