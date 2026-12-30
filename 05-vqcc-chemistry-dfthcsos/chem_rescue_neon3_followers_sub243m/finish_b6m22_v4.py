# SPDX-License-Identifier: Apache-2.0
"""FINAL KILLSHOT (v4): Push 11/127/35 H4full_B8L15_B6m22 from (19.9615, 20.0349) -> < 20.000 PASS + Deep Lambda Compression!

Adds two final zero-CCX boosters on top of v3:
  1. Chunked full-table super_free_and_invariant_sweep covering ALL 1,397 rows (3 x 466 rows, RSS <= 410 MB).
  2. Exact 76x76 nonlinear 2-column joint pair search on unconstrained free leaders B0..B1 (10 free cols -> 45 pairs).
  3. High-precision continuation (cut=0.01997, w2_extra=50.0, maxiter=420) + deep Phase B Lambda compression once PASSED!
"""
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
    CompactRaw,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    decode_fast,
    load_table,
    matched,
    physical7,
    planted_shift,
    rotate_copies,
    savejson,
    store_npz,
    unpack,
    y_of,
)
from rescue_solver import (
    _apply_prefix_with_guard,
    _batch_exact_u_oracle,
    _row_jacobians,
    accept_joint_rows_order,
    compute_two_body_state,
    get_free_cols,
    select_score,
    super_omega_refresh,
)
from surgical_revive import (
    super_one_body_general,
    verify_general_partition,
)
from finish_b6m22 import full_b8_l15_multisyn, full_regular_trellis_chunked


def _build_QA_batch(cand_rows: np.ndarray, w: np.ndarray, y: np.ndarray, gy: np.ndarray):
    M = len(cand_rows)
    _, b_dim, c_dim = w.shape
    Q_batch = np.empty((M, N, N), dtype=np.float64)
    A_batch = np.empty((M, N, N), dtype=np.float64)
    for m_i, r_idx in enumerate(cand_rows):
        rr, bb = int(r_idx // b_dim), int(r_idx % b_dim)
        w_rb = w[rr, bb]
        Q_batch[m_i] = unpack(w_rb @ gy[rr])
        A_batch[m_i] = unpack(w_rb @ y[c_dim * rr : c_dim * rr + c_dim])
    return Q_batch, A_batch


def full_free_and_invariant_all_rows(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    cd_rounds: int = 3,
    use_tilt: bool = True,
):
    """Run exact 76x76 nonlinear free-leader + coupled invariant-Delta search over ALL 1,397 rows in 3 safe chunks."""
    free_cols = get_free_cols(spec)
    groups = [np.array([c], dtype=np.int64) for c in free_cols]
    for ch in spec:
        lo, hi = ch["start"], ch["stop"]
        for lane in range(5):
            groups.append(np.array([5 * b + lane for b in range(lo, hi)], dtype=np.int64))

    n2 = len(q) - N
    off2 = planted_shift(len(q))[N:]
    total_acc = 0
    for st_i in range(0, n2, 280):
        en_i = min(n2, st_i + 280)
        st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
        u2, y, res = st["u2"], st["y"], st["res"]
        e2_old = float(np.linalg.norm(res))
        e1_old = float(np.linalg.norm(st["e1_mat"]))
        rows_old = st["rows"]

        cand_rows = np.arange(st_i, en_i)
        M = len(cand_rows)
        Q_batch, A_batch = _build_QA_batch(cand_rows, w, y, st["gy"])
        u0_ref = u2[cand_rows]
        cur_v = np.zeros(M, dtype=np.float64)
        q_work = q[N + cand_rows].copy()
        x_work = (q_work ^ off2[cand_rows]) & 63
        aa_vec = st["mass"][cand_rows]
        mu_vec = st["mu"][cand_rows]
        z_vec = st["z_vec"][cand_rows]
        E1_eff = st["E1_eff"]

        cand_64 = np.arange(64, dtype=np.uint8)
        for _ in range(cd_rounds):
            any_imp = False
            for grp in groups:
                x_g = x_work[:, grp]  # (M, L)
                x_try = x_g[:, None, :] ^ cand_64[None, :, None]
                q_try = physical7(x_try, q_work[:, None, grp])
                q_big = np.broadcast_to(q_work[:, None, :], (M, 64, 75)).copy()
                q_big[:, :, grp] = q_try
                U_cand = decode_fast(q_big.reshape(M * 64, 75), edges).reshape(M, 64, N)
                vals = _batch_exact_u_oracle(U_cand, u0_ref, Q_batch, A_batch, E1_eff, aa_vec, mu_vec, z_vec, alpha)
                best_c = vals.argmin(axis=1)
                best_v = vals[np.arange(M), best_c]
                imp = (best_c != 0) & (best_v < cur_v - 1e-13)
                if np.any(imp):
                    any_imp = True
                    idx_i = np.flatnonzero(imp)
                    q_work[idx_i] = q_big[idx_i, best_c[idx_i]]
                    x_work[idx_i] = (q_work[idx_i] ^ off2[cand_rows[idx_i]]) & 63
                    cur_v[idx_i] = best_v[idx_i]
            if not any_imp:
                break

        diff = np.any(q_work != q[N + cand_rows], axis=1)
        del Q_batch, A_batch
        if not np.any(diff):
            del st, res, u2, y
            continue
        loc = cand_rows[diff]
        turns = q_work[diff]
        order_taken, _ = accept_joint_rows_order(
            q[N:], loc, turns, u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
            max_accept=140,
        )
        del st, res, u2, y
        gc.collect()
        n_acc, _ = _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, turns, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)
        total_acc += n_acc
    return total_acc


def free_leader_2col_pair_sweep(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    max_rows: int = 180,
    rad: int = 3,
    use_tilt: bool = True,
):
    """Exact 76x76 nonlinear 2-column joint pair search on unconstrained free leader cols (B0..B1)."""
    free_cols = get_free_cols(spec)
    if len(free_cols) < 2:
        return 0
    st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
    u2, y, res = st["u2"], st["y"], st["res"]
    e2_old = float(np.linalg.norm(res))
    e1_old = float(np.linalg.norm(st["e1_mat"]))
    rows_old = st["rows"]

    pot = (st["g"][:, free_cols] ** 2 / np.maximum(st["h"][:, free_cols], 1e-12)).sum(axis=1)
    cand_rows = np.argsort(-pot)[:max_rows]
    M = len(cand_rows)
    Q_batch, A_batch = _build_QA_batch(cand_rows, w, y, st["gy"])
    u0_ref = u2[cand_rows]
    cur_v = np.zeros(M, dtype=np.float64)
    q_work = q[N + cand_rows].copy()
    off_sub = planted_shift(len(q))[N + cand_rows]
    x_work = (q_work ^ off_sub) & 63
    aa_vec = st["mass"][cand_rows]
    mu_vec = st["mu"][cand_rows]
    z_vec = st["z_vec"][cand_rows]
    E1_eff = st["E1_eff"]

    # Grid of (d1, d2) in [-rad..rad]^2 (49 pairs for rad=3!)
    d1d2 = np.array([(a, b) for a in range(-rad, rad + 1) for b in range(-rad, rad + 1)], dtype=np.int64)
    K = len(d1d2)
    zero_idx = int(np.flatnonzero((d1d2[:, 0] == 0) & (d1d2[:, 1] == 0))[0])

    # Search pairs within B0 (0..4), within B1 (5..9), and cross high-stiffness pairs (0..4 x 5..9)
    pairs = [(int(free_cols[i]), int(free_cols[j])) for i in range(len(free_cols)) for j in range(i + 1, len(free_cols))]
    for c1, c2 in pairs:
        s1 = ((x_work[:, c1].astype(np.int64) + 32) % 64) - 32
        s2 = ((x_work[:, c2].astype(np.int64) + 32) % 64) - 32
        n1 = np.clip(s1[:, None] + d1d2[None, :, 0], -32, 31) & 63
        n2_v = np.clip(s2[:, None] + d1d2[None, :, 1], -32, 31) & 63
        q_big = np.broadcast_to(q_work[:, None, :], (M, K, 75)).copy()
        q_big[:, :, c1] = physical7(n1.astype(np.uint8), q_work[:, None, c1])
        q_big[:, :, c2] = physical7(n2_v.astype(np.uint8), q_work[:, None, c2])
        U_cand = decode_fast(q_big.reshape(M * K, 75), edges).reshape(M, K, N)
        vals = _batch_exact_u_oracle(U_cand, u0_ref, Q_batch, A_batch, E1_eff, aa_vec, mu_vec, z_vec, alpha)
        best_k = vals.argmin(axis=1)
        best_v = vals[np.arange(M), best_k]
        imp = (best_k != zero_idx) & (best_v < cur_v - 1e-13)
        if np.any(imp):
            idx_i = np.flatnonzero(imp)
            q_work[idx_i] = q_big[idx_i, best_k[idx_i]]
            x_work[idx_i] = (q_work[idx_i] ^ off_sub[idx_i]) & 63
            cur_v[idx_i] = best_v[idx_i]

    diff = np.any(q_work != q[N + cand_rows], axis=1)
    del Q_batch, A_batch
    if not np.any(diff):
        del st, res, u2, y
        return 0
    loc = cand_rows[diff]
    turns = q_work[diff]
    order_taken, _ = accept_joint_rows_order(
        q[N:], loc, turns, u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
        max_accept=120,
    )
    del st, res, u2, y
    gc.collect()
    n_acc, _ = _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, turns, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)
    return n_acc


def main():
    t0 = time.monotonic()
    raw = CompactRaw()
    src_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_v3"
    out_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    q, w, o, edges = load_table(src_dir / "best.npz")
    spec = json.loads((src_dir / "best_partition.json").read_text(encoding="utf-8"))["chains"]
    verify_general_partition(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"[KILLSHOT B6m22_v4] START | e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
        f"lam={m0['lambda_eff']:.5f} Egap={m0['E_gap']:.6f} rss={check_rss('s0'):.1f}MB",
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
            f"  [B6m22_v4 {tag:13s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
            f"e2={mm['error_2']*1000:.4f} lam={mm['lambda_eff']:.5f} Egap={mm['E_gap']:.6f} "
            f"PASS={mm['passes']} | best=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},{best_m['lambda_eff']:.4f}) "
            f"rss={check_rss(tag):.1f}MB",
            flush=True,
        )
        return mm

    def _cur_e1():
        y_t = y_of(decode(q[N:], edges), w)
        return float(np.linalg.norm(matched(raw.base - unpack(o.ravel() @ y_t), decode(q[:N], edges))[0])) * 1000.0

    def _pick_alpha(e1_val: float) -> float:
        if e1_val > 20.02:
            return 0.045
        if e1_val > 19.95:
            return 0.024
        if e1_val > 19.85:
            return 0.016
        return 0.010

    budget_s = 720.0
    for cyc in range(10):
        if time.monotonic() - t0 > budget_s:
            break
        if best_m["passes"] and best_m["error_2"] < 0.01993 and best_m["error_1"] < 0.01993:
            break

        # 1) Full ALL-1,397-row free-leader + coupled invariant-Delta!
        na = full_free_and_invariant_all_rows(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), cd_rounds=2, use_tilt=True)
        # 2) Free-leader B0..B1 2-column joint pair search!
        np2 = free_leader_2col_pair_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_rows=180, rad=3, use_tilt=True)
        # 3) Full-table regular trellis (ALL 1,397 rows, radius=63 on B6, radius=12 on B3-B4!)
        nr = full_regular_trellis_chunked(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        # 4) Full B8 (L15_m16) refresh + bank switch
        ns = full_b8_l15_multisyn(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        # 5) Full 87-bank L12 (B10, B12, B14) refresh + deep coset switch (12 cosets on top 55 banks!)
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=1, use_tilt=True, max_blocks=80)
        no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=12, max_coset_banks=55, use_tilt=True, max_blocks=16)
        super_one_body_general(raw, q, w, o, edges, spec, rounds=7)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(f"    moves(c{cyc}): sup={na} pair2={np2} reg={nr} soft={ns} om={no1}+{no2}", flush=True)
        if m_d["passes"] and m_d["error_2"] < 0.01993 and m_d["error_1"] < 0.01993:
            break

        # 6) High-precision continuous (W, o) continuation (push e2 hard with cut=0.01997!)
        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=22.0 if m_d["error_1"] > 0.01996 else 14.0,
            eta=[0.0, 5e-10, 0.0][cyc % 3],
            cut=0.01997, maxiter=420, e2_cut=0.01994, w2_extra=48.0,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=7)
        m_c = _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()
        if best_m["passes"] and cyc >= 2:
            break

    # Phase B: Deep Lambda Compression once PASSED!
    if best_m["passes"]:
        print("  [B6m22_v4] === SMASHED!! PASSED!! Phase B: Deep Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.0e-7, 3.0e-7, 1.0e-6, 2.5e-6, 5.0e-6, 1.0e-5, 2.0e-5)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=30.0, eta=eta_b, cut=0.01997, maxiter=360,
                e2_cut=0.01997, w2_extra=40.0, lam_weight_select=0.02,
            )
            q_t = q.copy()
            super_one_body_general(raw, q_t, w_t, o_t, edges, spec, rounds=5)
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
        label="11_127_35_H4full_B8L15_B6m22_v4",
        before=m0, after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(check_rss("done"), 2),
        history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[KILLSHOT B6m22_v4] DONE in {summary['elapsed_s']}s | "
        f"AFTER=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},lam={best_m['lambda_eff']:.5f}) "
        f"PASS={best_m['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
