# SPDX-License-Identifier: Apache-2.0
"""FINAL SMASH (qswap_v2): Push 11/127/35 H4full_B8L15_B6m22 from (19.9701, 20.0139) -> PASS < 20.000 mHa
+ Interleaved Phase B Deep Lambda Compression (47.09 -> ~46.94 -> ~255.10M, BEATING #148 255.45M!!).

Adds one-body quad permutations on banks 0..3 (rows 0..63) + continues two-body quad_perm_trellis_sweep
(all 3! x (4!)^3 L12-preserving permutations per bank) + full-table trellis/L15/L12/free-leader sweeps +
interleaved Phase B lambda compression (rising eta + discrete headroom recovery + copy_scale_opt).
"""
from __future__ import annotations

import copy
import gc
import itertools
import json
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
    HERE,
    N,
    STEP,
    CompactRaw,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    decode_fast,
    load_table,
    matched,
    planted_shift,
    project_regular,
    savejson,
    store_npz,
    unpack,
    y_of,
)
from rescue_solver import (
    select_score,
    super_free_and_invariant_sweep,
    super_omega_refresh,
)
from surgical_revive import (
    super_one_body_general,
    verify_general_partition,
)
from finish_b6m22 import full_b8_l15_multisyn, full_regular_trellis_chunked
from quad_swap_smash import QUADS, quad_perm_trellis_sweep


def one_body_quad_perm_sweep(raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray, spec: list[dict]):
    """Exact L12-preserving intra-bank quad permutations on one-body banks 0..3 (rows 0..63) + trellis re-projection!"""
    reg_chains = [ch for ch in spec if isinstance(ch["mode"], int)]
    if not reg_chains:
        return 0
    y = y_of(decode(q[N:], edges), w)
    H = raw.base - unpack(o.ravel() @ y)
    ev, V = np.linalg.eigh(H)
    q1 = q[:N].copy()
    off1 = planted_shift(len(q))[:N]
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
    h1 = np.maximum(0.5 * (amp1 * vals[:, None]) ** 2, 1e-12)
    swaps = 0

    for hb in range(4):
        base_a = hb * 16
        for q4 in QUADS:
            slots = np.array([base_a + l_i for l_i in q4], dtype=np.int64)
            # Test all 4! = 24 permutations (with exact trellis re-projection on reg_chains!)
            best_c = cost
            best_q4 = None
            best_rows = None
            # Precompute projected q for each (src, dst) pair
            proj_q = [[None] * 4 for _ in range(4)]
            for dst_i in range(4):
                dst_a = int(slots[dst_i])
                src_qs = q1[slots].copy()
                for ch in reg_chains:
                    lo, hi = ch["start"], ch["stop"]
                    s = slice(5 * lo, 5 * hi)
                    T_dst = np.broadcast_to(np.array(ch["tags"][dst_a], dtype=np.uint16)[None, :], (4, len(ch["tags"][dst_a]))).copy()
                    rad = 63 if T_dst.shape[1] == 1 else 10
                    sol_x = project_regular(src_qs[:, s] ^ off1[slots, s], g1[slots, s], h1[slots, s] * 1.005, ch, T_dst, -1.0, radius=rad)
                    src_qs[:, s] = sol_x ^ off1[slots, s]
                for src_i in range(4):
                    proj_q[src_i][dst_i] = src_qs[src_i]

            for perm in itertools.permutations((0, 1, 2, 3)):
                if perm == (0, 1, 2, 3):
                    continue
                cand_q4 = np.array([proj_q[perm[d]][d] for d in range(4)], dtype=np.uint8)
                rt_try = rows.copy()
                rt_try[slots] = decode_fast(cand_q4, edges)
                _, _, c_t = _eval(rt_try)
                if c_t < best_c - 1e-13:
                    best_c = c_t
                    best_q4 = cand_q4
                    best_rows = rt_try
            if best_q4 is not None:
                q1[slots] = best_q4
                rows = best_rows
                err, vals, cost = _eval(rows)
                swaps += 1
    if swaps > 0:
        q[:N] = q1
        verify_general_partition(q, spec)
    return swaps


def main():
    t0 = time.monotonic()
    raw = CompactRaw()
    src_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_qswap"
    out_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_qswap_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    q, w, o, edges = load_table(src_dir / "best.npz")
    spec = json.loads((src_dir / "best_partition.json").read_text(encoding="utf-8"))["chains"]
    verify_general_partition(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"\n[QSWAP-V2 SMASH] START | e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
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
            f"  [QSWAP-V2 {tag:12s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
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
            return 0.018
        return 0.012

    # Immediate one-body quad swap warm-up!
    n1q = one_body_quad_perm_sweep(raw, q, w, o, edges, spec)
    super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
    _record(f"one_q{n1q}", q, w, o, spec)

    post_pass_cycs = 0
    budget_s = 680.0
    for cyc in range(10):
        if time.monotonic() - t0 > budget_s:
            break
        if best_m["passes"]:
            post_pass_cycs += 1
            if (best_m["error_2"] < 0.01993 and best_m["error_1"] < 0.01993) or post_pass_cycs >= 3:
                break

        nq = quad_perm_trellis_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        nr = full_regular_trellis_chunked(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        ns = full_b8_l15_multisyn(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=1, use_tilt=True, max_blocks=80)
        no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=10, max_coset_banks=45, use_tilt=True, max_blocks=16)
        na, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_rows=480, cd_rounds=2, use_tilt=True, max_accept=160)
        n1q = one_body_quad_perm_sweep(raw, q, w, o, edges, spec)
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(f"    moves(c{cyc}): q2={nq} q1={n1q} reg={nr} soft={ns} om={no1}+{no2} sup={na}", flush=True)

        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=22.0 if m_d["error_1"] > 0.01996 else 14.0,
            eta=[0.0, 5e-10, 0.0][cyc % 3],
            cut=0.01996, maxiter=400, e2_cut=0.01992, w2_extra=45.0,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()

    # Phase B: INTERLEAVED Deep Lambda Compression once PASSED!
    if best_m["passes"]:
        print("  [QSWAP-V2] === SMASHED!! PASSED!! Phase B: Interleaved Deep Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.5e-7, 4.0e-7, 1.0e-6, 2.5e-6, 5.0e-6, 1.0e-5, 2.0e-5)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=32.0, eta=eta_b, cut=0.01997, maxiter=360,
                e2_cut=0.01997, w2_extra=42.0, lam_weight_select=0.025,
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
                # Quick discrete headroom recovery at the lower lambda!
                if b_i in (1, 3, 5):
                    full_b8_l15_multisyn(raw, q, w, o, edges, spec, alpha=0.020, use_tilt=True)
                    super_omega_refresh(raw, q, w, o, edges, spec, alpha=0.020, n_coset_options=1, use_tilt=True, max_blocks=50)
                    super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=0.020, max_rows=360, cd_rounds=2, use_tilt=True, max_accept=120)
                    super_one_body_general(raw, q, w, o, edges, spec, rounds=5)
                    _record(f"lam_rec{b_i}", q, w, o, spec)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        w_sc, o_sc, _ = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
        _record("copies_scale", q, w_sc, o_sc, spec)

    verify_general_partition(best_q, best_spec)
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))
    summary = dict(
        label="11_127_35_H4full_B8L15_B6m22_qswap_v2",
        before=m0, after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2), peak_rss_mb=round(check_rss("done"), 2), history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[QSWAP-V2 SMASH] DONE in {summary['elapsed_s']}s | "
        f"AFTER=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},lam={best_m['lambda_eff']:.5f},Egap={best_m['E_gap']:.6f}) "
        f"PASS={best_m['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
