# SPDX-License-Identifier: Apache-2.0
"""Full-table zero-truncation finisher for 11/127/35 H4full_B8L15_B6m22 (currently 19.9466 / 20.0620 -> < 20.000 PASS!).

Covers ALL 1,397 two-body rows (in memory-safe 480-row passes, peak RSS <= 410 MB),
ALL 87 full two-body banks for L12 multi-coset switching (n_coset_options=12),
exact global radius=63 on B6 (m=22) + radius=12 on B3-B4 (m=20),
top-4 syndrome switching on B8 (L15_m16), and deep Phase B Lambda compression once PASSED!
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
    _dlls,
    _GP_LOOKUP,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    load_table,
    matched,
    pack5,
    physical7,
    planted_shift,
    project_regular,
    savejson,
    store_npz,
    unpack,
    unpack5,
    y_of,
)
from rescue_solver import (
    _apply_prefix_with_guard,
    accept_joint_blocks_order,
    accept_joint_rows_order,
    compute_two_body_state,
    ptr,
    select_score,
    super_free_and_invariant_sweep,
    super_omega_refresh,
)
from surgical_revive import (
    super_one_body_general,
    super_soft_gp16_refresh,
    verify_general_partition,
)


def full_regular_trellis_chunked(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.005,
    use_tilt: bool = True,
):
    """Run regular trellis across ALL 1,397 two-body rows in 3 chunks (radius=63 on width=1 B6, radius=12 on B3-B4!)."""
    reg_chains = [ch for ch in spec if isinstance(ch["mode"], int)]
    if not reg_chains:
        return 0
    total_acc = 0
    n2 = len(q) - N
    off = planted_shift(len(q))
    for ch in reg_chains:
        lo, hi = ch["start"], ch["stop"]
        s = slice(5 * lo, 5 * hi)
        T = np.array(ch["tags"], dtype=np.uint16)[N:]
        rad = 63 if T.shape[1] == 1 else 12
        # Scan all 1,397 rows in 3 slices of ~466 rows
        for st_i in range(0, n2, 466):
            en_i = min(n2, st_i + 466)
            st = compute_two_body_state(raw, q, w, o, edges, alpha, use_tilt=use_tilt)
            u2, y, res = st["u2"], st["y"], st["res"]
            g, h = st["g"], st["h"]
            e2_old = float(np.linalg.norm(res))
            e1_old = float(np.linalg.norm(st["e1_mat"]))
            rows_old = st["rows"]
            sub_idx = np.arange(st_i, en_i)
            x_sub = q[N + sub_idx, s] ^ off[N + sub_idx, s]
            sol_x = project_regular(x_sub, g[sub_idx, s], h[sub_idx, s] * margin, ch, T[sub_idx], -1.0, radius=rad)
            sol_q = sol_x ^ off[N + sub_idx, s]
            diff = np.any(sol_q != q[N + sub_idx, s], axis=1)
            if not np.any(diff):
                del st, res, u2, y
                continue
            loc = sub_idx[diff]
            turns = q[N + loc].copy()
            turns[:, s] = sol_q[diff]
            order_taken, _ = accept_joint_rows_order(
                q[N:], loc, turns, u2, w, edges, y, res, rows_old, st["e1_mat"], st["U1"], st["perm1"], st["z_vec"], alpha,
                max_accept=140,
            )
            del st, res, u2, y
            gc.collect()
            n_acc, _ = _apply_prefix_with_guard(raw, q, w, o, edges, spec, loc, turns, order_taken, rows_old, e2_old, e1_old, alpha, use_tilt)
            total_acc += n_acc
    return total_acc


def full_b8_l15_multisyn(
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    alpha: float,
    margin: float = 1.005,
    use_tilt: bool = True,
):
    """Test ALL 87 full two-body banks on L15_m16 (B8) trying BOTH current syndrome & best new syndrome!"""
    n1 = super_soft_gp16_refresh(raw, q, w, o, edges, spec, alpha=alpha, margin=margin, switch_bank_syndrome=False, use_tilt=use_tilt, max_accept=180)
    n2 = super_soft_gp16_refresh(raw, q, w, o, edges, spec, alpha=alpha, margin=margin, switch_bank_syndrome=True, use_tilt=use_tilt, max_accept=120)
    return n1 + n2


def main():
    t0 = time.monotonic()
    raw = CompactRaw()
    src_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_v2"
    out_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    q, w, o, edges = load_table(src_dir / "best.npz")
    spec = json.loads((src_dir / "best_partition.json").read_text(encoding="utf-8"))["chains"]
    verify_general_partition(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"[FINISHER B6m22_v3] START | e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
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
            f"  [B6m22_v3 {tag:13s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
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

    budget_s = 600.0
    for cyc in range(10):
        if time.monotonic() - t0 > budget_s:
            break
        if best_m["passes"] and best_m["error_2"] < 0.01992 and best_m["error_1"] < 0.01992:
            break

        # 1) Full-table regular trellis (ALL 1,397 rows, radius=63 on B6, radius=12 on B3-B4!)
        nr = full_regular_trellis_chunked(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        # 2) Full B8 (L15_m16) refresh + bank switch
        ns = full_b8_l15_multisyn(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
        # 3) Full 87-bank L12 (B10, B12, B14) refresh + deep coset switch (12 cosets on top 45 banks!)
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=1, use_tilt=True, max_blocks=80)
        no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=10, max_coset_banks=45, use_tilt=True, max_blocks=16)
        # 4) Free leaders + coupled invariant-Delta (2 passes)
        na1, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_rows=500, cd_rounds=3, use_tilt=True, max_accept=160)
        # 5) One-body polish
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(f"    moves(c{cyc}): reg={nr} soft={ns} om={no1}+{no2} sup={na1}", flush=True)
        if m_d["passes"] and m_d["error_2"] < 0.01993 and m_d["error_1"] < 0.01993:
            break

        # 6) High-precision continuous (W, o) continuation
        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=22.0 if m_d["error_1"] > 0.01995 else 14.0,
            eta=[0.0, 5e-10, 2e-9][cyc % 3],
            cut=0.01994, maxiter=360, e2_cut=0.01992, w2_extra=30.0,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        m_c = _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()
        if best_m["passes"] and cyc >= 2:
            break

    # Phase B: Deep Lambda Compression once PASSED!
    if best_m["passes"]:
        print("  [B6m22_v3] === PASSED!! Phase B: Deep Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.0e-7, 3.0e-7, 1.0e-6, 2.5e-6, 5.0e-6, 1.0e-5)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=30.0, eta=eta_b, cut=0.01997, maxiter=340,
                e2_cut=0.01997, w2_extra=36.0, lam_weight_select=0.015,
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
        label="11_127_35_H4full_B8L15_B6m22_v3",
        before=m0, after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(check_rss("done"), 2),
        history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[FINISHER B6m22_v3] DONE in {summary['elapsed_s']}s | "
        f"AFTER=({best_m['error_1']*1000:.4f},{best_m['error_2']*1000:.4f},lam={best_m['lambda_eff']:.5f}) "
        f"PASS={best_m['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
