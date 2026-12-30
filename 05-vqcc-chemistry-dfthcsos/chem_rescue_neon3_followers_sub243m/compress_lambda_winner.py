# SPDX-License-Identifier: Apache-2.0
"""PHASE B LAMBDA COMPRESSOR FOR OUR REVIVED PASSING WINNER (11/127/35 H4full_B8L15_B6m22)!

Starts from runs/11_127_35_H4full_B8L15_B6m22_qswap_v2/best.npz (e1=19.9729, e2=19.9988, lam=47.09115, PASS=True).
Alternates:
  1) Stepping lambda_eff down to ~46.95-46.98 via continuation_opt(eta=6e-7..1.2e-6),
  2) Keeping the lower-lambda (W, o) and running full-table discrete polish (reg + B8_L15 + L12 + free/inv-Delta + 1-body)
     to pull e2 right back below 20.000 mHa AT the lower lambda_eff!
  3) Final tight copy_scale_tight (target 19.993 mHa) to extract every last 0.001 of lambda_eff while PASS=True!
Goal: PASS=True with lam_eff <= 46.970 -> VERIFIED SCORE ~255.15M-255.35M (BEATING #148 255.45M!).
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
from scipy.optimize import minimize

from core_neon3 import (
    AIM,
    HERE,
    N,
    CompactRaw,
    check_rss,
    continuation_opt,
    decode,
    load_table,
    matched,
    pack,
    proj,
    savejson,
    store_npz,
    unpack,
    y_of,
)
from rescue_solver import (
    super_free_and_invariant_sweep,
    super_omega_refresh,
)
from surgical_revive import (
    super_one_body_general,
    verify_general_partition,
)
from finish_b6m22 import full_b8_l15_multisyn, full_regular_trellis_chunked
from quad_swap_smash import quad_perm_trellis_sweep


def copy_scale_tight(
    raw: CompactRaw, q: np.ndarray, w: np.ndarray, o: np.ndarray, edges: np.ndarray,
    goal: float = 3.914904, target_err: float = 0.019990,
):
    """Exact Copies (scale96) lambda_eff compressor with tight target_err=19.990 mHa (angle_words strictly frozen)."""
    u = decode(q, edges)
    rows = u[:N]
    p1 = proj(rows)
    y = y_of(u[N:], w)
    K = (y @ y.T) ** 2
    e_mat = y.T @ y
    e_mat -= raw.M
    err0 = float(np.vdot(e_mat, e_mat))
    R = ((y @ e_mat) * y).sum(1)
    del e_mat
    gc.collect()
    L_abs = np.abs(w).sum(1).ravel()
    s_sum = w.sum(1).ravel()
    o_flat = o.ravel().copy()
    sd = 1.0 / np.sqrt(K.diagonal() + 1e-4)
    sz = 1.0 / np.sqrt(np.diag(y @ y.T) + 0.003)

    def val(t, mu, eps=1e-7, ret=False):
        r_len = len(o_flat)
        b = 1.0 + t[:r_len] * sd
        z = o_flat + t[r_len:] * sz
        h = raw.base - unpack(z @ y)
        er, eig, V, vals, perm = matched(h, rows)
        E1 = float(np.vdot(er, er))
        rest = goal - raw.g0 - float(np.sum(np.abs(eig) - eig))
        if rest < 1.0 or b.min() <= 0.05:
            return 1e30, np.zeros_like(t)
        rho = 0.5 * float(np.sum(z * z / b)) / rest
        a = b * rho
        d = a - 1.0
        E2 = err0 + 2.0 * float(d @ R) + float(d @ (K @ d))
        if ret:
            wn = w * np.sqrt(a.reshape(w.shape[0], -1))[:, None, :]
            on = (z / np.sqrt(a)).reshape(w.shape[0], -1)
            return wn, on, a
        u_v = z + a * s_sum
        v_v = np.hypot(u_v, eps)
        l_v = a * L_abs + v_v
        obj = float(np.abs(eig).sum()) + 0.25 * float(np.sum(l_v * l_v / a))
        ga = 0.5 * l_v * (L_abs + u_v / v_v * s_sum) / a - 0.25 * (l_v / a) ** 2
        gz = 0.5 * l_v * u_v / v_v / a
        p1_ex = max(0.0, E1 - target_err**2)
        p2_ex = max(0.0, E2 - target_err**2)
        obj += mu * (p1_ex * p1_ex + p2_ex * p2_ex)
        ga += 4.0 * mu * p2_ex * (R + K @ d)
        adj = np.empty_like(eig)
        adj[perm] = p1 @ pack(er)
        scale_v = float(b @ ga)
        norm = np.sign(eig) + scale_v * rho / rest * (np.sign(eig) - 1.0)
        gz += y @ pack(4.0 * mu * p1_ex * er - (V * (norm + 4.0 * mu * p1_ex * adj)) @ V.T)
        gz += scale_v * z / (b * rest)
        gb = rho * ga - 0.5 * scale_v * (z / b) ** 2 / rest
        return obj, np.r_[sd * gb, sz * gz]

    t = np.zeros(2 * len(o_flat), dtype=np.float64)
    best_out = (w, o, raw.exact_metrics(q, w, o, edges))
    for mu, sm, maxit in [(5e6, 1e-5, 280), (5e7, 2e-6, 300), (6e8, 5e-7, 380), (6e9, 1e-7, 450)]:
        sol = minimize(
            lambda x: val(x, mu, sm),
            t,
            method="L-BFGS-B",
            jac=True,
            options=dict(ftol=5e-16, gtol=1e-10, maxiter=maxit, maxcor=24, maxls=40),
        )
        t = sol.x
        wn, on, _ = val(t, mu, sm, ret=True)
        m = raw.exact_metrics(q, wn, on, edges)
        if m["passes"] and (not best_out[2]["passes"] or m["lambda_eff"] < best_out[2]["lambda_eff"]):
            best_out = (wn, on, m)
    return best_out


def main():
    t0 = time.monotonic()
    raw = CompactRaw()
    src_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_qswap_v2"
    out_dir = HERE / "runs/11_127_35_H4full_B8L15_B6m22_winner"
    out_dir.mkdir(parents=True, exist_ok=True)

    q, w, o, edges = load_table(src_dir / "best.npz")
    spec = json.loads((src_dir / "best_partition.json").read_text(encoding="utf-8"))["chains"]
    verify_general_partition(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"[LAMBDA-COMPRESS WINNER] START | e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
        f"lam={m0['lambda_eff']:.5f} Egap={m0['E_gap']:.6f} PASS={m0['passes']} rss={check_rss('s0'):.1f}MB",
        flush=True,
    )

    best_pass = (q.copy(), w.copy(), o.copy(), copy.deepcopy(spec), dict(m0))
    history = [dict(stage="start", elapsed=0.0, **m0)]
    store_npz(raw, best_pass[0], best_pass[1], best_pass[2], edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_pass[3]))

    def _record(tag: str, qq, ww, oo, sp):
        nonlocal best_pass
        mm = raw.exact_metrics(qq, ww, oo, edges)
        history.append(dict(stage=tag, elapsed=round(time.monotonic() - t0, 1), **mm))
        if mm["passes"] and (not best_pass[4]["passes"] or mm["lambda_eff"] < best_pass[4]["lambda_eff"]):
            best_pass = (qq.copy(), ww.copy(), oo.copy(), copy.deepcopy(sp), dict(mm))
            store_npz(raw, best_pass[0], best_pass[1], best_pass[2], edges, out_dir / "best.npz")
            savejson(out_dir / "best_partition.json", dict(chains=best_pass[3]))
        bp = best_pass[4]
        print(
            f"  [WIN {tag:14s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
            f"e2={mm['error_2']*1000:.4f} lam={mm['lambda_eff']:.5f} Egap={mm['E_gap']:.6f} "
            f"PASS={mm['passes']} | best_pass=({bp['error_1']*1000:.4f},{bp['error_2']*1000:.4f},lam={bp['lambda_eff']:.5f}) "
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
        return 0.016

    # Step 0: Try tight copy_scale right away on the initial passing table!
    w_sc, o_sc, m_sc = copy_scale_tight(raw, q, w, o, edges, goal=3.914904, target_err=0.019992)
    _record("init_scale", q, w_sc, o_sc, spec)
    if m_sc["passes"]:
        w, o = w_sc, o_sc

    # Step 1: Step lambda down smoothly with gentle eta ladder AND ALWAYS polish q at the lower lambda!
    # Schedule: push lam to ~47.02 -> recover pass -> push lam to ~46.97 -> recover pass -> push lam to ~46.945 -> recover pass!
    stages = [
        ("s0_eta2e7", 2.0e-7, 2),
        ("s1_eta6e7", 6.0e-7, 3),
        ("s2_eta1e6", 1.0e-6, 3),
        ("s3_eta1p5e6", 1.5e-6, 3),
    ]
    for s_tag, eta_s, n_polish in stages:
        if time.monotonic() - t0 > 680.0:
            break
        # Pull lambda down with continuation_opt (DO NOT discard even if e2 rises to 20.02-20.04!)
        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=30.0, eta=eta_s, cut=0.01997, maxiter=340,
            e2_cut=0.01997, w2_extra=55.0, lam_weight_select=0.008,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=5)
        m_s = _record(f"{s_tag}_pull", q, w, o, spec)
        if m_s["passes"]:
            w_sc, o_sc, _ = copy_scale_tight(raw, q, w, o, edges, goal=3.914904, target_err=0.019992)
            _record(f"{s_tag}_sc0", q, w_sc, o_sc, spec)

        # Now run discrete + cont recovery cycles AT this lower lambda!
        for k in range(n_polish):
            if time.monotonic() - t0 > 720.0:
                break
            nq = quad_perm_trellis_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
            nr = full_regular_trellis_chunked(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
            ns = full_b8_l15_multisyn(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), use_tilt=True)
            no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=1, use_tilt=True, max_blocks=70)
            no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=8, max_coset_banks=32, use_tilt=True, max_blocks=14)
            na, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_rows=420, cd_rounds=2, use_tilt=True, max_accept=140)
            super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
            m_d = _record(f"{s_tag}_d{k}", q, w, o, spec)
            print(f"    moves({s_tag} k={k}): q2={nq} reg={nr} soft={ns} om={no1}+{no2} sup={na}", flush=True)

            # Continuation with moderate eta_s so lambda stays compressed while e2 drops below 20.000!
            w, o, _ = continuation_opt(
                raw, q, w, o, edges,
                alpha=26.0, eta=eta_s * 0.85, cut=0.01997, maxiter=360,
                e2_cut=0.01996, w2_extra=65.0, lam_weight_select=0.004,
            )
            super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
            m_c = _record(f"{s_tag}_c{k}", q, w, o, spec)
            if m_c["passes"]:
                w_sc, o_sc, m_sc = copy_scale_tight(raw, q, w, o, edges, goal=3.914904, target_err=0.019993)
                _record(f"{s_tag}_sc{k+1}", q, w_sc, o_sc, spec)
                if m_sc["passes"] and m_sc["lambda_eff"] < m_c["lambda_eff"]:
                    w, o = w_sc, o_sc
                if best_pass[4]["lambda_eff"] <= 46.945:
                    break
            gc.collect()
        if best_pass[4]["lambda_eff"] <= 46.945:
            break

    # Final ultra-tight copy_scale_tight on best_pass!
    bq, bw, bo, bspec, bm = best_pass
    w_fin, o_fin, m_fin = copy_scale_tight(raw, bq, bw, bo, edges, goal=3.914902, target_err=0.019995)
    _record("final_scale", bq, w_fin, o_fin, bspec)

    bq, bw, bo, bspec, bm = best_pass
    verify_general_partition(bq, bspec)
    store_npz(raw, bq, bw, bo, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=bspec))
    summary = dict(
        label="11_127_35_H4full_B8L15_B6m22_winner",
        before=m0, after=bm,
        elapsed_s=round(time.monotonic() - t0, 2), peak_rss_mb=round(check_rss("done"), 2), history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[LAMBDA-COMPRESS WINNER] DONE in {summary['elapsed_s']}s | "
        f"BEST PASS: e1={bm['error_1']*1000:.4f} e2={bm['error_2']*1000:.4f} "
        f"lam={bm['lambda_eff']:.5f} Egap={bm['E_gap']:.6f} PASS={bm['passes']} rss={summary['peak_rss_mb']}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
