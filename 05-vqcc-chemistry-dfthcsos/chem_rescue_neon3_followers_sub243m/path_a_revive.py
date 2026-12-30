# SPDX-License-Identifier: Apache-2.0
"""Neon Rescue #3 Path-A Precision Basin Reviver.

Starts directly from the best already-aligned basin checkpoint (e.g. relax/step2, relax/step3,
or stage1_relaxed with original q[:76]) and runs precision alternating discrete + continuous
continuation cycles:
  - Exact 76x76 nonlinear free-leader + coupled invariant-Delta sweeps (prefix-bisected!)
  - L12 (omega) bank refresh + targeted multi-coset bank leader switching (prefix-bisected!)
  - Regular-chain trellis moves (prefix-bisected!) + bank syndrome H[h] re-optimization
  - Vectorized exact 64-bin one-body polish (all free cols + 2-angle pairs + invariant-Delta + L12)
  - Feasibility-first (W, o) continuation (eta ~ 1e-9..2e-8, symmetric e1/e2 hinge)
  - Phase B Lambda Compression (eta ramp + rotate + Copies copy-scale) once PASS!

100% Clean-Room Apache-2.0, CPU-only, single-threaded BLAS/OpenMP, <= 450 MB peak RSS.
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
    N,
    CompactRaw,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    derive_and_verify_spec,
    gap_retract,
    load_table,
    matched,
    savejson,
    store_npz,
    unpack,
    verify_partition,
    y_of,
)
from rescue_solver import (
    select_score,
    step_regular_trellis,
    super_free_and_invariant_sweep,
    super_omega_refresh,
    super_one_body_sweep,
    super_regular_bank_retag,
)


def revive_basin(
    label: str,
    start_npz: Path,
    cfg_path: Path,
    out_dir: Path,
    raw: CompactRaw,
    cycles: int = 16,
    budget_s: float = 480.0,
    no_tilt_in_endgame: bool = False,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sp_path = cfg_path.parent / "selected_partition.json"
    spec = copy.deepcopy(json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else cfg["chains"])

    q, w, o, edges = load_table(start_npz)
    derive_and_verify_spec(q, spec)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(
        f"\n[PATH-A {label}] START ({start_npz.parent.name}/{start_npz.name}) | "
        f"e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f} "
        f"Egap={m0['E_gap']:.6f} PASS={m0['passes']} rss={check_rss(label+'_s0'):.1f}MB",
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
        # Match #144's exact sweet spot, tapered slightly lower on odd cycles to push e2!
        if e1_val > 25.0:
            a = 0.09
        elif e1_val > 21.5:
            a = 0.055
        elif e1_val > 20.1:
            a = 0.028
        elif e1_val > 19.7:
            a = 0.014
        elif e1_val > 19.0:
            a = 0.005
        else:
            a = 0.0015
        if cyc % 2 == 1:
            a *= 0.65
        return a

    # Initial one-body polish
    super_one_body_sweep(raw, q, w, o, edges, spec, rounds=8)
    m_cur = _record("one0", q, w, o, spec)

    no_improve_streak = 0
    prev_best_e2 = best_m["error_2"]

    for cyc in range(cycles):
        if time.monotonic() - t0 > budget_s:
            print(f"  [{label}] Time budget {budget_s}s reached.", flush=True)
            break
        if best_m["passes"] and best_m["error_1"] < 0.01994 and best_m["error_2"] < 0.01994:
            break
        if best_m["passes"] and cyc >= 4:
            break

        use_tilt = (not no_tilt_in_endgame) or (cyc % 3 != 2)

        # Micro-step 1: Superpowers 1+2 (free leaders + coupled invariant-Delta)
        a1 = _pick_alpha(_cur_e1(), cyc)
        na1, _ = super_free_and_invariant_sweep(
            raw, q, w, o, edges, spec, alpha=a1, max_rows=280, cd_rounds=2, use_tilt=use_tilt, max_accept=80
        )
        # Micro-step 2: L12 bank refresh (+ multi-coset switch every 2 cycles)
        a2 = _pick_alpha(_cur_e1(), cyc)
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=a2, n_coset_options=1, use_tilt=use_tilt, max_blocks=40)
        no2 = 0
        if cyc % 2 == 0:
            a2b = _pick_alpha(_cur_e1(), cyc)
            no2 = super_omega_refresh(
                raw, q, w, o, edges, spec, alpha=a2b, n_coset_options=5, max_coset_banks=18, use_tilt=use_tilt, max_blocks=10
            )
        # Micro-step 3: Regular trellis (+ bank syndrome retag every 3 cycles)
        a3 = _pick_alpha(_cur_e1(), cyc)
        nr1 = step_regular_trellis(raw, q, w, o, edges, spec, alpha=a3, limit=220, use_tilt=use_tilt, max_accept=80)
        nrt = 0
        if cyc % 3 == 1:
            nrt = super_regular_bank_retag(raw, q, w, o, edges, spec, alpha=a3, max_banks=16, use_tilt=use_tilt)
        # Micro-step 4: Second free-leader + invariant-Delta sweep (absorbs changes from om & reg!)
        if _cur_e1() > 20.1:
            super_one_body_sweep(raw, q, w, o, edges, spec, rounds=3)
        a4 = _pick_alpha(_cur_e1(), cyc)
        na2, _ = super_free_and_invariant_sweep(
            raw, q, w, o, edges, spec, alpha=a4, max_rows=260, cd_rounds=2, use_tilt=use_tilt, max_accept=70
        )
        # Micro-step 5: Full one-body polish
        super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(
            f"    moves(c{cyc}): sup={na1}+{na2} om={no1}+{no2} reg={nr1} retag={nrt} a=({a1:.3f},{a2:.3f},{a3:.3f})",
            flush=True,
        )
        if m_d["passes"] and m_d["error_1"] < 0.01994 and m_d["error_2"] < 0.01994:
            break

        # Continuous (W, o) continuation — Feasibility-first!
        # Schedule alternates ultra-low eta (1e-9) for pure e2 drop with mild eta (2e-8) to keep lam healthy!
        eta_sched = [2e-9, 5e-10, 1e-8, 5e-10, 2e-9, 3e-8]
        eta_c = eta_sched[cyc % len(eta_sched)]
        cut_c = 0.01994 if m_d["error_2"] > 0.02010 else 0.01990
        w2_ex = 16.0 if m_d["error_2"] > 0.02010 else 8.0
        w, o, st_c = continuation_opt(
            raw, q, w, o, edges,
            alpha=18.0 if m_d["error_1"] > 0.01998 else 12.0,
            eta=eta_c, cut=cut_c, maxiter=280, e2_cut=0.01992, w2_extra=w2_ex,
        )
        super_one_body_sweep(raw, q, w, o, edges, spec, rounds=5)
        m_cur = _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()

        if best_m["error_2"] < prev_best_e2 - 1e-5:
            prev_best_e2 = best_m["error_2"]
            no_improve_streak = 0
        else:
            no_improve_streak += 1

        if select_score(m_cur)[1] > select_score(best_m)[1] + 0.25 and not best_m["passes"]:
            q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
            m_cur = dict(best_m)

        if not best_m["passes"] and no_improve_streak >= 4 and na1 + na2 + no1 + no2 + nr1 == 0:
            print(f"  [{label}] Converged (no moves & no improvement).", flush=True)
            break

    # Phase B: Lambda Compression (if PASSED!)
    if best_m["passes"]:
        print(f"  [{label}] === PASSED!! Phase B: Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.5e-7, 4.0e-7, 8.0e-7)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=28.0, eta=eta_b, cut=0.01996, maxiter=260,
                e2_cut=0.01996, w2_extra=28.0, lam_weight_select=0.005,
            )
            q_t = q.copy()
            super_one_body_sweep(raw, q_t, w_t, o_t, edges, spec, rounds=4)
            m_t = _record(f"lam_c{b_i}", q_t, w_t, o_t, spec)
            if m_t["passes"]:
                q, w, o = q_t, w_t, o_t
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        w_sc, o_sc, _ = copy_scale_opt(raw, q, w, o, edges, goal=3.914904)
        _record("copies_scale", q, w_sc, o_sc, spec)

    verify_partition(best_q, best_spec)
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))
    summary = dict(
        label=label,
        source=str(start_npz),
        before=m0,
        after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(check_rss(label + "_done"), 2),
        history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    print(
        f"[PATH-A {label}] DONE in {summary['elapsed_s']}s | "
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
    ap.add_argument("--cycles", type=int, default=16)
    ap.add_argument("--budget", type=float, default=480.0)
    args = ap.parse_args()

    raw = CompactRaw()
    revive_basin(
        args.label,
        Path(args.npz),
        Path(args.cfg),
        Path(args.out),
        raw,
        cycles=args.cycles,
        budget_s=args.budget,
    )
