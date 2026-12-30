# SPDX-License-Identifier: Apache-2.0
"""BREAKTHROUGH STRIKE: Incremental Soft-Batch Extension (B7 -> m18, B4+B7 -> m18, B4+B7+B8 -> m18)
starting directly inside 11/127/35 H1_relax/step0.npz's GLOBAL PASSING BASIN (19.7478 / 19.7435, lam=46.9441)!

Key physics insight:
  - Batch stiffnesses of H1's four m=20 followers are B7=5.57, B4=5.86 (SOFT!) vs B5=8.84, B8=9.67 (STIFF!).
  - Extending B7 alone (m=20 -> m=18, +2 parity bits on B7 only via first_k=12, last_k=10) cuts -9 CCX -> 3,587 CCX (~255.10M, beats #148!).
  - Extending B4 + B7 (both SOFT batches -> m=18) cuts -18 CCX -> 3,578 CCX (~254.76M, SUB-255M!).
  - Extending B4 + B7 + B8 cuts -27 CCX -> 3,569 CCX (~254.42M, -1.03M below #148!).
  - Uses multi-seed dense covering-code extension + exact 3-node joint trellis projection on (B6,B7,B8) / (B3,B4,B5)
    followed by full discrete + continuous recovery and Phase B deep Lambda compression!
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
    SRC144,
    STEP,
    CompactRaw,
    chart_gradient,
    check_rss,
    continuation_opt,
    copy_scale_opt,
    decode,
    derive_and_verify_spec,
    load_table,
    matched,
    parity_u2,
    planted_shift,
    project_regular,
    pure_check,
    savejson,
    store_npz,
    unpack,
    y_of,
)
from rescue_solver import (
    compute_two_body_state,
    select_score,
    step_regular_trellis,
    super_free_and_invariant_sweep,
    super_omega_refresh,
    super_regular_bank_retag,
)
from surgical_revive import super_one_body_general, verify_general_partition
from probe_covering_compress import H_to_P_and_lookup, P_to_H, random_H_parity
from compiler_shim import install_readonly_guard143

install_readonly_guard143(max_rss_bytes=450_000_000)
from v10_mega_compile_v143 import compute_walk_score, inspect_batch_structure


def extend_chain_link_m20_to_m18(
    raw: CompactRaw,
    q_in: np.ndarray,
    w_in: np.ndarray,
    o_in: np.ndarray,
    edges: np.ndarray,
    spec_in: list[dict],
    chain_idx: int,
    extend_which: str = "first",  # "first" (B4 or B7) or "last" (B5 or B8)
    n_seeds: int = 8,
    base_seed: int = 500,
):
    """Add +2 dense covering parity bits to ONE link of a 3-node m=20 chain (e.g. B7 in B6-B7-B8)
    while keeping the other link at m=20 (last_k=10 or first_k=10)!
    Optimizes the +2-bit bank/low tags (H_ext[h] ^ L_ext[l]) jointly with the 3-node trellis!
    """
    A = len(q_in)
    off = planted_shift(A)
    n_banks = (A + 15) // 16

    st = compute_two_body_state(raw, q_in, w_in, o_in, edges, alpha=0.05, use_tilt=True)
    g_full = np.zeros_like(q_in, dtype=np.float64)
    h_full = np.ones_like(q_in, dtype=np.float64) * 1e-6
    g_full[N:] = st["g"]
    h_full[N:] = np.maximum(st["h"], 1e-12)
    rows1 = decode(q_in[:N], edges)
    H1 = raw.base - unpack(o_in.ravel() @ st["y"])
    err1, _, _, vals1, _ = matched(H1, rows1)
    g1, amp1 = chart_gradient(q_in[:N], edges, vals1[:, None] * (rows1 @ err1))
    g_full[:N] = (g1 / STEP) * 0.45
    h_full[:N] = np.maximum(0.5 * (amp1 * vals1[:, None]) ** 2, 1e-12) * 0.45
    del st
    gc.collect()

    ch0 = copy.deepcopy(spec_in[chain_idx])
    lo, hi = ch0["start"], ch0["stop"]
    assert hi - lo == 3
    s = slice(5 * lo, 5 * hi)
    x_cur = q_in[:, s] ^ off[:, s]

    cur_mode = ch0["mode"]
    k_old = 30 - cur_mode
    P_old = np.array(ch0["P"], dtype=np.uint16)
    T_old = np.array(ch0["tags"], dtype=np.uint16)  # (A, 3), centered so T[:,1] == 0

    if cur_mode == 20:
        H_old = P_to_H(P_old, 10)
        k_new = 12
    else:
        assert cur_mode == 18
        H_old = P_to_H(P_old, 12)
        k_new = 12

    best_cand = None
    for sd_i in range(n_seeds):
        if cur_mode == 20:
            H12 = random_H_parity(12, seed=base_seed + sd_i * 37, H_prefix=H_old)
            P12, _ = H_to_P_and_lookup(H12)
        else:
            P12 = P_old.copy()

        # Current 2-bit parity of the link being extended (bits 10..11 of parity_u2)
        if extend_which == "first":
            d_link = x_cur[:, 0:5] ^ x_cur[:, 5:10]
            col_t = 0
        else:
            d_link = x_cur[:, 5:10] ^ x_cur[:, 10:15]
            col_t = 2

        cur_ext = ((parity_u2(d_link, P12) >> 10) & 3).astype(np.uint8)  # (A,) in 0..3
        # Pick H_ext (n_banks,) and L_ext (16,) in 0..3 to maximize exact matches with cur_ext (weighted by stiffness!)
        if extend_which == "first":
            w_row = h_full[:, 5 * lo : 5 * (lo + 2)].sum(axis=1)
        else:
            w_row = h_full[:, 5 * (lo + 1) : 5 * (lo + 3)].sum(axis=1)
        pad_w = np.zeros((n_banks * 16, 4), dtype=np.float64)
        for v in range(4):
            pad_w[:A, v] = np.where(cur_ext == v, 0.0, w_row)
        pad_w = pad_w.reshape(n_banks, 16, 4)
        L_vec = np.zeros(16, dtype=np.uint8)
        H_vec = np.zeros(n_banks, dtype=np.uint8)
        t4 = np.arange(4, dtype=np.uint8)
        for _ in range(8):
            tot_H = sum(pad_w[:, l_i, t4 ^ L_vec[l_i]] for l_i in range(16))
            H_vec = tot_H.argmin(axis=1).astype(np.uint8)
            tot_L = np.zeros((16, 4), dtype=np.float64)
            for hb in range(n_banks):
                tot_L += pad_w[hb][:, t4 ^ H_vec[hb]]
            L_vec = tot_L.argmin(axis=1).astype(np.uint8)
            L_vec ^= L_vec[0]
        tot_H = sum(pad_w[:, l_i, t4 ^ L_vec[l_i]] for l_i in range(16))
        H_vec = tot_H.argmin(axis=1).astype(np.uint8)
        t_ext = (H_vec[np.arange(A) // 16] ^ L_vec[np.arange(A) % 16]).astype(np.uint16)

        # Build candidate chain spec
        ch_try = copy.deepcopy(ch0)
        ch_try["mode"] = 18
        ch_try["P"] = P12.tolist()
        T_try = T_old.copy()
        if extend_which == "first":
            ch_try["first_k"] = 12
            if cur_mode == 20:
                ch_try["last_k"] = 10
            T_try[:, 0] = (T_old[:, 0] & 1023) | (t_ext << 10)
        else:
            ch_try["last_k"] = 12
            if cur_mode == 20:
                ch_try["first_k"] = 10
            T_try[:, 2] = (T_old[:, 2] & 1023) | (t_ext << 10)
        # If both first_k == 12 and last_k == 12, clean up
        if ch_try.get("first_k", 12) == 12 and ch_try.get("last_k", 12) == 12:
            ch_try.pop("first_k", None)
            ch_try.pop("last_k", None)
        ch_try["tags"] = T_try.tolist()

        # Project ENTIRE 3-node chain jointly with exact trellis (radius=10)
        sol_x = project_regular(x_cur, g_full[:, s], h_full[:, s], ch_try, T_try, floor=-1.0, radius=10)
        q_try = q_in.copy()
        q_try[:, s] = sol_x ^ off[:, s]
        spec_try = copy.deepcopy(spec_in)
        spec_try[chain_idx] = ch_try
        verify_general_partition(q_try, spec_try)

        m_try = raw.exact_metrics(q_try, w_in, o_in, edges)
        if best_cand is None or m_try["error_2"] < best_cand[0]:
            best_cand = (m_try["error_2"], m_try["error_1"], q_try, spec_try, sd_i)
        if cur_mode == 18:
            break  # P12 is fixed when upgrading 2nd link of already-18 chain

    e2_b, e1_b, q_best, spec_best, sd_b = best_cand
    print(f"  [extend chain={chain_idx} {extend_which} -> m18] best seed={sd_b}/{n_seeds}: raw e1={e1_b*1000:.4f} e2={e2_b*1000:.4f}", flush=True)
    return q_best, spec_best


def recover_and_compress(
    label: str,
    raw: CompactRaw,
    q: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    edges: np.ndarray,
    spec: list[dict],
    out_dir: Path,
    exp_ccx: float,
    cycles: int = 8,
    budget_s: float = 360.0,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    q, w, o, spec = q.copy(), w.copy(), o.copy(), copy.deepcopy(spec)
    verify_general_partition(q, spec)

    # Immediate one-body polish + continuation warm-up!
    super_one_body_general(raw, q, w, o, edges, spec, rounds=8)
    m0 = raw.exact_metrics(q, w, o, edges)
    print(f"\n[{label}] AFTER one0: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f} PASS={m0['passes']}", flush=True)

    best_q, best_w, best_o, best_spec, best_m = q.copy(), w.copy(), o.copy(), copy.deepcopy(spec), dict(m0)
    history = [dict(stage="one0", elapsed=round(time.monotonic() - t0, 1), **m0)]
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
            f"  [{label} {tag:12s}] t={time.monotonic()-t0:5.1f}s | e1={mm['error_1']*1000:.4f} "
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
        if e1_val > 21.0:
            return 0.08
        if e1_val > 20.02:
            return 0.042
        if e1_val > 19.95:
            return 0.024
        if e1_val > 19.80:
            return 0.016
        return 0.008

    # First quick continuation to stabilize W/o after projection
    w, o, _ = continuation_opt(raw, q, w, o, edges, alpha=20.0, eta=2e-9, cut=0.01990, maxiter=280, e2_cut=0.01990, w2_extra=24.0)
    super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
    _record("warm_cont", q, w, o, spec)

    for cyc in range(cycles):
        if time.monotonic() - t0 > budget_s:
            break
        if best_m["passes"] and best_m["error_1"] < 0.01988 and best_m["error_2"] < 0.01988:
            break
        if best_m["passes"] and cyc >= 3:
            break

        # Full discrete sweep: regular trellis + bank retag + free/invariant-Delta + L12 omega + 1-body!
        nr1 = step_regular_trellis(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), limit=450, use_tilt=True, max_accept=160)
        nr2 = super_regular_bank_retag(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_banks=32, use_tilt=True)
        na1, _ = super_free_and_invariant_sweep(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), max_rows=420, cd_rounds=2, use_tilt=True, max_accept=140)
        no1 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=1, use_tilt=True, max_blocks=50)
        no2 = super_omega_refresh(raw, q, w, o, edges, spec, alpha=_pick_alpha(_cur_e1()), n_coset_options=6, max_coset_banks=20, use_tilt=True, max_blocks=10)
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        m_d = _record(f"c{cyc}_disc", q, w, o, spec)
        print(f"    moves(c{cyc}): reg={nr1}+retag{nr2} sup={na1} om={no1}+{no2}", flush=True)
        if m_d["passes"] and m_d["error_1"] < 0.01988 and m_d["error_2"] < 0.01988:
            break

        w, o, _ = continuation_opt(
            raw, q, w, o, edges,
            alpha=22.0 if m_d["error_1"] > 0.01995 else 14.0,
            eta=[2e-9, 5e-10, 5e-9][cyc % 3],
            cut=0.01992, maxiter=320, e2_cut=0.01990, w2_extra=24.0,
        )
        super_one_body_general(raw, q, w, o, edges, spec, rounds=6)
        _record(f"c{cyc}_cont", q, w, o, spec)
        gc.collect()

    # Phase B: Deep Lambda Compression once PASSED!
    if best_m["passes"]:
        print(f"  [{label}] === SMASHED!! PASSED!! Phase B: Deep Lambda Compression ===", flush=True)
        q, w, o, spec = best_q.copy(), best_w.copy(), best_o.copy(), copy.deepcopy(best_spec)
        for b_i, eta_b in enumerate((1.0e-7, 3.0e-7, 1.0e-6, 2.5e-6, 5.0e-6, 1.0e-5)):
            w_t, o_t, _ = continuation_opt(
                raw, q, w, o, edges, alpha=30.0, eta=eta_b, cut=0.01997, maxiter=340,
                e2_cut=0.01997, w2_extra=36.0, lam_weight_select=0.018,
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
        sc = compute_walk_score((11, 127, 35), exp_ccx, best_m["lambda_eff"])
        print(
            f"  *** [{label}] VERIFIED PASS!! e1={best_m['error_1']*1000:.4f} e2={best_m['error_2']*1000:.4f} "
            f"lam={best_m['lambda_eff']:.5f} -> PROJ SCORE @ {exp_ccx:.0f} CCX = {sc['walk_score']:,.2f} (vs #148 255,449,772) ***",
            flush=True,
        )

    verify_general_partition(best_q, best_spec)
    ml = []
    for k in range(15):
        prev = np.zeros((len(best_q), 5), dtype=np.uint8) if k == 0 else best_q[:, 5 * (k - 1) : 5 * k]
        nxt = best_q[:, 5 * k : 5 * (k + 1)]
        sk = inspect_batch_structure(prev, nxt)
        ml.append((k, sk["m"], sk["L"]))
    print(f"  [{label}] Final Batch (m,L): {ml}", flush=True)
    store_npz(raw, best_q, best_w, best_o, edges, out_dir / "best.npz")
    savejson(out_dir / "best_partition.json", dict(chains=best_spec))
    summary = dict(
        label=label, exp_ccx=exp_ccx, batches_ml=ml, before=m0, after=best_m,
        elapsed_s=round(time.monotonic() - t0, 2), peak_rss_mb=round(check_rss(label), 2), history=history,
    )
    savejson(out_dir / "revive_summary.json", summary)
    return best_q, best_w, best_o, best_spec, best_m


def main():
    raw = CompactRaw()
    p_h1 = SRC144 / "extensions/11_127_35_H1_relax/step0.npz"
    cfg_h1 = json.loads((SRC144 / "work/11_127_35/H1/config.json").read_text(encoding="utf-8"))
    q0, w0, o0, edges = load_table(p_h1)
    spec0 = copy.deepcopy(cfg_h1["chains"])
    derive_and_verify_spec(q0, spec0)
    m0 = raw.exact_metrics(q0, w0, o0, edges)
    print(f"BASE H1_relax/step0: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} lam={m0['lambda_eff']:.5f}")

    # STAGE 1: Extend B7 (softest follower, h=5.57!) from m=20 -> m=18 (-9 CCX -> 3,587 CCX = 255.10M, BEATS #148!)
    print("\n================ STAGE 1: H1_B7_m18 (3,587 CCX) ================", flush=True)
    q1, spec1 = extend_chain_link_m20_to_m18(raw, q0, w0, o0, edges, spec0, chain_idx=1, extend_which="first", n_seeds=8, base_seed=500)
    q1, w1, o1, spec1, m1 = recover_and_compress(
        "11_127_35_H1_B7_m18", raw, q1, w0, o0, edges, spec1, HERE / "runs/11_127_35_H1_B7_m18",
        exp_ccx=3587.0, cycles=8, budget_s=360.0,
    )

    # STAGE 2: From Stage 1 (or H1 if Stage 1 passed!), extend B4 (2nd softest, h=5.86!) -> m=18 (-18 CCX -> 3,578 CCX = 254.76M, SUB-255M!)
    print("\n================ STAGE 2: H1_B4B7_m18 (3,578 CCX, SUB-255M!) ================", flush=True)
    q2, spec2 = extend_chain_link_m20_to_m18(raw, q1, w1, o1, edges, spec1, chain_idx=0, extend_which="first", n_seeds=8, base_seed=800)
    q2, w2, o2, spec2, m2 = recover_and_compress(
        "11_127_35_H1_B4B7_m18", raw, q2, w1, o1, edges, spec2, HERE / "runs/11_127_35_H1_B4B7_m18",
        exp_ccx=3578.0, cycles=8, budget_s=360.0,
    )


if __name__ == "__main__":
    main()
