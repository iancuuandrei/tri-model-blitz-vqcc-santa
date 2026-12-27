# SPDX-License-Identifier: Apache-2.0
"""Incremental Exact-Parity-Preserving Joint CD + Step-by-Step bit-2 Parity Campaign!

Step 0: Preserve ALL 140 relations of guarded.npz (sum(m_red)==385!) via col_step[0:5]=1, col_step[5:75]=4,
        gauge_mode=3; run libfemoco_fast v3 Joint CD + dr.refit -> check if lambda_eff drops below 46.862!
Steps 1..5: Incrementally plant k=8, 9, 12, 13, 14 bit-2 zero-mixed parities ONE AT A TIME,
        keeping 1-body rows UNTOUCHED or minimally perturbed (weight 5.0!), running v3 Joint Stepped CD
        + dr.refit after EACH parity, and saving every feasible checkpoint!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
for _p in (str(HERE), str(VERIFIERS), str(MANWITHACAT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import dfthc_refit as dr
import price_words as pw
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, evaluate_dfthc_angle_words, reconstruct_x
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis
from parity_menu_v3 import (
    get_existing_bitplane_relations,
    in_gf2_span,
    legal_flip_masks,
    price_1body_bitplanes,
    solve_weighted_bipartite,
)


def measure_m_reds(wa: np.ndarray) -> list[int]:
    A = len(wa)
    out = []
    for k in range(15):
        dk = wa[:, 5*k:5*(k+1)].copy()
        if k > 0:
            dk ^= wa[:, 5*(k-1):5*k]
        piv, _, _ = find_exact_output_basis(dk, A, brot=7, lowbits=4)
        out.append(len(piv))
    return out


def do_refit(data, edges, wa, w_in, H2_I_in, *, max_evals=280):
    u_all = decode_batch_fast(edges, wa, brot=7)
    def off_fn(ww, WW):
        return evaluate_dfthc_angle_words(
            wa, ww, WW, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
    P = dr.Problem(
        u_all, w_in, H2_I_in, data["S"], data["beta1"],
        data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
        data["ref"]["ecore"], UPPER_ENERGY, off_fn,
    )
    y0 = P.y0()
    q0 = P.evaluate(np.where(np.abs(y0) >= dr.ZERO_HOLD, y0, 0.0))
    o0 = P.official(y0)
    e2m = q0["e2"] + (19.9985 - o0["error_2"] * 1e3)
    gapm = q0["gap"] + (3.914898 + 2e-6 - o0["E_gap"])
    e1m = None if o0["error_1"] * 1e3 < 19.6 else (q0["e1"] + (19.9985 - o0["error_1"] * 1e3))

    rf = dr.refit(P, y0, (e1m, e2m, gapm), max_evals=max_evals)
    y_b = rf["y"]
    st_s = rf["stop"]
    if y_b is None:
        pr = pw.penalty_refit(P, y0, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=19.9985, max_evals=max_evals, rho=2e-2)
        y_b = pr["y"]
        st_s = f"pen:{pr['stop']}"
    w_r, wB_r = P.split(y_b)
    W_r = wB_r - np.sum(w_r, axis=1)
    mf = off_fn(w_r, W_r)
    ok = bool(mf["error_1"] <= 0.020 and mf["error_2"] <= 0.020 and mf["gap_in_domain"] and mf["E_gap"] > 3.914898)
    return ok, w_r, wB_r, W_r, mf, st_s


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    data = load_femoco_data(K_z=750)
    h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    w_cur = zg["W"].astype(np.float64).copy()
    H2_I_cur = zg["H2_I"].astype(np.float64).copy()
    W_cur = H2_I_cur - np.sum(w_cur, axis=1)
    wa_cur = zg["angle_words"].astype(np.int32).copy()
    edges = zg["tree_edges"].astype(np.int64)
    R, B, C_dim = w_cur.shape

    # STEP 0: Pure sum(m_red) == 385 preserving joint CD + dr.refit!
    col_step0 = np.full(75, 4, dtype=np.int32)
    col_step0[0:5] = 1
    solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
    solver.set_state(wa_cur[76:], w_cur)
    wa_try = wa_cur.copy()
    for sw in range(1, 5):
        ua = decode_batch_fast(edges, wa_try, brot=7)
        Xa = reconstruct_x(ua[76:].reshape(R, B, 76), w_cur)
        h1pa = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_cur, Xa)
        solver.set_1body_state(w_cur, W_cur, h1pa, ua[:76])
        ts = time.time()
        st = solver.sweep_2body_joint(
            col_step0, radius_mult=2, w_e1=0.0226, w_lam=0.0001, w_gap_pen=0.001,
            e1sq_cap=(0.019995 ** 2), seed=300 + sw * 71,
        )
        w2_j, _, _ = solver.get_state()
        wa_try[76:] = w2_j.reshape(R * B, 75)
        m = evaluate_dfthc_angle_words(
            wa_try, w_cur, W_cur, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        print(
            f"[STEP0-385 SW{sw} ({time.time()-ts:.1f}s)] acc={st['accepted']:4d} | "
            f"e1={m['error_1']*1e3:.6f} e2={m['error_2']*1e3:.6f} mHa "
            f"E_gap={m['E_gap']:.8f} lam_eff={m['lambda_eff']:.6f}",
            flush=True,
        )
    mr0 = measure_m_reds(wa_try)
    print(f"[STEP0] sum(m_red) = {sum(mr0)} (must be 385!): {mr0}", flush=True)
    tr = time.time()
    ok0, w_r, wB_r, W_r, m0, st0 = do_refit(data, edges, wa_try, w_cur, H2_I_cur, max_evals=280)
    print(
        f"[STEP0 REFIT ({time.time()-tr:.1f}s) ok={ok0} stop={st0}] "
        f"e1={m0['error_1']*1e3:.6f} e2={m0['error_2']*1e3:.6f} E_gap={m0['E_gap']:.8f} "
        f"lam_eff={m0['lambda_eff']:.6f} (delta={m0['lambda_eff']-46.862097:+.6f})",
        flush=True,
    )
    if ok0 and sum(mr0) == 385 and m0["lambda_eff"] < 46.862097:
        wa_cur, w_cur, H2_I_cur, W_cur = wa_try.copy(), w_r.copy(), wB_r.copy(), W_r.copy()
        np.savez(
            HERE / "ckpt_385_improved.npz",
            U=decode_batch_fast(edges, wa_cur[76:], brot=7).reshape(R, B, 76),
            W=w_cur, H2_I=H2_I_cur, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
            tree_edges=edges, angle_words=wa_cur.astype(np.int64), brot=np.int64(7),
        )
        print("[SAVED] ckpt_385_improved.npz!", flush=True)

    # STEPS 1..5: Plant bit-2 parities ONE AT A TIME (k=8, 9, 12, 13, 14)!
    plan = [(8, 0b11111), (9, 0b11111), (12, 0b11101), (13, 0b11111), (14, 0b11111)]
    locked_b2: set[int] = set()
    for step_i, (k, h_new) in enumerate(plan, 1):
        ua = decode_batch_fast(edges, wa_cur, brot=7)
        Xa = reconstruct_x(ua[76:].reshape(R, B, 76), w_cur)
        h1pa = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_cur, Xa)
        c1_map, a1_map = price_1body_bitplanes(wa_cur[:76], edges, h1pa, brot=7)
        solver.set_state(wa_cur[76:], w_cur)
        solver.set_1body_state(w_cur, W_cur, h1pa, ua[:76])
        c2_b2, a2_b2 = solver.price_bitplane_fast(5*k, 5*(k+1), 2, w_e1=0.0226, w_lam=0.0001)
        # Strong 1-body weight (5.0) so e1 barely moves!
        cs = np.vstack([5.0 * c1_map[2][:, 5*k:5*(k+1)], c2_b2])
        alts = np.vstack([a1_map[2][:, 5*k:5*(k+1)], a2_b2])

        dk = wa_cur[:, 5*k:5*(k+1)].copy() ^ wa_cur[:, 5*(k-1):5*k]
        ex_b2 = get_existing_bitplane_relations(dk, len(wa_cur), 2)
        lmasks = legal_flip_masks(ex_b2, h_new)
        m_costs = np.empty((len(lmasks), len(wa_cur)), dtype=np.float64)
        for mi, mm in enumerate(lmasks):
            s = np.zeros(len(wa_cur), dtype=np.float64)
            for j in range(5):
                if (mm >> j) & 1: s += cs[:, j]
            m_costs[mi] = s
        best_mi = np.argmin(m_costs, axis=0)
        row_cost = m_costs[best_mi, np.arange(len(wa_cur))]
        p_vec = np.zeros(len(wa_cur), dtype=np.uint8)
        for j in range(5):
            if (h_new >> j) & 1: p_vec ^= ((dk[:, j] >> 2) & 1).astype(np.uint8)
        _, mism, _, _ = solve_weighted_bipartite(p_vec, row_cost, len(wa_cur), n_restarts=32)

        wa_new = wa_cur.copy()
        for a in np.flatnonzero(mism):
            mm = lmasks[int(best_mi[a])]
            for j in range(5):
                if (mm >> j) & 1:
                    wa_new[a, 5*k + j] = alts[a, j]
        locked_b2.add(k)
        locked_b2.add(k - 1)  # protect delta_k bit 2!
        m_raw = evaluate_dfthc_angle_words(
            wa_new, w_cur, W_cur, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        mr_new = measure_m_reds(wa_new)
        print(
            f"\n[STEP {step_i}: PLANTED k={k:2d} b2={h_new:05b}] sum(m_red)={sum(mr_new)} | "
            f"RAW e1={m_raw['error_1']*1e3:.4f} e2={m_raw['error_2']*1e3:.4f} mHa (1b flips={int(mism[:76].sum())})",
            flush=True,
        )

        # Recover with 4 sweeps of v3 Joint Stepped CD!
        cstep = np.full(75, 4, dtype=np.int32)
        cstep[0:5] = 1
        for kk in locked_b2:
            if kk > 0:
                cstep[5*kk:5*(kk+1)] = 8
        solver.set_state(wa_new[76:], w_cur)
        for sw in range(1, 5):
            ua = decode_batch_fast(edges, wa_new, brot=7)
            Xa = reconstruct_x(ua[76:].reshape(R, B, 76), w_cur)
            h1pa = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W_cur, Xa)
            solver.set_1body_state(w_cur, W_cur, h1pa, ua[:76])
            st = solver.sweep_2body_joint(
                cstep, radius_mult=2, w_e1=0.05 if sw <= 2 else 0.0226, w_lam=0.0001, w_gap_pen=0.002,
                e1sq_cap=0.0, seed=400 + step_i * 100 + sw * 31,
            )
            w2_j, _, _ = solver.get_state()
            wa_new[76:] = w2_j.reshape(R * B, 75)
        m_cd = evaluate_dfthc_angle_words(
            wa_new, w_cur, W_cur, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        print(
            f"  [AFTER 4 CD SWEEPS] e1={m_cd['error_1']*1e3:.4f} e2={m_cd['error_2']*1e3:.4f} mHa "
            f"E_gap={m_cd['E_gap']:.7f} lam_eff={m_cd['lambda_eff']:.5f}",
            flush=True,
        )
        tr = time.time()
        ok, w_r, wB_r, W_r, mf, st_s = do_refit(data, edges, wa_new, w_cur, H2_I_cur, max_evals=280)
        mr_chk = measure_m_reds(wa_new)
        # Estimate net score benefit at ~7 CCX saved per -1 m_red (37,958 units/CCX -> 265,700 units per -1 m_red)
        # vs delta(lambda_eff) * 405 * 13252
        d_lam_units = (mf["lambda_eff"] - 46.862097) * 405.0 * 13252.0
        sav_units = (385 - sum(mr_chk)) * 7.0 * 37958.3
        print(
            f"  [REFIT ({time.time()-tr:.1f}s) ok={ok} stop={st_s}] sum(m_red)={sum(mr_chk)} | "
            f"e1={mf['error_1']*1e3:.5f} e2={mf['error_2']*1e3:.5f} E_gap={mf['E_gap']:.8f} "
            f"lam_eff={mf['lambda_eff']:.6f} | d_lam={d_lam_units:+,.0f} sav~{sav_units:+,.0f} NET~{sav_units-d_lam_units:+,.0f}",
            flush=True,
        )
        if ok:
            wa_cur, w_cur, H2_I_cur, W_cur = wa_new.copy(), w_r.copy(), wB_r.copy(), W_r.copy()
            out_p = HERE / f"ckpt_planted_{sum(mr_chk)}.npz"
            np.savez(
                out_p,
                U=decode_batch_fast(edges, wa_cur[76:], brot=7).reshape(R, B, 76),
                W=w_cur, H2_I=H2_I_cur, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
                tree_edges=edges, angle_words=wa_cur.astype(np.int64), brot=np.int64(7),
            )
            print(f"  [SAVED] {out_p}", flush=True)
        else:
            print("  [STOP] Refit did not restore feasibility on this step.", flush=True)
            break
    solver.close()
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
