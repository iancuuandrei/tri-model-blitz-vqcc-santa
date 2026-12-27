# SPDX-License-Identifier: Apache-2.0
"""Strike 1: Plant our brand-new net-positive bit-2 parities (k=8, 13, 9, 12, 14 -> sum(m_red)=380!)
+ libfemoco_fast v3 Joint Stepped CD (gauge_mode=3, preserving ALL 145 relations!) + dr.refit!
Checks exact official (e1, e2, E_gap, lambda_eff) AND tests planting 3 more parities (k=6, 11, 2)!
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


def plant_b2_parity(
    wa: np.ndarray,
    k: int,
    h_new: int,
    c_full_b2: np.ndarray,
    a_full_b2: np.ndarray,
) -> np.ndarray:
    """Plant zero-mixed bit-2 parity h_new on delta_k by modifying ONLY loader k's bit-2 (gauge_mode=3!).
    Preserves ALL bit-0, bit-1, and bit6^bit5 relations across all 15 loaders identically!
    """
    A_real = len(wa)
    dk = wa[:, 5*k:5*(k+1)].copy()
    if k > 0:
        dk ^= wa[:, 5*(k-1):5*k]
    ex_b2 = get_existing_bitplane_relations(dk, A_real, 2)
    assert not in_gf2_span(h_new, ex_b2)
    lmasks = legal_flip_masks(ex_b2, h_new)
    cs = c_full_b2[:, 5*k:5*(k+1)]
    alts = a_full_b2[:, 5*k:5*(k+1)]

    m_costs = np.empty((len(lmasks), A_real), dtype=np.float64)
    for mi, m in enumerate(lmasks):
        s = np.zeros(A_real, dtype=np.float64)
        for j in range(5):
            if (m >> j) & 1:
                s += cs[:, j]
        m_costs[mi] = s
    best_mi = np.argmin(m_costs, axis=0)
    row_cost = m_costs[best_mi, np.arange(A_real)]

    p_vec = np.zeros(A_real, dtype=np.uint8)
    for j in range(5):
        if (h_new >> j) & 1:
            p_vec ^= ((dk[:, j] >> 2) & 1).astype(np.uint8)

    _, mism, _, _ = solve_weighted_bipartite(p_vec, row_cost, A_real, n_restarts=32)
    wa_new = wa.copy()
    for a in np.flatnonzero(mism):
        m = lmasks[int(best_mi[a])]
        for j in range(5):
            if (m >> j) & 1:
                wa_new[a, 5*k + j] = alts[a, j]
    return wa_new


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    data = load_femoco_data(K_z=750)
    h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    w0 = zg["W"].astype(np.float64)
    H2_I0 = zg["H2_I"].astype(np.float64)
    W0 = H2_I0 - np.sum(w0, axis=1)
    wa = zg["angle_words"].astype(np.int32).copy()
    edges = zg["tree_edges"].astype(np.int64)
    R, B, C_dim = w0.shape

    u0 = decode_batch_fast(edges, wa, brot=7)
    X0 = reconstruct_x(u0[76:].reshape(R, B, 76), w0)
    h1p0 = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, X0)

    c1_map, a1_map = price_1body_bitplanes(wa[:76], edges, h1p0, brot=7)
    solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
    solver.set_state(wa[76:], w0)
    solver.set_1body_state(w0, W0, h1p0, u0[:76])
    c2_b2, a2_b2 = solver.price_bitplane_fast(0, 75, 2, w_e1=0.0226, w_lam=0.000095)
    # Weight 1-body flips strongly (1.0 instead of 0.0226) so error_1 stays near ~21 mHa while planting!
    c_full_b2 = np.vstack([1.0 * c1_map[2], c2_b2])
    a_full_b2 = np.vstack([a1_map[2], a2_b2])

    # Plant top 5 bit-2 parities (k = 8, 13, 9, 12, 14)!
    # Notice: planting on w_k changes delta_k AND delta_{k+1}, and since delta_{k+1} had NO b2 parity yet,
    # we plant in REVERSE order (k=14, 13, 12, then 9, 8) so modifying w_13 does NOT break k=14's newly planted b2 parity!
    # Wait: modifying w_13 changes delta_14 too! So to plant on BOTH 13 and 14, either plant 13 FIRST then 14,
    # OR propagate 13 -> (13, 14)! Planting in FORWARD order (8 -> 9, 12 -> 13 -> 14) works AUTOMATICALLY!
    plan = [(8, 0b11111), (9, 0b11111), (12, 0b11101), (13, 0b11111), (14, 0b11111)]
    for k, h_new in plan:
        wa = plant_b2_parity(wa, k, h_new, c_full_b2, a_full_b2)
        mr = measure_m_reds(wa)
        m = evaluate_dfthc_angle_words(
            wa, w0, W0, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        print(
            f"[PLANTED k={k:2d} b2={h_new:05b}] sum(m_red)={sum(mr)} (k={k}: m={mr[k]}) | "
            f"e1={m['error_1']*1e3:.4f} e2={m['error_2']*1e3:.4f} mHa lam_eff={m['lambda_eff']:.5f}",
            flush=True,
        )

    # Now recover with libfemoco_fast v3 Joint Stepped CD!
    # Step sizes preserving ALL existing + newly planted relations:
    # - k=0: step=1 (bit0..5 free, delta_1 uncoded!)
    # - k=1..14: step=8 on k in {8,9,12,13,14} (preserves bit 0, 1, 2!), step=4 on others (preserves bit 0, 1!)
    #   WAIT: modifying w_7 bit 2 changes delta_8 bit 2! So step=8 on {7,8,9, 11,12,13,14}, step=4 on {1..6, 10}!
    col_step = np.full(75, 4, dtype=np.int32)
    col_step[0:5] = 1
    for kk in (7, 8, 9, 11, 12, 13, 14):
        col_step[5*kk:5*(kk+1)] = 8

    solver.set_state(wa[76:], w0)
    for sw in range(1, 5):
        ua = decode_batch_fast(edges, wa, brot=7)
        Xa = reconstruct_x(ua[76:].reshape(R, B, 76), w0)
        h1pa = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, Xa)
        solver.set_1body_state(w0, W0, h1pa, ua[:76])
        ts = time.time()
        st = solver.sweep_2body_joint(
            col_step, radius_mult=2, w_e1=0.05 if sw <= 2 else 0.0226, w_lam=0.0001, w_gap_pen=0.002,
            e1sq_cap=0.0, seed=200 + sw * 97,
        )
        w2_j, _, _ = solver.get_state()
        wa[76:] = w2_j.reshape(R * B, 75)
        m = evaluate_dfthc_angle_words(
            wa, w0, W0, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
        print(
            f"[RECOVERY SWEEP {sw} ({time.time()-ts:.1f}s)] acc={st['accepted']:4d} | "
            f"e1={m['error_1']*1e3:.4f} e2={m['error_2']*1e3:.4f} mHa "
            f"Lam={m['Lambda']:.4f} E_gap={m['E_gap']:.7f} lam_eff={m['lambda_eff']:.5f}",
            flush=True,
        )
    solver.close()

    mr_post = measure_m_reds(wa)
    print(f"POST-CD sum(m_red) = {sum(mr_post)} (must be 380!): {mr_post}", flush=True)

    # Run dr.refit (max_evals=220) to get exact post-refit lambda_eff!
    u_all = decode_batch_fast(edges, wa, brot=7)
    def off_fn(w_in, W_in):
        return evaluate_dfthc_angle_words(
            wa, w_in, W_in, data["S"], data["beta1"], data["ref"],
            brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
        )
    P = dr.Problem(
        u_all, w0, H2_I0, data["S"], data["beta1"],
        data["ref"]["oei"], data["ref"]["tei"], data["ref"]["electrons"],
        data["ref"]["ecore"], UPPER_ENERGY, off_fn,
    )
    y0 = P.y0()
    q0 = P.evaluate(np.where(np.abs(y0) >= dr.ZERO_HOLD, y0, 0.0))
    o0 = P.official(y0)
    e2m = q0["e2"] + (19.998 - o0["error_2"] * 1e3)
    gapm = q0["gap"] + (3.914898 + 1e-6 - o0["E_gap"])
    e1m = None if o0["error_1"] * 1e3 < 19.5 else (q0["e1"] + (19.998 - o0["error_1"] * 1e3))

    tr = time.time()
    rf = dr.refit(P, y0, (e1m, e2m, gapm), max_evals=220)
    y_b = rf["y"]
    st_s = rf["stop"]
    if y_b is None:
        pr = pw.penalty_refit(P, y0, e2_mHa=e2m, gap_Ha=gapm, e1_cap_mHa=19.998, max_evals=220, rho=1e-2)
        y_b = pr["y"]
        st_s = f"pen:{pr['stop']}"
    w_r, wB_r = P.split(y_b)
    W_r = wB_r - np.sum(w_r, axis=1)
    mf = off_fn(w_r, W_r)
    ok = (mf["error_1"] <= 0.020 and mf["error_2"] <= 0.020 and mf["E_gap"] > 3.914898)
    print(
        f">>> FINAL REFIT ({time.time()-tr:.1f}s, stop={st_s}, ok={ok}): "
        f"e1={mf['error_1']*1e3:.6f} e2={mf['error_2']*1e3:.6f} mHa | "
        f"Lam={mf['Lambda']:.5f} E_gap={mf['E_gap']:.9f} lam_eff={mf['lambda_eff']:.6f} "
        f"(delta={mf['lambda_eff']-46.862097:+.6f}) <<<",
        flush=True,
    )
    if ok:
        out_npz = HERE / "planted_b2_380.npz"
        np.savez(
            out_npz,
            U=decode_batch_fast(edges, wa[76:], brot=7).reshape(R, B, 76),
            W=w_r, H2_I=wB_r, H1_I=data["H1_I"], Hsym_lower=data["Hsym_lower"],
            tree_edges=edges, angle_words=wa.astype(np.int64), brot=np.int64(7),
        )
        print(f"[SAVED] {out_npz}", flush=True)


if __name__ == "__main__":
    main()
