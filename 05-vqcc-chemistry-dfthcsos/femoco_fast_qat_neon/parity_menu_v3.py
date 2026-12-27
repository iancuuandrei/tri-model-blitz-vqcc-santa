# SPDX-License-Identifier: Apache-2.0
"""Exact Chain-Consistent Zero-Mixed Parity Menu & Planter using libfemoco_fast v3!

Computes the EXACT KKT-weighted cost (both 1-body rows 0..75 and 2-body rows 76..1218)
of EVERY candidate new zero-mixed linear parity relation (bit 0, bit 1, bit 2) across all
15 loaders of guarded.npz, using:
  - Exact coset-leader masks preserving ALL existing zero-mixed relations on delta_k
  - Exact chain propagation (k..k_end) preserving ALL downstream delta_{k+1..k_end}
  - Exact 2-block bipartite coordinate descent (20 restarts) for optimal g_lo(l) ^ g_hi(h)!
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
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for _p in (str(HERE), str(VERIFIERS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dfthcsos.scoreinfra.dfthc_math import (
    build_h1_prime,
    evaluate_dfthc_angle_words,
    reconstruct_u_vectors,
    reconstruct_x,
)
from dfthcsos.scoreinfra.reference import UPPER_ENERGY
from fast_solver_engine import load_femoco_data
from femoco_fast import FemocoFastSolver, decode_batch_fast
from general_fullxor_compiler import find_exact_output_basis


def get_existing_bitplane_relations(delta_k: np.ndarray, A_real: int, bit_b: int) -> list[int]:
    """Return a GF(2) basis of 5-bit masks h in 1..31 such that parity(delta_k, h, bit_b) is zero-mixed."""
    bits = ((delta_k >> bit_b) & 1).astype(np.uint8)  # (A_real, 5)
    L = 16
    H = math.ceil(A_real / L)
    diffs = []
    for h in range(1, H):
        l_max = L if 16 * (h + 1) <= A_real else (A_real - 16 * h)
        base_h = 16 * h
        for l in range(1, l_max):
            diffs.append(bits[base_h + l] ^ bits[base_h] ^ bits[l] ^ bits[0])
    D = np.asarray(diffs, dtype=np.uint8)  # (N_mix, 5)
    # Find all h in 1..31 with (D @ bits(h)) % 2 == 0!
    null_masks = []
    for h in range(1, 32):
        vec = np.zeros(D.shape[0], dtype=np.uint8)
        for j in range(5):
            if (h >> j) & 1:
                vec ^= D[:, j]
        if not vec.any():
            null_masks.append(h)
    # Extract GF(2) basis of null_masks
    basis = []
    piv: dict[int, int] = {}
    for h in null_masks:
        v = h
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                basis.append(h)
                break
    return basis


def in_gf2_span(vec: int, basis: list[int]) -> bool:
    piv: dict[int, int] = {}
    for b in basis:
        v = b
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    v = vec
    while v:
        p = v.bit_length() - 1
        if p in piv:
            v ^= piv[p]
        else:
            return False
    return True


def legal_flip_masks(existing_basis: list[int], h_new: int) -> list[int]:
    """All 5-bit masks m in 1..31 orthogonal to existing_basis and having odd dot with h_new."""
    out = []
    for m in range(1, 32):
        if (m & h_new).bit_count() % 2 != 1:
            continue
        if all((m & b).bit_count() % 2 == 0 for b in existing_basis):
            out.append(m)
    # Sort by popcount ascending
    out.sort(key=lambda x: (x.bit_count(), x))
    return out


def price_1body_bitplanes(
    words1: np.ndarray, edges: np.ndarray, h1_prime: np.ndarray, brot: int = 7
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Exact delta(e1^2) for single-entry bit_b flips on 1-body rows 0..75 (gauge_mode=3: preserve b6^b5!)."""
    ev, V = np.linalg.eigh(h1_prime)
    u1 = decode_batch_fast(edges, words1, brot=brot)
    u1 = u1 / np.linalg.norm(u1, axis=1, keepdims=True)
    qi, ii = linear_sum_assignment(-np.abs(u1 @ V))
    ev_m = np.empty_like(ev)
    ev_m[qi] = ev[ii]
    h1_qrom = np.einsum("j,jp,jq->pq", ev_m, u1, u1, optimize=True)
    R1 = h1_qrom - h1_prime
    mod = 1 << brot

    costs: dict[int, np.ndarray] = {}
    alts: dict[int, np.ndarray] = {}
    for bit_b in (0, 1, 2):
        step = 1 << bit_b
        cb = np.zeros((76, 75), dtype=np.float64)
        ab = words1.copy()
        for row in range(76):
            lam = ev_m[row]
            if abs(lam) < 1e-12:
                # Choose any legal flip (0 cost)
                for col in range(75):
                    cw = int(words1[row, col])
                    b65 = ((cw >> 6) ^ (cw >> 5)) & 1
                    for d in (-1, 1):
                        wn = (cw + d * step) & (mod - 1)
                        if (((wn >> 6) ^ (wn >> 5)) & 1) == b65:
                            ab[row, col] = wn
                            break
                continue
            u_old = u1[row]
            Rwo = R1 - lam * np.outer(u_old, u_old)
            q_old = float(lam * (u_old @ (Rwo @ u_old)))
            w_try = []
            meta = []
            for col in range(75):
                cw = int(words1[row, col])
                b65 = ((cw >> 6) ^ (cw >> 5)) & 1
                for d in (-1, 1):
                    wn = (cw + d * step) & (mod - 1)
                    if (((wn >> 6) ^ (wn >> 5)) & 1) == b65:
                        wr = words1[row].copy()
                        wr[col] = wn
                        w_try.append(wr)
                        meta.append((col, wn))
            U_try = decode_batch_fast(edges, np.asarray(w_try, dtype=np.int32), brot=brot)
            # delta(e1^2) = 2 * lam * (u_new^T Rwo u_new - u_old^T Rwo u_old)
            q_new = lam * np.einsum("kp,pq,kq->k", U_try, Rwo, U_try, optimize=True)
            de1sq = 2.0 * (q_new - q_old)
            best_c = np.full(75, 1e30, dtype=np.float64)
            best_w = words1[row].copy()
            for idx, (col, wn) in enumerate(meta):
                val = max(0.0, float(de1sq[idx]))
                if val < best_c[col]:
                    best_c[col] = val
                    best_w[col] = wn
            cb[row] = best_c
            ab[row] = best_w
        costs[bit_b] = cb
        alts[bit_b] = ab
    return costs, alts


def solve_weighted_bipartite(parity_vec: np.ndarray, row_cost: np.ndarray, A_real: int, n_restarts: int = 24):
    """Find g_lo[16], g_hi[77] in {0,1} minimizing sum_{a < A_real} row_cost[a] * (parity[a] ^ g_lo[a&15] ^ g_hi[a>>4])."""
    L = 16
    H = math.ceil(A_real / L)
    P = np.zeros((H, L), dtype=np.int8)
    C = np.zeros((H, L), dtype=np.float64)
    for a in range(A_real):
        P[a >> 4, a & 15] = int(parity_vec[a])
        C[a >> 4, a & 15] = float(row_cost[a])
    # Signed weights: S[h, l] = C[h, l] * (1 - 2*P[h, l]) -> minimize sum C * mismatch
    # Equivalent to maximize sum_h,l C[h,l] * s_h * s_l * (1 - 2*P[h,l]) where s in {+1, -1}!
    W_sgn = C * (1.0 - 2.0 * P)
    rng = np.random.default_rng(12345)
    best_tot = math.inf
    best_glo = None
    best_ghi = None
    tot_C = float(C.sum())

    for r in range(n_restarts):
        if r == 0:
            s_lo = np.ones(L, dtype=np.float64)
        else:
            s_lo = rng.choice([-1.0, 1.0], size=L)
        for _ in range(25):
            # Best s_hi given s_lo
            proj_hi = W_sgn @ s_lo
            s_hi_new = np.where(proj_hi >= 0.0, 1.0, -1.0)
            proj_lo = W_sgn.T @ s_hi_new
            s_lo_new = np.where(proj_lo >= 0.0, 1.0, -1.0)
            if np.array_equal(s_lo_new, s_lo):
                s_hi = s_hi_new
                break
            s_lo = s_lo_new
            s_hi = s_hi_new
        score = float(s_hi @ (W_sgn @ s_lo))
        cost = 0.5 * (tot_C - score)
        if cost < best_tot:
            best_tot = cost
            best_glo = (s_lo < 0.0).astype(np.uint8)
            best_ghi = (s_hi < 0.0).astype(np.uint8)
    # Build mismatch mask on 0..A_real-1
    xs_lo = np.arange(A_real) & 15
    xs_hi = np.arange(A_real) >> 4
    mismatch = (parity_vec ^ best_glo[xs_lo] ^ best_ghi[xs_hi]).astype(bool)
    return float(row_cost[mismatch].sum()), mismatch, best_glo, best_ghi


def main():
    t0 = time.time()
    data = load_femoco_data(K_z=750)
    h1_thc = data["ref"]["oei"] - 0.5 * np.einsum("prrq->pq", data["ref"]["tei"])
    zg = np.load(BASE / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
    w0 = zg["W"].astype(np.float64)
    H2_I0 = zg["H2_I"].astype(np.float64)
    W0 = H2_I0 - np.sum(w0, axis=1)
    words0 = zg["angle_words"].astype(np.int32)
    edges = zg["tree_edges"].astype(np.int64)
    R, B, C_dim = w0.shape
    A_real = words0.shape[0]

    u_all0 = decode_batch_fast(edges, words0, brot=7)
    X0 = reconstruct_x(u_all0[76:].reshape(R, B, 76), w0)
    h1p0 = build_h1_prime(h1_thc, data["S"], data["beta1"], data["ref"]["electrons"], W0, X0)
    m0 = evaluate_dfthc_angle_words(
        words0, w0, W0, data["S"], data["beta1"], data["ref"],
        brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    e2_0 = m0["error_2"]
    e2_sq0 = e2_0 * e2_0

    # Price 1-body (0.1s) and 2-body (15s) for bit 0, 1, 2!
    c1_map, a1_map = price_1body_bitplanes(words0[:76], edges, h1p0, brot=7)
    solver = FemocoFastSolver(R, B, C_dim, edges, data["G"], brot=7, gauge_mode=3, num_threads=2)
    solver.set_state(words0[76:], w0)
    solver.set_1body_state(w0, W0, h1p0, u_all0[:76])
    c2_map = {}
    a2_map = {}
    for b in (0, 1, 2):
        tb = time.time()
        c2_map[b], a2_map[b] = solver.price_bitplane_fast(0, 75, b, w_e1=0.0226, w_lam=0.000095)
        print(f"Priced bit {b} in {time.time()-tb:.2f}s", flush=True)
    solver.close()

    # Combine into full (1219, 75) KKT cost (e2^2 equivalent: 1-body weighted by 0.0226!)
    c_full = {}
    for b in (0, 1, 2):
        c_full[b] = np.vstack([0.0226 * c1_map[b], c2_map[b]])

    # Chains of guarded.npz:
    # Bit 0 chains (end right before next uncoded loader): [0], [1,2,3,4], [5,6], [7,8,9,10], [11,12,13,14]
    chain_end = {
        0: 0,
        1: 4, 2: 4, 3: 4, 4: 4,
        5: 6, 6: 6,
        7: 10, 8: 10, 9: 10, 10: 10,
        11: 14, 12: 14, 13: 14, 14: 14,
    }

    # Build COMPLETE RANKED MENU of ALL legal (k, bit_b, h_new) single-parity drops!
    menu = []
    for k in range(1, 15):
        dk = words0[:, 5*k:5*(k+1)].copy()
        dk ^= words0[:, 5*(k-1):5*k]
        for b in (0, 1, 2):
            ex_basis = get_existing_bitplane_relations(dk, A_real, b)
            if len(ex_basis) >= 5:
                continue  # All 5 bits of plane b already zero-mixed!
            # Determine chain propagation range:
            # For b==2, NO loader has existing b==2 relations -> ONLY touch loader k (1 loader, zero chain!)
            # Wait: touching w_k changes delta_k AND delta_{k+1}, which is fine for b==2 since delta_{k+1} has no b==2 rels!
            # For b==0 or b==1, propagate through chain_end[k] so downstream delta_{k+1..end} are 100% invariant!
            k_end = k if b == 2 else chain_end[k]
            chain_ks = list(range(k, k_end + 1))

            # Sum per-row per-j cost across chain_ks
            chain_c = sum(c_full[b][:, 5*kk:5*(kk+1)] for kk in chain_ks)  # (1219, 5)

            # Evaluate all 31 candidate masks h_new not in span(ex_basis)
            best_for_kb = None
            for h_new in range(1, 32):
                if in_gf2_span(h_new, ex_basis):
                    continue
                lmasks = legal_flip_masks(ex_basis, h_new)
                if not lmasks:
                    continue
                # For each row a, min over m in lmasks of sum_{j in m} chain_c[a, j]
                m_costs = np.empty((len(lmasks), A_real), dtype=np.float64)
                for mi, m in enumerate(lmasks):
                    s = np.zeros(A_real, dtype=np.float64)
                    for j in range(5):
                        if (m >> j) & 1:
                            s += chain_c[:, j]
                    m_costs[mi] = s
                row_cost = m_costs.min(axis=0)
                # Current parity of delta_k under h_new on bit b
                p_vec = np.zeros(A_real, dtype=np.uint8)
                for j in range(5):
                    if (h_new >> j) & 1:
                        p_vec ^= ((dk[:, j] >> b) & 1).astype(np.uint8)
                tot_df2, mism, _, _ = solve_weighted_bipartite(p_vec, row_cost, A_real, n_restarts=16)
                de2_mHa = (math.sqrt(e2_sq0 + max(0.0, tot_df2)) - e2_0) * 1e3
                cand = (de2_mHa, k, b, h_new, len(ex_basis), k_end, int(mism.sum()), int(mism[:76].sum()))
                if best_for_kb is None or de2_mHa < best_for_kb[0]:
                    best_for_kb = cand
            if best_for_kb is not None:
                menu.append(best_for_kb)

    menu.sort(key=lambda x: x[0])
    print(f"\n=== TOP 35 CHEAPEST ZERO-MIXED PARITY DROPS (EACH DROPS m_red BY -1 -> ~-7 CCX/pass = -266k units!) ===")
    print(f"    (Break-even at 0% CD recovery is ~1.07 mHa; with 60% CD recovery, break-even is ~2.5 mHa!)")
    print(" rank | k  | bit | h_new | ex | chain | n_flip(1b) | raw_de2_mHa | raw_kkt_units | net_units_est")
    for idx, (de2, k, b, h_new, nex, ke, nf, nf1) in enumerate(menu[:35], 1):
        kkt_u = de2 * 1e3 * 247.92
        net_u = 7.0 * 37958.3 - kkt_u
        print(
            f"  {idx:2d}  | {k:2d} |  b{b} | {h_new:05b} |  {nex} | {k:2d}..{ke:2d} | {nf:4d} ({nf1:2d})  | "
            f"{de2:11.4f} | {kkt_u:13,.0f} | {net_u:+13,.0f}",
            flush=True,
        )
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
