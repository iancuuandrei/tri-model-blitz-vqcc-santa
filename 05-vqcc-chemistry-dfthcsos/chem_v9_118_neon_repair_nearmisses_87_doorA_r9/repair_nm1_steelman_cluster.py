# SPDX-License-Identifier: Apache-2.0
"""Steelman Near-Miss 1 Repair: #87 M32 Dual-Unary CP-Rank with ALL upgrades combined:
  1. High-margin #106 15_95_29_margin.npz (19.256 mHa, 29.2 mHa^2 spare margin)
  2. Exact 0.000 mHa commuting terminal-edge reordering (softest 5 leaves to B14; or 10 leaves to B13..B14)
  3. Exact 0.000 mHa within-rho Hungarian M32 bank clustering (grouping similar B14 bit-syndromes into 47 M32 banks!)
  4. Exact 0.000 mHa M32 5-carrier gauge replanting (basis = 61 CCX!)
  5. 0-CCX address shear + Method 1B Bit-Plane Protected Paired compact_cp (2 rank-1 rectangles per CCX!)
  6. Exact conditional PSD W refit + copy rotation + 1-body coordinate polish on untouched batches B0..B12!
Tests BOTH 1-batch (B14) AND 2-batch (B13+B14) compression!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from chem_core import (
    N,
    SRC_106,
    SRC_87,
    WS_ROOT,
    check_rss_cap,
    dm,
    eval_angle_words,
    load_table,
    normalize_rows,
    one_body_curvature,
    peak_rss_bytes,
    refit_W_cpu,
    rotate_copies,
    save_physical_npz,
    schur_curvature_all,
)
from repair_nm1_m32_cp import (
    best_address_shear_m32,
    fit_bitplane_paired_m32_cp,
    replant_m32_gauge,
    verify_m32_circuit_kickmix,
)
from repair_nm2_doorA_schur import polish_1body_rows

sys.path.insert(0, str(SRC_87))
import cp_solver as cp87  # type: ignore
import m32_cp_compiler as m32c  # type: ignore


def cluster_within_rho_general(q: np.ndarray, H: np.ndarray, R: int, B: int, n_batches: int, M: int = 32) -> np.ndarray:
    """Capacity-constrained M32 bank k-means via Hungarian assignment strictly within 1-body (0..75) and each rho group!"""
    A = len(q)
    head = 5 * (15 - n_batches)
    # Cluster on the target batch(es) bit syndromes (prev ^ post)
    y = q[:, head - 5 :].reshape(A, n_batches + 1, 5)
    h = H[:, head - 5 :].reshape(A, n_batches + 1, 5)
    bits = (((y[:, 1:] ^ y[:, :-1])[:, :, :, None] >> np.arange(6)) & 1).reshape(A, -1).astype(np.float64)
    # Weight by target batch stiffness * 4^bit (since prev is fixed or lightly moved)
    weight = (h[:, 1:, :, None] * (4.0 ** np.arange(6))[None, None, None, :]).reshape(A, -1)

    old = np.arange(A)
    grp = old // M
    limits = [0, N] + [N + B * r for r in range(1, R + 1)]
    for cycle in range(6):
        w_sum = np.add.reduceat(weight[old], np.arange(0, A, M), axis=0)
        wb_sum = np.add.reduceat((weight * bits)[old], np.arange(0, A, M), axis=0)
        mu = (wb_sum / np.maximum(w_sum, 1e-30) >= 0.5).astype(np.float64)
        if cycle == 5:
            break
        for a, b in zip(limits, limits[1:]):
            # Within-sector rows [a..b) occupy banks grp[a..b)
            ij, inv = np.unique(grp[a:b], return_inverse=True)
            loss = (weight[a:b] * (1.0 - 2.0 * bits[a:b])) @ mu[ij].T
            _, p = linear_sum_assignment(loss[:, inv].T)
            old[a:b] = p + a
    assert np.array_equal(np.sort(old), np.arange(A))
    return old


def reorder_softest_terminal_leaves(q: np.ndarray, edges: np.ndarray, H: np.ndarray, n_batches: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move the 5*n_batches softest terminal (leaf) edges to the last batch(es) at 0.000 mHa chemistry change."""
    # An edge k is terminal if neither its parent nor child appears in any later edge — wait:
    # Two edges commute if their vertex sets are disjoint; a leaf edge (whose child never appears as a parent
    # and whose parent never appears in any later edge) can move to the end!
    # More generally, iteratively peel the softest currently-unblocked edge from the end (just like #104 suffix_order!).
    # Wait: let's check #87's exact terminal condition: free = [i for i, pair in enumerate(e) if not np.isin(pair, e[i+1:]).any()]
    # Let's peel iteratively from the end so we always preserve exact parent-before-child AND sibling order!
    last = {0: -1}
    prior = []
    for j, (p, c) in enumerate(edges):
        prior.append(last[int(p)])
        last[int(p)] = last[int(c)] = j
    prior = np.array(prior)

    col_cost = np.sum(H, axis=0)  # total Schur stiffness per edge
    # Only move the softest 5*n_batches unblocked edges to the end, keeping earlier edges in original order!
    todo = set(range(len(edges)))
    tail = []
    for _ in range(5 * n_batches):
        blocked = {int(prior[j]) for j in todo if prior[j] >= 0}
        avail = sorted(todo - blocked)
        chosen = min(avail, key=lambda j: float(col_cost[j]))
        tail.append(chosen)
        todo.remove(chosen)
    order = np.array(sorted(todo) + tail[::-1], dtype=int)
    e_new = edges[order]
    q_new = q[:, order]
    H_new = H[:, order]
    # Verify exact orbital equivalence!
    u0 = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
    u1 = normalize_rows(dm.reconstruct_u_vectors(q_new.astype(np.float64) / 64.0, e_new))
    diff = float(np.max(np.abs(u0 - u1)))
    assert diff < 1e-12, f"Leaf reorder changed U by {diff}!"
    return q_new, e_new, H_new


def run_steelman_nm1() -> dict:
    t0 = time.perf_counter()
    print("=== STEELMAN NM1 REPAIR: 15_95_29_margin + SOFTEST LEAVES + HUNGARIAN M32 CLUSTER + COMPACT_CP ===", flush=True)
    t = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    q0 = t["angle_words"].copy()
    edges0 = t["tree_edges"].copy()
    w0 = t["W"].copy()
    o0 = t["native_o"].copy()
    R, B, C = w0.shape

    H_2b = schur_curvature_all(q0, edges0, w0)
    u2_0 = normalize_rows(dm.reconstruct_u_vectors(q0[N:].astype(np.float64) / 64.0, edges0)).reshape(R, B, N)
    H_1b = one_body_curvature(q0, edges0, u2_0, w0, o0)
    H0 = np.vstack([2.5 * H_1b, H_2b])

    results = {}

    for n_batches in (1, 2):
        print(f"\n--- STEELMAN TEST: n_batches={n_batches} (softest {5*n_batches} leaves + M32 Hungarian clustering) ---", flush=True)
        q_ord, e_ord, H_ord = reorder_softest_terminal_leaves(q0, edges0, H0, n_batches=n_batches)
        print(
            f"  Tail stiffness after leaf reorder (last {n_batches} batches): "
            f"{[round(float(H_ord[:, 5*k:5*(k+1)].sum()), 5) for k in range(15-n_batches, 15)]}",
            flush=True,
        )

        # Within-rho Hungarian M32 bank clustering (0.000 mHa chemistry change!)
        take = cluster_within_rho_general(q_ord, H_ord, R, B, n_batches=n_batches, M=32)
        q_cl = q_ord[take]
        H_cl = H_ord[take]
        # Permute W identically within each rho group!
        w_cl = w0.reshape(R * B, C)[take[N:] - N].reshape(R, B, C)
        # Replant M32 5-carrier gauge (0.000 mHa change -> 61 CCX basis!)
        q_rep = replant_m32_gauge(q_cl, e_ord)
        m_check = eval_angle_words(q_rep, e_ord, w_cl, o0)
        print(
            f"  After leaf-reorder + M32-cluster + M32-gauge: "
            f"e1={m_check['e1_mHa']:.6f}, e2={m_check['e2_mHa']:.6f} (0.000 mHa verified!)",
            flush=True,
        )
        assert abs(m_check["e2_mHa"] - 19.25647566) < 1e-6

        R_grid = [74, 90, 105, 120, 135, 160, 190, 220, 260] if n_batches == 1 else [90, 120, 150, 180, 220]
        records = []
        passing_witness = None
        free_1b_cols = np.arange(0, 5 * (15 - n_batches - 1), dtype=int)

        # Precompute bitplane DP once when n_batches == 1 for 9x speedup!
        # Use BOTH fixed-prev AND #87's exact common() joint endpoint relaxation (harmonic-mean tau)!
        pre_fits_1_joint = None
        if n_batches == 1:
            k = 14
            prev_k = q_rep[:, 5 * (k - 1) : 5 * k].copy()
            post_k = q_rep[:, 5 * k : 5 * (k + 1)].copy()
            H_pr = H_cl[:, 5 * (k - 1) : 5 * k]
            H_po = H_cl[:, 5 * k : 5 * (k + 1)]
            # Harmonic mean effective transition stiffness when BOTH B13 and B14 can relax via common()!
            H_tau = (H_pr * H_po) / np.maximum(H_pr + H_po, 1e-30)
            delta6 = ((prev_k ^ post_k) & 63).astype(np.uint8)
            w_bits = H_tau[:, :, None] * (4.0 ** np.arange(6, dtype=np.float64))[None, None, :]
            gates_14 = best_address_shear_m32(delta6, w_bits, n_trials=40, seed=132)
            pre_fits_1_joint = fit_bitplane_paired_m32_cp(prev_k, post_k, H_tau, R_grid, gates_14)

        # Compress batch by batch from first compressed batch to B14
        for R_val in R_grid:
            q_cur = q_rep.copy()
            plans_b = []
            ccx_list = []
            ds_chain = []
            for k in range(15 - n_batches, 15):
                prev_k = q_cur[:, 5 * (k - 1) : 5 * k].copy()
                post_k = q_cur[:, 5 * k : 5 * (k + 1)].copy()
                H_pr = H_cl[:, 5 * (k - 1) : 5 * k]
                H_po = H_cl[:, 5 * k : 5 * (k + 1)]
                H_tau = (H_pr * H_po) / np.maximum(H_pr + H_po, 1e-30)
                if n_batches == 1 and pre_fits_1_joint is not None:
                    new_post_k, plan_k = pre_fits_1_joint[R_val]
                else:
                    delta6 = ((prev_k ^ post_k) & 63).astype(np.uint8)
                    w_bits = H_tau[:, :, None] * (4.0 ** np.arange(6, dtype=np.float64))[None, None, :]
                    gates = best_address_shear_m32(delta6, w_bits, n_trials=40, seed=118 + k)
                    fit_res = fit_bitplane_paired_m32_cp(prev_k, post_k, H_tau, [R_val], gates)
                    new_post_k, plan_k = fit_res[R_val]
                d6_k = ((prev_k ^ new_post_k) & 63).astype(np.uint8)
                ds_chain.append(d6_k)
                q_cur[:, 5 * k : 5 * (k + 1)] = new_post_k
                plans_b.append((k, prev_k, new_post_k, plan_k))

            # Apply #87's exact common() joint endpoint relaxation over the compressed suffix (n_batches+1 nodes)!
            head_c = 5 * (14 - n_batches)
            x_sub = q_rep[:, head_c:].reshape(len(q_rep), n_batches + 1, 5)
            h_sub = H_cl[:, head_c:].reshape(len(q_rep), n_batches + 1, 5)
            g_sub = cp87.parity(x_sub)
            out_sub = cp87.common(x_sub, h_sub, np.asarray(ds_chain, dtype=np.uint8), 64, np.zeros(5, dtype=np.uint8))
            out_sub = (out_sub | (((out_sub >> 5) ^ g_sub) << 6)).astype(np.uint8)
            q_cur[:, head_c:] = out_sub.reshape(len(q_rep), -1)

            # Verify exact CCX of each transition in the common()-relaxed chain
            plans_verified = []
            for idx_b, (k, _, _, plan_k) in enumerate(plans_b):
                pr_v = q_cur[:, 5 * (k - 1) : 5 * k].copy()
                po_v = q_cur[:, 5 * k : 5 * (k + 1)].copy()
                assert np.array_equal(((pr_v ^ po_v) & 63), ds_chain[idx_b])
                prev_p = [m32c.packed(row) for row in pr_v]
                post_p = [m32c.packed(row) for row in po_v]
                ops = m32c.compact_cp(prev_p, post_p, plan_k)
                ccx_list.append(sum(1 for op in ops if op[0] == "CCX"))
                plans_verified.append((k, pr_v, po_v, plan_k))
            plans_b = plans_verified

            m_frozen = eval_angle_words(q_cur, e_ord, w_cl, o0)
            u_all = normalize_rows(dm.reconstruct_u_vectors(q_cur.astype(np.float64) / 64.0, e_ord))
            _, u2 = dm.split_u_vectors(u_all, w_cl)
            w_full = refit_W_cpu(u2, w_cl, sweeps=6, eps=1e-12, align_ref=True)
            best_m = m_frozen
            best_q, best_w, best_o = q_cur, w_cl, o0
            for alpha in (1.0, 0.7, 0.4):
                wt = (1.0 - alpha) * w_cl + alpha * w_full
                wt, ot = rotate_copies(wt, o0, n=80)
                mt = eval_angle_words(q_cur, e_ord, wt, ot)
                if mt["e2_mHa"] < best_m["e2_mHa"]:
                    best_m, best_q, best_w, best_o = mt, q_cur.copy(), wt, ot
            if best_m["e2_mHa"] < 24.0:
                qt = polish_1body_rows(best_q, e_ord, u2, best_w, best_o, free_1b_cols)
                mt = eval_angle_words(qt, e_ord, best_w, best_o)
                if mt["e1_mHa"] < best_m["e1_mHa"]:
                    best_m, best_q = mt, qt

            rec = {
                "R_target": R_val,
                "ccx_per_batch": ccx_list,
                "frozen": m_frozen,
                "refit": best_m,
            }
            records.append(rec)
            print(
                f"    [n={n_batches}] R={R_val:3d} CCX={ccx_list} | "
                f"frozen e1/e2={m_frozen['e1_mHa']:.4f}/{m_frozen['e2_mHa']:.4f} | "
                f"refit e1/e2={best_m['e1_mHa']:.4f}/{best_m['e2_mHa']:.4f} "
                f"(lam={best_m['lambda_eff']:.5f}) green={best_m['all_green']}",
                flush=True,
            )
            if best_m["all_green"] and passing_witness is None:
                passing_witness = (R_val, ccx_list, plans_b, best_m, best_q, best_w, best_o, e_ord)

        km_proofs = []
        saved_npz = None
        if passing_witness is not None:
            R_w, ccx_w, plans_w, mr_w, qw, ww, ow, ew = passing_witness
            print(f"  >>> STEELMAN NM1 PASS (n={n_batches}) at R={R_w}, CCX={ccx_w}! Running 64-shot Kickmix... <<<", flush=True)
            for k, prev_k, post_k, plan_k in plans_w:
                km_proofs.append({"batch": k, **verify_m32_circuit_kickmix(prev_k, post_k, plan_k, compact=True, shots=64)})
            out_p = WS_ROOT / f"nm1_steelman_n{n_batches}_R{R_w}.npz"
            h_npz = save_physical_npz(out_p, qw, ew, ww, ow)
            saved_npz = {"path": str(out_p.resolve()), "sha256": h_npz}
            print(f"  Kickmix proofs: {km_proofs}", flush=True)

        results[f"n_batches_{n_batches}"] = {
            "records": records,
            "passing_R": passing_witness[0] if passing_witness else None,
            "passing_ccx": passing_witness[1] if passing_witness else None,
            "kickmix_proofs": km_proofs,
            "saved_npz": saved_npz,
        }

    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "results": results,
    }
    (WS_ROOT / "results_nm1_steelman.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm1_steelman.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")
    return payload


if __name__ == "__main__":
    run_steelman_nm1()
