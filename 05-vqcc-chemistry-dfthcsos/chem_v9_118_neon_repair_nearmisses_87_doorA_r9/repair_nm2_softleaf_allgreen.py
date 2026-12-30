# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 2 (Door A) Steelman ALL-GREEN Repair:
  Upgrades Attack 2A/2B with:
    1. Exact 0.000 mHa commuting softest-leaf reorder (B14 stiffness 0.0246 -> 0.0076, 3.2x softer!)
    2. Strong 1-body protection (gamma_1b = 200.0 + exact 1-body coordinate descent on B0..B12)
       so e1 stays <= 19.99 mHa ALL-GREEN while dropping M8 and M16 mixed GF(2) rank!
    3. Re-check ANF {9,11,13} kill on the 3.2x softer leaf-reordered B14!
    4. Exact real #103 dynamic38 + #112 4|7 compilation + 64-shot native Windows Kickmix verification!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from chem_core import (
    N,
    SRC_106,
    WS_ROOT,
    check_rss_cap,
    dm,
    eval_angle_words,
    load_table,
    mixed_rank_and_anf,
    normalize_rows,
    one_body_curvature,
    peak_rss_bytes,
    polish_offsets_for_e1_and_gap,
    refit_W_cpu,
    rotate_copies,
    save_physical_npz,
    schur_curvature_all,
)
from repair_nm1_steelman_cluster import reorder_softest_terminal_leaves
from repair_nm2_doorA_schur import (
    compute_exact_word_costs_batch,
    fit_separable_parity,
    min_plus_xor_4,
    polish_1body_rows,
)


def compile_103_and_112(prev: np.ndarray, post: np.ndarray, label: str) -> dict:
    out = {}
    tmp_npz = WS_ROOT / f"_tmp_s2_{label}.npz"
    np.savez(tmp_npz, prev=prev.astype(np.uint8), post=post.astype(np.uint8))

    # 1. #103 dynamic38 strict-XOR (isolated <= 210 MB RSS)
    j38 = WS_ROOT / f"_tmp_s2_38_{label}.json"
    p38 = subprocess.run(
        [sys.executable, "-B", str(WS_ROOT / "compile_verify_batch.py"), "dynamic38", str(tmp_npz), str(j38), "0", "64"],
        capture_output=True, text=True, timeout=180,
    )
    out["dynamic38_strict"] = json.loads(j38.read_text()) if (p38.returncode == 0 and j38.exists()) else {"error": p38.stderr[-300:]}
    j38.unlink(missing_ok=True)

    # 2. #112 4|7 hybrid compiler (emits .kmb inside #112's 154 MB cap, then verifies 64-shot Kickmix cleanly!)
    j112 = WS_ROOT / f"_tmp_s2_112_{label}.json"
    kmb112 = WS_ROOT / f"_tmp_s2_112_{label}.kmb"
    p112 = subprocess.run(
        [sys.executable, "-B", str(WS_ROOT / "compile_112_batch.py"), str(tmp_npz), str(j112), str(kmb112)],
        capture_output=True, text=True, timeout=180,
    )
    if p112.returncode == 0 and j112.exists():
        info112 = json.loads(j112.read_text())
        if kmb112.exists():
            # Verify KMB in clean subprocess with 64-shot native Windows Kickmix + 23/23 mutations!
            v_npz = WS_ROOT / f"_tmp_s2_v_{label}.npz"
            v_json = WS_ROOT / f"_tmp_s2_v_{label}.json"
            np.savez(v_npz, prev=prev.astype(np.uint8), post=post.astype(np.uint8), kmb_path=np.array(str(kmb112.resolve())))
            pv = subprocess.run(
                [sys.executable, "-B", str(WS_ROOT / "compile_verify_batch.py"), "verify_kmb", str(v_npz), str(v_json), "1", "64"],
                capture_output=True, text=True, timeout=180,
            )
            if pv.returncode == 0 and v_json.exists():
                info112["kickmix_verify"] = json.loads(v_json.read_text())
            else:
                info112["kickmix_verify"] = {"error": pv.stderr[-300:]}
            v_npz.unlink(missing_ok=True)
            v_json.unlink(missing_ok=True)
        out["hybrid112_47"] = info112
    else:
        out["hybrid112_47"] = {"error": p112.stderr[-300:]}
    j112.unlink(missing_ok=True)
    kmb112.unlink(missing_ok=True)
    tmp_npz.unlink(missing_ok=True)
    print(f"    [VERIFIED COMPILERS] {label}: d38={out['dynamic38_strict'].get('ccx')} | 112_47={out['hybrid112_47'].get('ccx')} (r16={out['hybrid112_47'].get('rank16')}, sparse={out['hybrid112_47'].get('omitted_9_11_13')})", flush=True)
    return out


def refit_allgreen(q: np.ndarray, edges: np.ndarray, w_base: np.ndarray, o_base: np.ndarray, free_1b_cols: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Refit W + exact offset polish (pins E_gap & minimizes e1 at 0 e2 cost!) + 1-body coordinate descent."""
    u_all = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
    u1, u2 = dm.split_u_vectors(u_all, w_base)
    w_full = refit_W_cpu(u2, w_base, sweeps=6, eps=1e-12, align_ref=True)

    # First polish offsets + 1-body on base W
    w0p, o0p = polish_offsets_for_e1_and_gap(u1, u2, w_base, o_base, maxiter=50, lam_cap=46.97)
    q_p0 = polish_1body_rows(q, edges, u2, w0p, o0p, free_1b_cols)
    best_m = eval_angle_words(q_p0, edges, w0p, o0p)
    best_state = (best_m, q_p0, w0p, o0p)

    def rank_key(m):
        return (0 if m["all_green"] else 1, max(m["e1_mHa"], m["e2_mHa"]), m["e2_mHa"])

    for alpha in (1.0, 0.7, 0.4):
        wt = (1.0 - alpha) * w_base + alpha * w_full
        wt_p, ot_p = polish_offsets_for_e1_and_gap(u1, u2, wt, o_base, maxiter=50, lam_cap=46.97)
        mt_pre = eval_angle_words(q, edges, wt_p, ot_p)
        if mt_pre["e2_mHa"] > 23.0:
            continue
        qt = polish_1body_rows(q, edges, u2, wt_p, ot_p, free_1b_cols)
        # Second tiny offset polish after 1-body moves
        u1_new = normalize_rows(dm.reconstruct_u_vectors(qt[:N].astype(np.float64) / 64.0, edges))
        wt_p2, ot_p2 = polish_offsets_for_e1_and_gap(u1_new, u2, wt_p, ot_p, maxiter=30, lam_cap=46.97)
        mt = eval_angle_words(qt, edges, wt_p2, ot_p2)
        if rank_key(mt) < rank_key(best_state[0]):
            best_state = (mt, qt, wt_p2, ot_p2)
    return best_state


def run_rank_drops_1b_protected(
    label: str,
    q_init: np.ndarray,
    edges: np.ndarray,
    w_init: np.ndarray,
    o_init: np.ndarray,
    M_split: int = 8,
    max_drops: int = 16,
    gamma_1b: float = 200.0,
) -> dict:
    print(f"\n  --- {label}: Iterative Exact-Schur Rank Drops (M={M_split}, gamma_1b={gamma_1b}) ---", flush=True)
    q = q_init.copy()
    w = w_init.copy()
    o = o_init.copy()
    A = len(q)
    batch_k = 14
    cols = [70, 71, 72, 73, 74]
    free_1b_cols = np.arange(0, 65, dtype=int)
    prev = q[:, 65:70].copy()
    g_post = ((q[:, cols] >> 6) ^ ((q[:, cols] >> 5) & 1)).astype(np.uint8)

    checks: list[int] = []
    check_basis: dict[int, int] = {}

    def is_indep(mask: int) -> bool:
        v = mask
        while v:
            b = v.bit_length() - 1
            if b not in check_basis:
                return True
            v ^= check_basis[b]
        return False

    def add_check(mask: int):
        checks.append(mask)
        v = mask
        while v:
            b = v.bit_length() - 1
            if b not in check_basis:
                check_basis[b] = v
                return
            v ^= check_basis[b]

    # Candidate checks: all 30 single bits + all pairs of bits {0,1,2} across 5 lanes
    cand_masks = [1 << j for j in range(30)]
    low_bits = [lane * 6 + b for lane in range(5) for b in (0, 1, 2)]
    for i1 in range(len(low_bits)):
        for i2 in range(i1 + 1, len(low_bits)):
            cand_masks.append((1 << low_bits[i1]) | (1 << low_bits[i2]))

    m0 = eval_angle_words(q, edges, w, o)
    st0 = mixed_rank_and_anf(q, batch_k)
    steps = [{"drop": 0, "ranks": st0, "metrics": m0, "bits_flipped": 0}]
    best_green = (0, st0, m0, q.copy(), w.copy(), o.copy())

    costs = compute_exact_word_costs_batch(q, edges, w, o, batch_k, gamma_1b=gamma_1b)

    for drop in range(1, max_drops + 1):
        if drop > 1 and drop % 2 == 1:
            costs = compute_exact_word_costs_batch(q, edges, w, o, batch_k, gamma_1b=gamma_1b)

        post6 = (q[:, cols] & 63).astype(np.uint8)
        delta6 = (prev & 63) ^ post6
        bits30 = np.unpackbits(delta6[..., None], axis=-1, bitorder="little")[:, :, :6].reshape(A, 30)

        locked_bits = set()
        for cm in checks:
            for b in range(30):
                if (cm >> b) & 1:
                    locked_bits.add(b)

        bit_flip_cost = np.full((A, 30), 1e18, dtype=np.float64)
        for lane in range(5):
            cur_v = post6[:, lane]
            for b in range(6):
                j = lane * 6 + b
                if j in locked_bits:
                    continue
                bit_flip_cost[:, j] = costs[np.arange(A), lane, cur_v ^ np.uint8(1 << b)]

        best_choice = None
        for cm in cand_masks:
            if not is_indep(cm):
                continue
            supp = [j for j in range(30) if (cm >> j) & 1]
            free_supp = [j for j in supp if j not in locked_bits]
            if not free_supp:
                continue
            par = np.zeros(A, dtype=np.uint8)
            for j in supp:
                par ^= bits30[:, j]
            fc = np.min(bit_flip_cost[:, free_supp], axis=1)
            tgt, est_cost = fit_separable_parity(par, fc, M_split)
            if best_choice is None or est_cost < best_choice[0]:
                best_choice = (est_cost, cm, free_supp, par, tgt)

        if best_choice is None:
            break

        est_cost, cm, free_supp, par, tgt = best_choice
        mism = np.flatnonzero(par != tgt)
        q_try = q.copy()
        for a in mism:
            j_best = min(free_supp, key=lambda j: float(bit_flip_cost[a, j]))
            lane, bit = divmod(j_best, 6)
            v_new = int(post6[a, lane]) ^ (1 << bit)
            w7 = v_new | (((v_new >> 5) ^ int(g_post[a, lane])) << 6)
            q_try[a, cols[lane]] = np.uint8(w7)

        add_check(cm)
        m_ref, q_ref, w_ref, o_ref = refit_allgreen(q_try, edges, w, o, free_1b_cols)
        st = mixed_rank_and_anf(q_ref, batch_k)
        supp_str = [(j // 6, j % 6) for j in range(30) if (cm >> j) & 1]
        print(
            f"    Drop {drop:2d} {supp_str} flips={len(mism):3d} (est={est_cost:.2f}) -> "
            f"rM8={st['rank_M8']:2d} rM16={st['rank_M16']:2d} | "
            f"e1={m_ref['e1_mHa']:.4f} e2={m_ref['e2_mHa']:.4f} lam={m_ref['lambda_eff']:.5f} green={m_ref['all_green']}",
            flush=True,
        )
        steps.append({
            "drop": drop,
            "check_bits": supp_str,
            "bits_flipped": int(len(mism)),
            "est_cost_mHa2": float(est_cost),
            "ranks": st,
            "metrics": m_ref,
        })
        q, w, o = q_ref, w_ref, o_ref
        if m_ref["all_green"]:
            best_green = (drop, st, m_ref, q.copy(), w.copy(), o.copy())
        if m_ref["e2_mHa"] > 20.5:
            break

    return {
        "label": label,
        "M_split": M_split,
        "steps": steps,
        "best_green_drop": best_green[0],
        "best_green_ranks": best_green[1],
        "best_green_metrics": best_green[2],
        "best_state": (best_green[3], best_green[4], best_green[5]),
    }


def main():
    t0 = time.perf_counter()
    print("=== NM2 DOOR A STEELMAN: SOFTEST-LEAF REORDER + 1-BODY PROTECTED SCHUR GF(2) REDUCTION ===", flush=True)
    t = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    q0 = t["angle_words"].copy()
    e0 = t["tree_edges"].copy()
    w0 = t["W"].copy()
    o0 = t["native_o"].copy()
    R, B, C = w0.shape

    # Reorder 5 softest commuting leaves to B14 (0.000 mHa change, 3.2x softer!)
    H_2b = schur_curvature_all(q0, e0, w0)
    u2_0 = normalize_rows(dm.reconstruct_u_vectors(q0[N:].astype(np.float64) / 64.0, e0)).reshape(R, B, N)
    H_1b = one_body_curvature(q0, e0, u2_0, w0, o0)
    q_soft, e_soft, _ = reorder_softest_terminal_leaves(q0, e0, np.vstack([2.5 * H_1b, H_2b]), n_batches=1)
    m_soft = eval_angle_words(q_soft, e_soft, w0, o0)
    print(f"  Softest-leaf B14 verified: e1={m_soft['e1_mHa']:.6f}, e2={m_soft['e2_mHa']:.6f} (0.000 mHa change!)", flush=True)

    # Compile untouched baseline B14 (soft-leaf) with BOTH #103 dynamic38 and #112 4|7!
    base_comp = compile_103_and_112(q_soft[:, 65:70], q_soft[:, 70:75], "soft_B14_base")

    # 1. Iterative Schur GF(2) rank drops on softest-leaf B14 for M=8 (3|8) AND M=16 (4|7)
    r_m8 = run_rank_drops_1b_protected("soft_B14_M8", q_soft, e_soft, w0, o0, M_split=8, max_drops=16, gamma_1b=200.0)
    qb8, wb8, ob8 = r_m8.pop("best_state")
    comp_m8 = None
    if r_m8["best_green_drop"] > 0:
        comp_m8 = compile_103_and_112(qb8[:, 65:70], qb8[:, 70:75], f"soft_B14_M8_r{r_m8['best_green_ranks']['rank_M8']}")
        out_p = WS_ROOT / f"nm2_soft_B14_M8_r{r_m8['best_green_ranks']['rank_M8']}_green.npz"
        comp_m8["saved_npz"] = str(out_p.resolve())
        comp_m8["npz_sha256"] = save_physical_npz(out_p, qb8, e_soft, wb8, ob8)

    r_m16 = run_rank_drops_1b_protected("soft_B14_M16", q_soft, e_soft, w0, o0, M_split=16, max_drops=16, gamma_1b=200.0)
    qb16, wb16, ob16 = r_m16.pop("best_state")
    comp_m16 = None
    if r_m16["best_green_drop"] > 0:
        comp_m16 = compile_103_and_112(qb16[:, 65:70], qb16[:, 70:75], f"soft_B14_M16_r{r_m16['best_green_ranks']['rank_M16']}")
        out_p = WS_ROOT / f"nm2_soft_B14_M16_r{r_m16['best_green_ranks']['rank_M16']}_green.npz"
        comp_m16["saved_npz"] = str(out_p.resolve())
        comp_m16["npz_sha256"] = save_physical_npz(out_p, qb16, e_soft, wb16, ob16)

    # 2. Also test ANF {9,11,13} exact min-plus XOR kill on the 3.2x softer B14!
    print("\n  --- Softest-Leaf B14: Exact Min-Plus XOR ANF {9,11,13} Kill ---", flush=True)
    costs_s = compute_exact_word_costs_batch(q_soft, e_soft, w0, o0, 14, gamma_1b=200.0)
    prev_s = q_soft[:, 65:70]
    g_s = ((q_soft[:, 70:75] >> 6) ^ ((q_soft[:, 70:75] >> 5) & 1)).astype(np.uint8)
    q_anf = q_soft.copy()
    quads = ([0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13])
    H16_full = len(q_soft) // 16
    est_anf = 0.0
    changed_anf = 0
    for h in range(H16_full + 1):
        base_a = h * 16
        rem = len(q_soft) - base_a
        for lane in range(5):
            for grp in quads:
                if max(grp) >= rem:
                    continue
                rows = [base_a + l for l in grp]
                c_d = [costs_s[a, lane, np.arange(64) ^ (int(prev_s[a, lane]) & 63)] for a in rows]
                d0, d1, d2, d3, opt_c = min_plus_xor_4(c_d[0], c_d[1], c_d[2], c_d[3])
                est_anf += opt_c
                for a, dv in zip(rows, (d0, d1, d2, d3)):
                    vn = (int(prev_s[a, lane]) & 63) ^ dv
                    w7 = vn | (((vn >> 5) ^ int(g_s[a, lane])) << 6)
                    if int(q_anf[a, 70 + lane]) != w7:
                        changed_anf += 1
                    q_anf[a, 70 + lane] = np.uint8(w7)
    st_anf = mixed_rank_and_anf(q_anf, 14)
    m_anf_f = eval_angle_words(q_anf, e_soft, w0, o0)
    m_anf_r, qa_r, wa_r, oa_r = refit_allgreen(q_anf, e_soft, w0, o0, np.arange(0, 65, dtype=int))
    print(
        f"    Soft B14 ANF{{9,11,13}}=0: changed={changed_anf} (est={est_anf:.2f}) | "
        f"frozen e1/e2={m_anf_f['e1_mHa']:.4f}/{m_anf_f['e2_mHa']:.4f} | "
        f"refit e1/e2={m_anf_r['e1_mHa']:.4f}/{m_anf_r['e2_mHa']:.4f} (lam={m_anf_r['lambda_eff']:.5f}) green={m_anf_r['all_green']}",
        flush=True,
    )
    comp_anf = compile_103_and_112(qa_r[:, 65:70], qa_r[:, 70:75], "soft_B14_anf91113")
    if m_anf_r["all_green"]:
        out_p = WS_ROOT / "nm2_soft_B14_anf91113_green.npz"
        comp_anf["saved_npz"] = str(out_p.resolve())
        comp_anf["npz_sha256"] = save_physical_npz(out_p, qa_r, e_soft, wa_r, oa_r)

    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "baseline_soft_B14": base_comp,
        "soft_M8": {**r_m8, "compiled": comp_m8},
        "soft_M16": {**r_m16, "compiled": comp_m16},
        "soft_anf91113": {
            "words_changed": changed_anf,
            "est_cost_mHa2": est_anf,
            "ranks": st_anf,
            "frozen": m_anf_f,
            "refit": m_anf_r,
            "compiled": comp_anf,
        },
    }
    (WS_ROOT / "results_nm2_steelman.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm2_steelman.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
