# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 1B: Pure-Exchange K_{ij} Balanced Spectral Trees (spearman=0.9471!),
Corrected 1-Body e1_snap, and Exact Unipolar + Bi-Polar Bridge Angle-Sparsity Audit.

Key findings from exp1:
  - Pure exchange K_{ij} = |(ij|ij)| has spearman = 0.9471 with trained DF-THC co-support
    (higher than combined W_phys = 0.8381!).
  - Balanced spectral bisection on W_phys (T_phys_spectral_bal) ALREADY beat BOTH T_106_margin
    and T_100_champ on 11/127/37 by -16.3 / -44.9 mHa (PSD) and -8.1 / -28.8 mHa (sweep)!
This script tests pure-K balanced spectral trees + Schur refinement from balanced spectral root,
computes exact corrected e1_snap on all checkpoints, and audits BOTH unipolar (|theta| < pi/16)
and bi-polar (min(|theta|, pi/2-|theta|) < pi/16, pi/32) edge distributions across all 75 edges.
"""
from __future__ import annotations

import math
import time

from guard126 import (
    DIR_100,
    DIR_105,
    DIR_106,
    N,
    ROOT,
    STEP,
    M_frobenius_sq,
    build_Y_flat,
    cpu_psd_refit,
    decode_words,
    encode_canonical_angles,
    fast_e2_mHa,
    load_M_mmap,
    load_context,
    load_fixed_shifts,
    load_h1_thc,
    peak_rss_bytes,
    save_json,
    theta_to_canonical_words,
    unpack_sym,
    validate_tree,
    words_to_signed,
)
from exp1_phys_tree_and_sparsity import (
    cpu_local_tree_refine,
    cpu_two_body_sweep,
    extract_cosupport,
    extract_physical_graphs,
    row_two_body_mass,
    tree_spectral_bisection,
)
import numpy as np
from scipy.optimize import linear_sum_assignment


def audit_bipolar_and_unipolar_edges(u_cont: np.ndarray, w_cont: np.ndarray, edges: np.ndarray) -> dict:
    """Measure exact continuous & 7-bit edge angle distributions: unipolar |theta| AND bi-polar dist to {0, +/-pi/2}."""
    th, amp2 = encode_canonical_angles(u_cont.reshape(-1, N), edges)
    g = row_two_body_mass(u_cont, w_cont).ravel()
    abs_th = np.abs(th)
    bip_th = np.minimum(abs_th, 0.5 * math.pi - abs_th)  # distance to {0, +/-pi/2}

    # Unipolar thresholds: pi/16 (~0.196 rad, ~4 steps), pi/8 (~0.393 rad, ~8 steps), pi/32 (~0.098 rad, ~2 steps)
    # Also compute stiffness-weighted (ignore rows where g*amp2 is negligible, i.e., top 99% of stiffness vs all rows!)
    u_pi16_frac = np.mean(abs_th < math.pi / 16.0, axis=0)
    u_pi8_frac = np.mean(abs_th < math.pi / 8.0, axis=0)
    b_pi16_frac = np.mean(bip_th < math.pi / 16.0, axis=0)
    b_pi32_frac = np.mean(bip_th < math.pi / 32.0, axis=0)
    b_pi8_frac = np.mean(bip_th < math.pi / 8.0, axis=0)

    # Also compute true don't-care fraction by row-edge stiffness h_{r,k} = g_r * amp2_{r,k}
    stiff = g[:, None] * amp2
    stiff_rel = stiff / np.maximum(np.sum(stiff, axis=1, keepdims=True), 1e-30)
    # Rows where edge k contributes < 0.1% or < 1% of that row's total stiffness:
    dc_1e3_frac = np.mean(stiff_rel < 1e-3, axis=0)
    dc_1e2_frac = np.mean(stiff_rel < 1e-2, axis=0)
    # Effective bi-polar fraction EXCLUDING don't-care entries (stiff_rel < 1e-3 -> can be set to 0!)
    eff_bip_pi16 = np.mean((bip_th < math.pi / 16.0) | (stiff_rel < 1e-3), axis=0)
    eff_bip_pi32 = np.mean((bip_th < math.pi / 32.0) | (stiff_rel < 1e-3), axis=0)
    eff_uni_pi16 = np.mean((abs_th < math.pi / 16.0) | (stiff_rel < 1e-3), axis=0)
    eff_zero = np.mean((abs_th < 0.5 * STEP) | (stiff_rel < 1e-3), axis=0)

    # Top-15 bridge edges (shallowest in tree) bi-polar closeness
    b_top15_pi16 = float(np.mean(eff_bip_pi16[:15]))
    b_top15_raw_pi16 = float(np.mean(b_pi16_frac[:15]))

    return dict(
        raw_uni_gt75pct_lt_pi16=int(np.sum(u_pi16_frac >= 0.75)),
        raw_uni_gt75pct_lt_pi8=int(np.sum(u_pi8_frac >= 0.75)),
        raw_bip_gt75pct_lt_pi16=int(np.sum(b_pi16_frac >= 0.75)),
        raw_bip_gt75pct_lt_pi32=int(np.sum(b_pi32_frac >= 0.75)),
        raw_bip_gt90pct_lt_pi16=int(np.sum(b_pi16_frac >= 0.90)),
        dc1e3_zero_gt75pct=int(np.sum(eff_zero >= 0.75)),
        dc1e3_uni_lt_pi16_gt75pct=int(np.sum(eff_uni_pi16 >= 0.75)),
        dc1e3_uni_lt_pi16_gt90pct=int(np.sum(eff_uni_pi16 >= 0.90)),
        dc1e3_bip_lt_pi16_gt75pct=int(np.sum(eff_bip_pi16 >= 0.75)),
        dc1e3_bip_lt_pi16_gt90pct=int(np.sum(eff_bip_pi16 >= 0.90)),
        dc1e3_bip_lt_pi16_gt95pct=int(np.sum(eff_bip_pi16 >= 0.95)),
        dc1e3_bip_lt_pi32_gt75pct=int(np.sum(eff_bip_pi32 >= 0.75)),
        dc1e3_bip_lt_pi32_gt90pct=int(np.sum(eff_bip_pi32 >= 0.90)),
        top15_bridge_raw_bip_pi16_mean=round(b_top15_raw_pi16, 4),
        top15_bridge_eff_bip_pi16_mean=round(b_top15_pi16, 4),
        mean_dc_stiff_1e3_frac=round(float(np.mean(dc_1e3_frac)), 4),
        mean_dc_stiff_1e2_frac=round(float(np.mean(dc_1e2_frac)), 4),
        edge_eff_bip_pi16_sorted_top25=[round(float(x), 4) for x in np.sort(eff_bip_pi16)[::-1][:25]],
        edge_eff_zero_sorted_top25=[round(float(x), 4) for x in np.sort(eff_zero)[::-1][:25]],
    )


def eval_tree(name: str, edges: np.ndarray, u: np.ndarray, w: np.ndarray, o_native: np.ndarray, ctx: dict, M_mmap: np.ndarray, M_norm2: float) -> dict:
    r, b, _ = w.shape
    Y = build_Y_flat(u, w)
    h1p = ctx["base"] - unpack_sym(o_native.ravel() @ Y)
    ev1, V1 = np.linalg.eigh(h1p)

    # Exact corrected e1_snap
    th1, _ = encode_canonical_angles(V1.T, edges)
    q1 = theta_to_canonical_words(th1)
    u1 = decode_words(q1, edges)
    _, col_idx = linear_sum_assignment(-np.abs(u1 @ V1))
    e1_snap = float(np.linalg.norm((u1.T * ev1[col_idx]) @ u1 - h1p)) * 1000.0

    # Exact 2-body snap, PSD refit, and 2-round CPU sweep
    th2, amp2 = encode_canonical_angles(u.reshape(-1, N), edges)
    q2 = theta_to_canonical_words(th2)
    u2_raw = decode_words(q2, edges).reshape(r, b, N)
    e2_snap = fast_e2_mHa(u2_raw, w, M_mmap, M_norm2)
    w_psd = cpu_psd_refit(u2_raw, w, M_mmap, sweeps=8)
    e2_psd = fast_e2_mHa(u2_raw, w_psd, M_mmap, M_norm2)
    _, _, e2_swp = cpu_two_body_sweep(q2, edges, w_psd, M_mmap, M_norm2, rounds=2, psd_sweeps=6)

    # Stiffness-weighted don't-care zeroing test (zero q2 where row-relative stiffness < 1e-4 and < 1e-3!)
    g = row_two_body_mass(u, w).ravel()
    stiff = g[:, None] * amp2
    stiff_rel = stiff / np.maximum(np.sum(stiff, axis=1, keepdims=True), 1e-30)
    dc_stiff = {}
    for thr in (1e-5, 1e-4, 5e-4, 1e-3):
        q2_dc = q2.copy()
        q2_dc[stiff_rel < thr] = 0
        u2_dc = decode_words(q2_dc, edges).reshape(r, b, N)
        e2_dc = fast_e2_mHa(u2_dc, w, M_mmap, M_norm2)
        dc_stiff[f"rel<{thr}"] = dict(
            e2_mHa=round(e2_dc, 4),
            de2_mHa=round(e2_dc - e2_snap, 4),
            zero_frac=round(float(np.mean(q2_dc == 0)), 4),
            edges_gt75pct_zero=int(np.sum(np.mean(q2_dc == 0, axis=0) >= 0.75)),
        )

    sp = audit_bipolar_and_unipolar_edges(u, w, edges)
    depths = np.zeros(N, dtype=int)
    for p, ch in edges:
        depths[ch] = depths[p] + 1
        depths[p] = depths[p] + 1
    orb_mass = g @ (u.reshape(-1, N) ** 2)
    orb_mass /= np.sum(orb_mass)

    return dict(
        tree=name,
        mass_weighted_depth=round(float(depths @ orb_mass), 3),
        e1_snap_mHa=round(e1_snap, 4),
        e2_snap_mHa=round(e2_snap, 4),
        e2_psd_mHa=round(e2_psd, 4),
        e2_sweep_mHa=round(e2_swp, 4),
        stiff_dont_care=dc_stiff,
        angle_sparsity=sp,
    )


def run_all() -> None:
    t0 = time.perf_counter()
    M_mmap = load_M_mmap()
    M_norm2 = M_frobenius_sq(M_mmap)
    ctx = load_context()
    h1_thc = load_h1_thc()
    _, S, _ = load_fixed_shifts()
    phys = extract_physical_graphs(M_mmap, h1_thc, S)

    # Load checkpoints with EXACT native o convention!
    with np.load(DIR_105 / "checkpoints" / "15_95_29.npz", allow_pickle=False) as z:
        u_15, w_15, o_15 = z["U"].astype(float), z["W"].astype(float), z["H2_I"].astype(float)
    with np.load(DIR_105 / "checkpoints" / "24_63_24.npz", allow_pickle=False) as z:
        u_24, w_24, o_24 = z["U"].astype(float), z["W"].astype(float), z["H2_I"].astype(float)
    with np.load(DIR_105.parent / "chem_astra_v6apex_rtx5050_allgreen" / "submission_base_11_127_37.npz", allow_pickle=False) as z:
        u_11 = z["U"].astype(float)
        u_11 /= np.linalg.norm(u_11, axis=-1, keepdims=True)
        w_11 = z["W"].astype(float)
        o_11 = z["H2_I"].astype(float) - w_11.sum(axis=1)

    A_u15, mass_15, _ = extract_cosupport(u_15, w_15)
    with np.load(DIR_106 / "exports" / "15_95_29_margin.npz", allow_pickle=False) as z:
        T_106 = validate_tree(z["tree_edges"])
    T_100 = validate_tree(np.load(DIR_100 / "release" / "tree_edges.npy"))

    def norm01(m):
        mx = float(np.max(m))
        return m / mx if mx > 0 else m

    # Pure Exchange K_{ij} Balanced Spectral Tree (ZERO U/W dependence, spearman=0.9471!)
    T_pureK_bal = tree_spectral_bisection(phys["K_exch"], ncut=False, orb_mass=None)
    T_pureK_log_bal = tree_spectral_bisection(np.log1p(100.0 * norm01(phys["K_exch"])), ncut=False, orb_mass=None)
    T_pureK_eri_bal = tree_spectral_bisection(0.65 * norm01(phys["K_exch"]) + 0.35 * norm01(phys["C_eri"]), ncut=False, orb_mass=None)
    T_phys_bal = validate_tree(np.load(ROOT / "trees_phys" / "T_phys_spectral_bal.npy"))
    T_pureK_schur = cpu_local_tree_refine(T_pureK_bal, u_15, w_15, sweeps=12)
    T_phys_bal_schur = cpu_local_tree_refine(T_phys_bal, u_15, w_15, sweeps=12)

    tdir = ROOT / "trees_phys"
    for nm, tr in [
        ("T_phys_pureK_spectral_bal", T_pureK_bal),
        ("T_phys_pureK_log_bal", T_pureK_log_bal),
        ("T_phys_pureK_eri_bal", T_pureK_eri_bal),
        ("T_phys_pureK_schur_opt", T_pureK_schur),
        ("T_phys_spectral_bal_schur_opt", T_phys_bal_schur),
    ]:
        np.save(tdir / f"{nm}.npy", tr)

    trees = {
        "T_106_margin": T_106,
        "T_100_champ": T_100,
        "T_phys_spectral_bal": T_phys_bal,
        "T_phys_pureK_spectral_bal": T_pureK_bal,
        "T_phys_pureK_log_bal": T_pureK_log_bal,
        "T_phys_pureK_eri_bal": T_pureK_eri_bal,
        "T_phys_pureK_schur_opt": T_pureK_schur,
        "T_phys_spectral_bal_schur_opt": T_phys_bal_schur,
    }

    all_res = {}
    for shape_name, (u, w, o) in [
        ("15_95_29", (u_15, w_15, o_15)),
        ("24_63_24", (u_24, w_24, o_24)),
        ("11_127_37", (u_11, w_11, o_11)),
    ]:
        print(f"\n=== {shape_name} ===", flush=True)
        rows = []
        for nm, ed in trees.items():
            rec = eval_tree(nm, ed, u, w, o, ctx, M_mmap, M_norm2)
            rows.append(rec)
            sp = rec["angle_sparsity"]
            dc = rec["stiff_dont_care"]["rel<0.0001"]
            print(
                f"  {nm:30s} | d={rec['mass_weighted_depth']:4.2f} | "
                f"e1={rec['e1_snap_mHa']:6.2f} | snap={rec['e2_snap_mHa']:6.2f} psd={rec['e2_psd_mHa']:6.2f} swp={rec['e2_sweep_mHa']:6.2f} | "
                f"stiff<1e-4: dE={dc['de2_mHa']:+5.2f} 0%={dc['zero_frac']*100:4.1f}% >75%0={dc['edges_gt75pct_zero']:2d} | "
                f"bip(<pi/16)>=75%:{sp['dc1e3_bip_lt_pi16_gt75pct']:2d} >=90%:{sp['dc1e3_bip_lt_pi16_gt90pct']:2d} top15={sp['top15_bridge_eff_bip_pi16_mean']*100:4.1f}%",
                flush=True,
            )
        all_res[shape_name] = rows

    out = dict(elapsed_s=round(time.perf_counter() - t0, 2), peak_rss_bytes=peak_rss_bytes(), results=all_res)
    save_json(ROOT / "exp1b_pureK_results.json", out)
    print(f"\nDONE exp1b in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
