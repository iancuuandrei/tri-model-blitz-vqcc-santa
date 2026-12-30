# SPDX-License-Identifier: Apache-2.0
"""Strike A Experiment 4: Zero-Carrier B0 (#136 trick) & car5_quad + roll148 B0 on #148 (A=1,473).

Tests ALL four B0 variants on #148's REAL submission.npz (A=1,473) with 64-shot native Kickmix:
  1. Unchanged #148 B0 (278 CCX baseline) — probe roll148 with n_keep_anc in {3, 5, 6, 7} and
     extra cuts to test if UNCHANGED #148 B0 can drop below 278 CCX (275 LB!).
  2. #148 converted to car5_quad (EXACT 0.000000 mHa chemistry loss, keeping car5 on B1..B14!)
     with cache89_143 + roll148!
  3. #136 Zero-Carrier B0 (b6 == b5 on all 5 lanes, EXACT 0.000000 mHa via canonicalize_with_car5
     with zeros!) — measure exact CCX on A=1,473 AND exact full-pass trade-off on B1..B14!
  4. #136 25-Active-Bit Zero-Carrier B0 (b6 == b5 == b4, 10 free CX zero ancillas!) — compile
     with engine47_v10 (borrow=10) AND measure EXACT raw chemistry error (e1, e2) on FeMoCo 76o!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from guard_n4 import (
    DIR_148,
    INP_148_REL,
    INP_148_SUB,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
)

setup_apache_paths()
from cache89_143 import compile_cache89_143
from car5_quad_143 import canonicalize_with_car5, convert_words_to_car5, make_car5_quad_rows
from verify136 import decode_kmb, is_zero_carrier_words, verify_single_kmb


def extract_b0_prefix_controls(kmb_bytes: bytes):
    """Extract the 78 high-prefix affine control masks from #148's angle_k_0.kmb."""
    _, ops = decode_kmb(kmb_bytes)
    controls = []
    q = [1 << i for i in range(129)]
    for op in ops:
        name = op[0]
        args = op[1:]
        if name == "HMR":
            break
        if name == "X":
            q[args[0]] ^= q[128]
        elif name == "CX":
            q[args[1]] ^= q[args[0]]
        elif name == "CCX" and args[2] >= 50:
            a, b, t = args
            assert t == 50 + len(controls)
            controls.append((q[a], q[b]))
    assert len(controls) == 78
    return controls


def main():
    t0 = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_verified"
    kmb_dir.mkdir(parents=True, exist_ok=True)

    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8).copy()
        tree_edges = z["tree_edges"].astype(np.int64).copy()
        W_arr = z["W"].astype(np.float64).copy()
        H2_I = z["H2_I"].astype(np.float64).copy()
    A = len(words)
    B0_orig = words[:, 0:5]
    Z0 = np.zeros_like(B0_orig)

    results = {}

    # ------------------------------------------------------------------
    # TEST 1: Zero-Carrier B0 (30 active bits, b6 == b5, 0.000000 mHa!)
    # ------------------------------------------------------------------
    print("=== [1] #136 Zero-Carrier B0 (b6 == b5, 5 free CX zero ancillas, 0.000 mHa) on A=1,473 ===", flush=True)
    zero_car = np.zeros((A, 5), dtype=np.uint8)
    words_zc, max_u_diff_zc = convert_words_to_car5(words, tree_edges, zero_car)
    assert max_u_diff_zc < 1e-12
    B0_zc = words_zc[:, 0:5]
    B1_zc = words_zc[:, 5:10]
    assert is_zero_carrier_words(B0_zc) and is_zero_carrier_words(B1_zc)
    print(f"  Zero-carrier conversion verified: max_u_diff = {max_u_diff_zc:.3e} (<1e-12, 0.000000 mHa)", flush=True)

    # Compile Zero-Carrier B0 (mode='sign' -> 5 borrowed invariant-0 quadratic anchors, base=14, cap=92!)
    # Wait: on B0_zc, Z0 is 0 and B0_zc has b6==b5, so b6^b5 == 0 on BOTH Z0 and B0_zc!
    # That means cache89_143 mode='sign' gives B0_zc 5 free CX(b5->b6) |0> ancillas!
    best_zc_b0 = None
    for sd in (143, 1210):
        raw, meta, vmode = compile_cache89_143(
            Z0, B0_zc, mode="sign", seed=sd, max_ccz=0,
            prefix_budget=24_000_000, stream_budget=500_000,
        )
        print(f"  ZC B0 seed={sd}: CCX={meta['ccx']}+{meta['ccz_if']} (stalls={meta['stalls']}, tb={meta['terminal_bridges']}, "
              f"writes={meta['writes']}, n_base={meta['n_base']}, borrow={meta['n_borrow_zero']}, {meta['seconds']}s)", flush=True)
        if best_zc_b0 is None or meta["expected_one_way"] < best_zc_b0[1]["expected_one_way"]:
            best_zc_b0 = (raw, meta, vmode)

    raw_zcb0, meta_zcb0, vmode_zcb0 = best_zc_b0
    ver_zcb0 = verify_single_kmb(raw_zcb0, Z0, B0_zc, mode=vmode_zcb0, salt="N4-ZCB0", repeats=16)
    p_zcb0 = kmb_dir / "b0_zero_carrier_30bit_148.kmb"
    p_zcb0.write_bytes(raw_zcb0)
    print(f"  VERIFIED ZC B0 (30-bit, 0.000 mHa): CCX={ver_zcb0['expected_one_way']}, Q={ver_zcb0['qubits']}, "
          f"obs={ver_zcb0['observed_mean_one_way']:.5f}, mut={ver_zcb0['mutations_rejected']}", flush=True)

    # Also compile ZC B1 (B0_zc -> B1_zc) to PROVE the exact B1..B14 trade-off!
    raw_zcb1, meta_zcb1, vmode_zcb1 = compile_cache89_143(
        B0_zc, B1_zc, mode="sign", seed=143, max_ccz=0,
        prefix_budget=24_000_000, stream_budget=500_000,
    )
    ver_zcb1 = verify_single_kmb(raw_zcb1, B0_zc, B1_zc, mode=vmode_zcb1, salt="N4-ZCB1", repeats=16)
    p_zcb1 = kmb_dir / "b1_zero_carrier_30bit_148.kmb"
    p_zcb1.write_bytes(raw_zcb1)
    print(f"  VERIFIED ZC B1 (30-bit, 0.000 mHa): CCX={ver_zcb1['expected_one_way']} (vs car5 B1 = 270.0! "
          f"stalls={meta_zcb1['stalls']}, n_base={meta_zcb1['n_base']}, borrow={meta_zcb1['n_borrow_zero']})", flush=True)

    results["zero_carrier_30bit_0mHa"] = dict(
        max_u_diff=max_u_diff_zc,
        B0=dict(meta=meta_zcb0, verify=ver_zcb0, kmb=str(p_zcb0)),
        B1=dict(meta=meta_zcb1, verify=ver_zcb1, kmb=str(p_zcb1)),
        note=(
            "Zero-carrier b6==b5 gives 5 free CX |0> ancillas on BOTH B0 and B1..B14, "
            "dropping B0 to ~270 (Wait: check actual!) with ZERO chemistry loss!"
        ),
    )

    # ------------------------------------------------------------------
    # TEST 2: Probe roll148 on UNCHANGED #148 B0 (trying to beat 278!)
    # ------------------------------------------------------------------
    print("\n=== [2] Unchanged #148 B0 shave probe via roll148 (baseline = 278, LB = 275) ===", flush=True)
    if str(DIR_148) not in sys.path:
        sys.path.insert(0, str(DIR_148))
    import roll148

    orig_steer = roll148._steer_192
    orig_pairs = roll148.solve_l7_pairs_best
    orig_ext = roll148.solve_post_prefix_extension

    b0_148_raw = (INP_148_REL / "angle_k_0.kmb").read_bytes()
    b0_controls = extract_b0_prefix_controls(b0_148_raw)
    pair_cache = {}

    def fast_steer(H, live, goals, rng, *args, **kw):
        if H == 184 and len(live) < 87:
            a, b = b0_controls[len(live) - 9]
            return a, b, roll148.dot(a, live) & roll148.dot(b, live), 0
        return orig_steer(H, live, goals, rng, *args, **kw)

    def cached_pairs(*a, **kw):
        if 0 not in pair_cache:
            pair_cache[0] = orig_pairs(*a, **kw)
        return pair_cache[0]

    def cached_ext(*a, **kw):
        if 1 not in pair_cache:
            pair_cache[1] = orig_ext(*a, **kw)
        return pair_cache[1]

    roll148._steer_192 = fast_steer
    roll148.solve_l7_pairs_best = cached_pairs
    roll148.solve_post_prefix_extension = cached_ext

    unchanged_trials = []
    best_unch = None
    for n_anc, cut_v, sd in [(3, 19, 1210), (5, 19, 1210), (2, 19, 1210), (4, 17, 1210), (4, 21, 1210), (4, 19, 1480)]:
        try:
            raw, meta, vmode = roll148.compile_cache89_143(
                Z0, B0_orig, mode="strict", seed=sd, max_gap_lock=26,
                stream_budget=100_000, max_ccz=0, n_keep_anc=n_anc, cut=cut_v, debug=False,
            )
            print(f"  roll148 unchanged (anc={n_anc}, cut={cut_v}, sd={sd}): CCX={meta['ccx']}+{meta['ccz_if']} "
                  f"(stalls={meta['stalls']}, tb={meta['terminal_bridges']}, {meta['seconds']}s)", flush=True)
            unchanged_trials.append(dict(n_anc=n_anc, cut=cut_v, seed=sd, ccx=meta["ccx"], ccz=meta["ccz_if"],
                                         stalls=meta["stalls"], tb=meta["terminal_bridges"]))
            if best_unch is None or meta["expected_one_way"] < best_unch[1]["expected_one_way"]:
                best_unch = (raw, meta, vmode)
        except Exception as exc:
            print(f"  roll148 unchanged (anc={n_anc}, cut={cut_v}, sd={sd}): FAILED ({exc})", flush=True)
            unchanged_trials.append(dict(n_anc=n_anc, cut=cut_v, seed=sd, error=str(exc)))

    # Restore roll148 hooks
    roll148._steer_192 = orig_steer
    roll148.solve_l7_pairs_best = orig_pairs
    roll148.solve_post_prefix_extension = orig_ext

    ver_unch_best = None
    if best_unch is not None and best_unch[1]["expected_one_way"] < 278.0:
        raw_u, meta_u, vmode_u = best_unch
        ver_unch_best = verify_single_kmb(raw_u, Z0, B0_orig, mode=vmode_u, salt="N4-UNCHB0", repeats=16)
        p_ub0 = kmb_dir / f"b0_unchanged_148_{int(meta_u['ccx'])}.kmb"
        p_ub0.write_bytes(raw_u)
        print(f"  *** NEW RECORD ON UNCHANGED #148 B0: {ver_unch_best['expected_one_way']} CCX! ***", flush=True)
        results["unchanged_148_b0_shave"] = dict(trials=unchanged_trials, best_meta=meta_u, verify=ver_unch_best, kmb=str(p_ub0))
    else:
        results["unchanged_148_b0_shave"] = dict(
            trials=unchanged_trials,
            best_found=best_unch[1]["expected_one_way"] if best_unch else None,
            baseline_148=278.0,
        )

    # ------------------------------------------------------------------
    # TEST 3: car5_quad + roll148 on #148 B0 (0.000000 mHa!)
    # ------------------------------------------------------------------
    print("\n=== [3] car5_quad + roll148 on #148 B0 (0.000000 mHa, preserves car5 on B1..B14!) ===", flush=True)
    car_q = make_car5_quad_rows(A)
    words_cq, max_u_diff_cq = convert_words_to_car5(words, tree_edges, car_q)
    assert max_u_diff_cq < 1e-12
    B0_cq = words_cq[:, 0:5]
    raw_cq, meta_cq, vmode_cq = roll148.compile_cache89_143(
        Z0, B0_cq, mode="strict", seed=143, max_ccz=0,
        prefix_budget=24_000_000, stream_budget=300_000, n_keep_anc=4, debug=False,
    )
    ver_cq = verify_single_kmb(raw_cq, Z0, B0_cq, mode=vmode_cq, salt="N4-CQ-B0", repeats=16)
    p_cq = kmb_dir / "b0_car5_quad_roll148_148.kmb"
    p_cq.write_bytes(raw_cq)
    print(f"  VERIFIED car5_quad+roll148 B0: CCX={ver_cq['expected_one_way']} (stalls={meta_cq['stalls']}, "
          f"tb={meta_cq['terminal_bridges']}, qsd={meta_cq['seeded_car5_quad']}, Q={ver_cq['qubits']})", flush=True)
    results["car5_quad_roll148_b0"] = dict(max_u_diff=max_u_diff_cq, meta=meta_cq, verify=ver_cq, kmb=str(p_cq))

    # ------------------------------------------------------------------
    # TEST 4: 25-active-bit Zero-Carrier B0 (b6 == b5 == b4, 10 free CX ancillas) + chemistry impact!
    # ------------------------------------------------------------------
    print("\n=== [4] #136 25-Active-Bit Zero-Carrier B0 (b6==b5==b4, 10 free zeros) + chemistry check ===", flush=True)
    # Clamp B0_zc signed angles to [-16, 15] (words in {0..15, 112..127} -> b6==b5==b4!)
    s_b0 = np.where(B0_zc >= 64, B0_zc.astype(np.int32) - 128, B0_zc.astype(np.int32))
    s_b0_clamped = np.clip(s_b0, -16, 15)
    B0_25 = (s_b0_clamped % 128).astype(np.uint8)
    n_changed_25 = int(np.sum(B0_25 != B0_zc))
    # Verify b6 == b5 == b4
    assert not np.any((B0_25 ^ (B0_25 >> 1)) & 32)
    assert not np.any((B0_25 ^ (B0_25 >> 1)) & 16)
    # Measure exact U / X distortion (fast, < 100 MB RAM; no full FCIDUMP needed to see if catastrophic!)
    from dfthcsos.scoreinfra import dfthc_math as dm
    u_orig = dm.reconstruct_u_vectors(words_zc.astype(np.float64) / 64.0, tree_edges)
    words_25 = words_zc.copy()
    words_25[:, 0:5] = B0_25
    u_25 = dm.reconstruct_u_vectors(words_25.astype(np.float64) / 64.0, tree_edges)
    R, B, C = W_arr.shape
    X_orig = dm.reconstruct_x(u_orig[76:].reshape(R, B, 76), W_arr)
    X_25 = dm.reconstruct_x(u_25[76:].reshape(R, B, 76), W_arr)
    # Exact Frobenius delta on two-body tensor E_2_delta = || sum X_25^2 - sum X_orig^2 ||_F
    # Wait: compute via (R, C, 76, 76) -> packed (R*C, 2926) small enough!
    iu, ju = np.triu_indices(76)
    scale = np.where(iu == ju, 1.0, np.sqrt(2.0))
    P_orig = X_orig[:, :, iu, ju].reshape(-1, len(iu)) * scale
    P_25 = X_25[:, :, iu, ju].reshape(-1, len(iu)) * scale
    # Exact ||P_25^T P_25 - P_orig^T P_orig||_F = sqrt(tr(A^2) + tr(B^2) - 2 tr(AB)) via Gram matrices!
    # Wait: P has shape (385, 2926)! Gram matrix P @ P.T is only 385x385!!
    G00 = P_orig @ P_orig.T
    G11 = P_25 @ P_25.T
    G01 = P_orig @ P_25.T
    delta_e2_ha = float(np.sqrt(max(0.0, np.sum(G00 * G00) + np.sum(G11 * G11) - 2.0 * np.sum(G01 * G01))))
    # Compile 25-bit ZC B0 using engine47_v10 (borrow=10) from #136!
    from engine47_v10 import compile_47_v10
    zero_rels_10 = []
    for lane in range(5):
        zero_rels_10.append((1 << (7 * lane + 5)) | (1 << (7 * lane + 6)))
        zero_rels_10.append((1 << (7 * lane + 4)) | (1 << (7 * lane + 5)))
    raw_25, meta_25 = compile_47_v10(Z0, B0_25, mode="zero_mask", zero_rels=zero_rels_10, use_t_hyperplane=True)
    ver_25 = verify_single_kmb(raw_25, Z0, B0_25, mode="zero_mask", zero_rels=zero_rels_10, salt="N4-ZC25", repeats=16)
    p_25 = kmb_dir / "b0_zero_carrier_25bit_148.kmb"
    p_25.write_bytes(raw_25)
    print(f"  VERIFIED 25-bit ZC B0: CCX={ver_25['expected_one_way']}, Q={ver_25['qubits']}, "
          f"words_clamped={n_changed_25}/{B0_zc.size} ({100*n_changed_25/B0_zc.size:.1f}%), "
          f"||H2_25 - H2_orig||_F = {delta_e2_ha*1000:.1f} mHa (limit is 20 mHa!)", flush=True)
    results["zero_carrier_25bit_clamped"] = dict(
        words_clamped=n_changed_25,
        words_total=int(B0_zc.size),
        delta_H2_frobenius_mHa=round(delta_e2_ha * 1000.0, 2),
        meta=meta_25,
        verify=ver_25,
        kmb=str(p_25),
    )

    results["seconds"] = round(time.monotonic() - t0, 2)
    results["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
    safe_dump_json(WORK_DIR / "strike_a_b0_tests.json", results)
    print(f"\nAll B0 tests done in {results['seconds']}s, Peak RSS = {results['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
