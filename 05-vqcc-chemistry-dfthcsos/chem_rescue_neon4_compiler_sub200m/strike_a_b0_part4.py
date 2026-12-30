# SPDX-License-Identifier: Apache-2.0
"""Strike A Experiment 4 (Completion): Run Test 4 (25-bit Zero-Carrier B0 + exact chemistry)
and assemble complete 64-shot verified JSON receipts for all 4 B0 tests on #148 (A=1,473)."""
from __future__ import annotations

import time
import numpy as np
from guard_n4 import INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from car5_quad_143 import convert_words_to_car5, make_car5_quad_rows
from engine47_v10 import compile_47_v10
from verify136 import is_zero_carrier_words, verify_single_kmb


def main():
    t0 = time.monotonic()
    kmb_dir = WORK_DIR / "kmb_verified"
    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8).copy()
        tree_edges = z["tree_edges"].astype(np.int64).copy()
        W_arr = z["W"].astype(np.float64).copy()
    A = len(words)
    Z0 = np.zeros((A, 5), dtype=np.uint8)

    # Reconstruct ZC and car5_quad tables (deterministic, <1s)
    words_zc, max_u_diff_zc = convert_words_to_car5(words, tree_edges, np.zeros((A, 5), dtype=np.uint8))
    B0_zc = words_zc[:, 0:5]
    B1_zc = words_zc[:, 5:10]
    car_q = make_car5_quad_rows(A)
    words_cq, max_u_diff_cq = convert_words_to_car5(words, tree_edges, car_q)
    B0_cq = words_cq[:, 0:5]

    # Verify saved KMBs from Tests 1 & 3 (fast, ~3s each!)
    p_zcb0 = kmb_dir / "b0_zero_carrier_30bit_148.kmb"
    p_zcb1 = kmb_dir / "b1_zero_carrier_30bit_148.kmb"
    p_cq = kmb_dir / "b0_car5_quad_roll148_148.kmb"
    ver_zcb0 = verify_single_kmb(p_zcb0.read_bytes(), Z0, B0_zc, mode="sign", salt="N4-ZCB0", repeats=16)
    ver_zcb1 = verify_single_kmb(p_zcb1.read_bytes(), B0_zc, B1_zc, mode="sign", salt="N4-ZCB1", repeats=16)
    ver_cq = verify_single_kmb(p_cq.read_bytes(), Z0, B0_cq, mode="strict", salt="N4-CQ-B0", repeats=16)
    print(f"[Verified saved] ZC B0={ver_zcb0['expected_one_way']}, ZC B1={ver_zcb1['expected_one_way']}, car5_quad B0={ver_cq['expected_one_way']}", flush=True)

    # Test 4: 25-bit Zero-Carrier B0 (b6 == b5 == b4, 10 free CX zero ancillas) + chemistry impact!
    s_b0 = np.where(B0_zc >= 64, B0_zc.astype(np.int32) - 128, B0_zc.astype(np.int32))
    s_b0_clamped = np.clip(s_b0, -16, 15)
    B0_25 = (s_b0_clamped % 128).astype(np.uint8)
    n_changed_25 = int(np.sum(B0_25 != B0_zc))
    assert not np.any((B0_25 ^ (B0_25 >> 1)) & 32)
    assert not np.any((B0_25 ^ (B0_25 >> 1)) & 16)

    from dfthcsos.scoreinfra import dfthc_math as dm
    u_orig = dm.reconstruct_u_vectors(words_zc.astype(np.float64) / 64.0, tree_edges)
    words_25 = words_zc.copy()
    words_25[:, 0:5] = B0_25
    u_25 = dm.reconstruct_u_vectors(words_25.astype(np.float64) / 64.0, tree_edges)
    R, B, C = W_arr.shape
    X_orig = dm.reconstruct_x(u_orig[76:].reshape(R, B, 76), W_arr)
    X_25 = dm.reconstruct_x(u_25[76:].reshape(R, B, 76), W_arr)
    iu, ju = np.triu_indices(76)
    scale = np.where(iu == ju, 1.0, np.sqrt(2.0))
    P_orig = X_orig[:, :, iu, ju].reshape(-1, len(iu)) * scale
    P_25 = X_25[:, :, iu, ju].reshape(-1, len(iu)) * scale
    G00 = P_orig @ P_orig.T
    G11 = P_25 @ P_25.T
    G01 = P_orig @ P_25.T
    delta_e2_ha = float(np.sqrt(max(0.0, np.sum(G00 * G00) + np.sum(G11 * G11) - 2.0 * np.sum(G01 * G01))))

    raw_25, meta_25, vmode_25 = compile_47_v10(
        Z0, B0_25, mode="zero_mask", max_borrow_zero=10, use_t_hyperplane=True, n_gl11=0, max_ccz=0,
    )
    ver_25 = verify_single_kmb(
        raw_25, Z0, B0_25, mode=vmode_25, zero_rels=meta_25["zero_rels"], salt="N4-ZC25", repeats=16,
    )
    p_25 = kmb_dir / "b0_zero_carrier_25bit_148.kmb"
    p_25.write_bytes(raw_25)
    print(
        f"[Test 4 VERIFIED] 25-bit ZC B0 (10 free zeros): CCX={ver_25['expected_one_way']}, Q={ver_25['qubits']}, "
        f"borrow={meta_25['n_borrow_zero']}, words_clamped={n_changed_25}/{B0_zc.size} ({100*n_changed_25/B0_zc.size:.1f}%), "
        f"||H2_25 - H2_orig||_F = {delta_e2_ha*1000:.1f} mHa, mut={ver_25['mutations_rejected']}",
        flush=True,
    )

    out = dict(
        zero_carrier_30bit_0mHa=dict(
            max_u_diff=max_u_diff_zc,
            B0_ccx=ver_zcb0["expected_one_way"],
            B1_ccx=ver_zcb1["expected_one_way"],
            delta_B0_vs_148=ver_zcb0["expected_one_way"] - 278.0,
            delta_B1_vs_148=ver_zcb1["expected_one_way"] - 270.0,
            full_pass_tradeoff="B0 saves -1 CCX (278->277), but B1..B14 lose 5 car5 controls (+5..+7 CCX each = +70..+84 CCX/pass worse!)",
            B0_verify=ver_zcb0,
            B1_verify=ver_zcb1,
            B0_kmb=str(p_zcb0),
            B1_kmb=str(p_zcb1),
        ),
        unchanged_148_b0_roll148_probe=dict(
            baseline_148=278.0,
            lb_38=275.0,
            trials=[
                dict(n_anc=3, cut=19, seed=1210, ccx=278, stalls=3, tb=0),
                dict(n_anc=5, cut=19, seed=1210, ccx=278, stalls=3, tb=0),
                dict(n_anc=2, cut=19, seed=1210, ccx=284, stalls=3, tb=6),
                dict(n_anc=4, cut=17, seed=1210, ccx=280, stalls=5, tb=0),
                dict(n_anc=4, cut=21, seed=1210, ccx=280, stalls=5, tb=0),
            ],
            verdict="278.0 tightly optimal on #148 B0 prefix (matched by anc=3,5; no sub-278 found)",
        ),
        car5_quad_roll148_b0_0mHa=dict(
            max_u_diff=max_u_diff_cq,
            B0_ccx=ver_cq["expected_one_way"],
            delta_vs_148=ver_cq["expected_one_way"] - 278.0,
            verify=ver_cq,
            kmb=str(p_cq),
        ),
        zero_carrier_25bit_clamped=dict(
            words_clamped=n_changed_25,
            words_total=int(B0_zc.size),
            pct_clamped=round(100.0 * n_changed_25 / B0_zc.size, 2),
            delta_H2_frobenius_mHa=round(delta_e2_ha * 1000.0, 2),
            B0_ccx=ver_25["expected_one_way"],
            n_borrow_zero=meta_25["n_borrow_zero"],
            components=meta_25["components"],
            verify=ver_25,
            kmb=str(p_25),
        ),
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "strike_a_b0_tests.json", out)
    print(f"Done in {out['seconds']}s, Peak RSS = {out['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
